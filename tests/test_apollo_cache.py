"""Real partition-local parity, integrity and interprocess cache publication."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import multiprocessing
import os
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from validation_studio import apollo_cache, engine
from validation_studio.features import extract_features
from validation_studio.runtime import digest


pytestmark = pytest.mark.skipif(os.name != "posix", reason="Apollo uses POSIX file locks")


def _source(path):
    rows = []
    rng = np.random.default_rng(371)
    for animal in ("DT1", "DT2", "DT3"):
        for i in range(260):
            if i == 110:
                continue
            rows.append({"Animal_ID": animal, "session": "1", "Category": ("Running", "Trotting", "Resting", "0")[i//40 % 4],
                         "timestamp": pd.Timestamp("2024-08-01") + pd.Timedelta(milliseconds=100*i),
                         **dict(zip(("Acc_x", "Acc_y", "Acc_z", "Mag_x", "Mag_y", "Mag_z"), rng.normal(size=6)))})
    pd.DataFrame(rows).to_csv(path, index=False)


def _input(path):
    config = engine.default_config()
    config.update(timestamp_policy="exact_elapsed", unlabelled_policy="context_only", input_stage="raw", expected_animals=3)
    config["features"].update(multitemporal="context_v1", motion="motion_v1", relative_posture=True, raw_gait=True)
    config["tuning"]["threads"] = 1
    frame, audit = engine._prepare(path, config)
    assert audit["ok"], audit["errors"]
    return frame, audit["config"]


def _same(actual, expected):
    pd.testing.assert_frame_equal(actual.X, expected.X, check_exact=True)
    np.testing.assert_array_equal(actual.y, expected.y, strict=True)
    pd.testing.assert_frame_equal(actual.meta, expected.meta, check_exact=True)
    assert actual.diagnostics == expected.diagnostics


def _build(path, directory):
    frame, config = _input(path)
    events = []
    build = apollo_cache.apollo_partition_extractor(frame, config, extract_features, directory=directory,
                                                   source_sha=digest(path), progress=events.append)
    batch = build(frame, config)
    return len(batch.y), sum(not e["cache_hit"] for e in events if e["stage"] == "apollo_feature_cache")


def test_persistent_cache_matches_partitions_and_task_pooling(tmp_path):
    path, directory = tmp_path / "input.csv", tmp_path / "features"
    _source(path)
    frame, config = _input(path)
    raw = Mock(wraps=extract_features)
    events = []
    def make_build(canonical, cfg):
        return apollo_cache.apollo_partition_extractor(canonical, cfg, raw, directory=directory,
                                                      source_sha=digest(path), progress=events.append)

    build = make_build(frame, config)
    outer = frame[frame["_animal"] != "DT2"]
    _same(build(outer, config, training=True), extract_features(outer, config, training=True))
    _same(build(frame, config), extract_features(frame, config))
    assert [c.args[0]["_animal"].nunique() for c in raw.call_args_list] == [1, 1, 1]
    entries = sorted(directory.rglob("manifest.json"))
    assert len(entries) == 3
    for manifest in entries:
        b = apollo_cache._load(manifest.parent, manifest.parent.name)
        assert not b.X.to_numpy(copy=False).flags.writeable
        assert isinstance(b.y, np.memmap) and not b.y.flags.writeable

    pooled = deepcopy(config)
    pooled["label_pooling"] = "locomotion"
    pooled["models"] = ["random_forest"]
    pooled["tuning"]["threads"] = 2
    actual = make_build(frame, pooled)(frame, pooled)
    _same(actual, extract_features(frame, pooled))
    assert raw.call_count == 3
    assert len(list(directory.rglob("manifest.json"))) == 3
    assert sum(e.get("cache_hit") is True for e in events) == 3

    partial = frame.iloc[1:80]
    _same(build(partial, config), extract_features(partial, config))
    assert raw.call_count == 4
    assert len(list(directory.rglob("manifest.json"))) == 3
    changed = frame.copy()
    changed.loc[0, "acc_y"] += 0.2
    _same(make_build(changed, config)(changed, config), extract_features(changed, config))
    assert raw.call_count == 5
    assert len(list(directory.rglob("manifest.json"))) == 4


def test_damaged_cache_rebuild_and_bypass_for_augmentation(tmp_path):
    path, directory = tmp_path / "input.csv", tmp_path / "features"
    _source(path)
    frame, config = _input(path)
    raw = Mock(wraps=extract_features)
    def new(cfg):
        return apollo_cache.apollo_partition_extractor(frame, cfg, raw, directory=directory, source_sha=digest(path))
    new(config)(frame, config)
    manifest = next(directory.rglob("manifest.json"))
    matrix = manifest.with_name("X.npy")
    matrix.write_bytes(b"damaged")
    _same(new(config)(frame, config), extract_features(frame, config))
    assert raw.call_count == 4
    augmented = deepcopy(config)
    augmented["training"]["rare_phase_augmentation"] = True
    assert new(augmented) is raw
    with pytest.raises(ValueError, match="verified source"):
        apollo_cache.apollo_partition_extractor(frame, config, raw, directory=directory, source_sha="bad")


def test_simultaneous_builders_publish_each_animal_once(tmp_path):
    path, directory = tmp_path / "input.csv", tmp_path / "features"
    _source(path)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = [executor.submit(_build, path, directory) for _ in range(2)]
        a, b = (future.result(timeout=90) for future in futures)
    assert a[0] == b[0] and a[1] + b[1] == 3
    assert len(list(directory.rglob("manifest.json"))) == 3
    assert not list(directory.rglob(".*-*"))
