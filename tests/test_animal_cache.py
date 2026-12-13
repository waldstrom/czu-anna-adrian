"""Exact cached/uncached agreement including the nested and final fits."""
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from validation_studio import animal_cache, engine
from validation_studio.features import extract_features


@pytest.fixture
def source(tmp_path):
    records = []
    rng = np.random.default_rng(41)
    for animal in ["DT3", "DT1", "DT2"]:
        for i in range(120):
            if i == 60:  # an internal gap
                continue
            records.append({"Animal_ID": animal, "timestamp": pd.Timestamp("2024-08-01") +
                            pd.Timedelta(milliseconds=100*i), "session": "one",
                            "Category": ["0", "Running", "Trotting", "Resting", "Vigilance", "Walking"][i//20],
                            **dict(zip(("Acc_x", "Acc_y", "Acc_z", "Mag_x", "Mag_y", "Mag_z"), rng.normal(size=6)))})
    path = tmp_path/"source.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    config = engine.default_config()
    config.update(timestamp_policy="exact_elapsed", unlabelled_policy="context_only",
                  input_stage="raw", expected_animals=3, models=["random_forest"])
    config["validation"]["inner_splits"] = 2
    config["deployment"]["fit_final"] = True
    config["uncertainty"]["bootstrap_repeats"] = 0
    config["tuning"].update(trials=1, threads=1)
    canonical, audit = engine._prepare(path, config)
    assert audit["ok"], audit["errors"]
    return path, canonical, audit["config"]


@pytest.mark.parametrize("pooling,mag,maximum", [("off", True, 10), ("locomotion", False, 30)])
def test_exact_whole_animal_reuse_and_diagnostics(source, pooling, mag, maximum):
    _, canonical, config = source
    config["label_pooling"] = pooling
    config["features"].update(multitemporal="context_v1", motion="motion_v1", relative_posture=True,
                              raw_gait=True, include_magnetometer=mag, context_max_seconds=maximum)
    raw = Mock(wraps=extract_features)
    build = animal_cache.partition_extractor(canonical, config, raw)
    assert not raw.called
    rows = engine._eligible(canonical, config)
    for partition in [rows.iloc[:119], rows.iloc[119:], rows]:
        expected = extract_features(partition, config)
        actual = build(partition, config, training=True)
        pd.testing.assert_frame_equal(actual.X, expected.X, check_exact=True)
        np.testing.assert_array_equal(actual.y, expected.y)
        pd.testing.assert_frame_equal(actual.meta, expected.meta, check_exact=True)
        assert actual.diagnostics == expected.diagnostics
        assert engine._verify_feature_isolation(partition, actual, config)["passed"]
        actual.X.iloc[0, 0] = 999  # mutating a returned batch must not poison the cache
    assert raw.call_count == 3
    assert all(call.args[0]["_animal"].nunique() == 1 for call in raw.call_args_list)


def test_no_reuse_for_noncanonical_partitions_or_changed_inputs(source):
    _, canonical, config = source
    raw = Mock(wraps=extract_features)
    build = animal_cache.partition_extractor(canonical, config, raw)
    build(canonical.copy(), config)
    raw.reset_mock()
    changed = canonical.copy()
    changed.loc[0, "acc_x"] += 5
    for part in [canonical.iloc[1:], canonical.iloc[::-1], changed,
                 pd.concat([canonical.iloc[119:], canonical.iloc[:119]])]:
        build(part, config)
        assert raw.call_args.args[0] is part
    build(canonical, {**config, "label_pooling": "locomotion"})
    assert raw.call_count == 5
    for key, value in [("timestamp_policy", "exact"), ("unlabelled_policy", "legacy"),
                       ("training", {"rare_phase_augmentation": True}),
                       ("validation", {"strategy": "blocked_time"})]:
        assert animal_cache.partition_extractor(canonical, {**config, key: value}, raw) is raw


def test_engine_preserves_oof_predictions_inner_checks_and_final_fit(source, monkeypatch, tmp_path):
    path, _, config = source
    monkeypatch.setattr(engine, "_suggest_params",
                        lambda trial, name: {"n_estimators": trial.suggest_int("n_estimators", 3, 3)})
    raw = Mock(wraps=extract_features)
    monkeypatch.setattr(engine, "extract_features", raw)
    fast, plain = tmp_path/"cached", tmp_path/"reference"
    events = []
    first = engine.run_validation(path, deepcopy(config), fast, progress=events.append)
    assert raw.call_count == 3
    assert {event["animal"] for event in events if event["stage"] == "feature_animal"} == {"DT1", "DT2", "DT3"}
    assert {event["fold"] for event in events if event["stage"] == "outer_fit"} == {1, 2, 3}
    assert any(event["stage"] == "feature_reuse" and event["windows"] > 0 for event in events)
    assert any(event["stage"] == "deployment_saved" and event["model"] == "random_forest" for event in events)
    monkeypatch.setattr(animal_cache, "partition_extractor", lambda frame, config, extract, **kwargs: extract)
    second = engine.run_validation(path, deepcopy(config), plain)
    assert first["metrics"] == second["metrics"]
    assert first["deployment_fits"] == second["deployment_fits"]
    for filename in ("predictions_oof.csv", "tuning_trials.csv", "feature_diagnostics.json",
                     "partition_isolation.json", "split_summary.json"):
        assert (fast/filename).read_bytes() == (plain/filename).read_bytes(), filename


@pytest.mark.parametrize("augment", [False, True])
def test_parallel_runs_match_serial_for_unordered_partition_with_gaps(source, monkeypatch, augment):
    from validation_studio import features

    _, canonical, config = source
    config["features"].update(multitemporal="context_v1", motion="motion_v1",
                              relative_posture=True, raw_gait=True)
    config["label_pooling"] = "locomotion"
    config["training"]["rare_phase_augmentation"] = augment
    rows = canonical.drop(canonical.index[[51, 82, 125]]).sample(frac=1, random_state=42)
    expected = extract_features(rows, config, training=True)
    config["tuning"]["threads"] = 4
    monkeypatch.setattr(features, "_MIN_ROWS_PER_WORKER", 16)
    monkeypatch.setattr(features, "_MIN_PARALLEL_RUN_ROWS", 1)
    monkeypatch.setattr(features, "feature_budgets", lambda budget, longest: (budget, budget))
    actual = extract_features(rows, config, training=True)
    pd.testing.assert_frame_equal(actual.X, expected.X, check_exact=True)
    pd.testing.assert_frame_equal(actual.meta, expected.meta, check_exact=True)
    np.testing.assert_array_equal(actual.y, expected.y)
    assert actual.diagnostics == expected.diagnostics
    assert engine._verify_feature_isolation(rows, actual, config)["passed"]


def test_feature_worker_budget_shrinks_with_memory_and_longer_runs(monkeypatch):
    from types import SimpleNamespace

    import psutil
    from validation_studio.feature_parallel import feature_budgets

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=16 * 1024**3))
    assert feature_budgets(128, 2_000_000) == (64, 2)
    assert feature_budgets(3, 200_000) == (3, 3)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=1024))
    assert feature_budgets(128, 2_000_000) == (1, 1)
