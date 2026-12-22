"""Rebuild per-class feature shares for the packaged all-animal XGBoost fits.

Run python -m scripts.build_sensor_shap from the repository root. The scored
timelines identify eligible seconds only. No held-out model or prediction
contributes to the computed SHAP values, which describe the deployment fits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import xgboost as xgb

from scripts.build_study import read, require
from deer_studio.features import extract_features, feature_spec
from deer_studio.field_engine import _rows
from deer_studio.recordings import load_recording
from deer_studio.runtime import digest, write_json
from deer_studio.study_models import MODEL_IDS, ROOT, _load, evaluation, load_model

SECOND = 1_000_000_000
PER_ANIMAL = 256
SEED = 42
FAMILIES = ["Accelerometer", "Magnetometer", "VeDBA"]
FAMILY_INDEX = {"acceleration": 0, "posture": 0, "magnetometry": 1, "VeDBA": 2}
SOURCE = ROOT.parent / "example_data/revision-dataset"
VERSIONS = dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, xgboost=xgb.__version__)


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def feature_groups(record):
    """Partition each dictionary entry by computation, feature block, scale and sensor.

    Check contrasts first. For example, a 3 s minus 10 s VeDBA statistic
    belongs to the contrasts family, even though it uses only VeDBA.
    """
    prefix, stat = record["feature"].split("__", 1)
    sensor = FAMILIES[FAMILY_INDEX[record["family"]]]
    if prefix.startswith("ctx_"):
        block = "Temporal context"
        scale = prefix
        family = ("Cross-scale contrasts" if "_minus_" in prefix else
                  {"acceleration": "Acceleration context", "magnetometry": "Magnetic context",
                   "VeDBA": "VeDBA context"}[record["family"]])
    elif prefix.startswith("motion_"):
        block = "Motion"
        scale = prefix
        if stat.startswith(("acc_magnitude_", "acc_burst_")):
            family = "Magnitude variation"
        elif stat.startswith("dynamic_"):
            family = "Dynamic acceleration"
        elif stat.startswith("jerk_"):
            family = "Jerk"
        elif stat.startswith(("direction_", "static_")):
            family = "Orientation changes"
        elif stat in {"periodicity_strength", "dominant_frequency"}:
            family = "Periodicity"
        else:
            raise ValueError(f"Unclassified motion statistic: {stat}")
    elif prefix.startswith("posture_"):
        family = block = "Relative posture"
        scale = prefix
    else:
        require(prefix in {"acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z", "vedba"},
                f"Unclassified local signal: {prefix}")
        block = "Local statistics"
        scale = "local_1s"
        family = {"acceleration": "Acceleration axes", "magnetometry": "Magnetic axes",
                  "VeDBA": "Local VeDBA"}[record["family"]]
    return dict(sensor=sensor, family=family, block=block, scale=scale)


def grouped_shares(labels, absolute, assignments, key):
    """Use one partition of the same non-negative per-feature contributions."""
    groups = [a[key] for a in assignments]
    # Preserve the original three-column sensor export, including excluded sensors.
    names = FAMILIES if key == "sensor" else list(dict.fromkeys(groups))
    indices = np.array([names.index(group) for group in groups])
    classes = []
    for label, contributions in zip(labels, absolute):
        mean_abs = np.bincount(indices, weights=contributions, minlength=len(names))
        total = float(mean_abs.sum())
        percent = (100 * mean_abs / total).tolist() if total else None
        classes.append(dict(label=label, mean_abs=mean_abs.tolist(), total=total, percent=percent))
    return dict(names=names, feature_counts=np.bincount(indices, minlength=len(names)).tolist(), classes=classes)


def scored_seconds(session):
    """Check that all four models were evaluated on the same one-second grid."""
    start, end = map(pd.Timestamp, (session["start"], session["end"]))
    require((end - start).total_seconds() == session["seconds"], session["id"])
    offsets = None
    for key in MODEL_IDS:
        times = session["models"][key]["timeline"]
        seconds = np.array([t for first, count, _, _ in times for t in range(first, first + count)])
        require(len(seconds) == session["windows"] and (np.diff(seconds) > 0).all()
                and seconds[0] >= 0 and seconds[-1] + 1 <= session["seconds"] + .15
                and (offsets is None or np.array_equal(seconds, offsets)),
                f"{session['id']} scored grid for {key}")
        offsets = seconds
    return offsets


def sample_plan(series, study, hashes):
    """Uniform sample without replacement within deer, independent of class."""
    sessions = sorted(series["sessions"], key=lambda s: (s["animal"], s["start"]))
    require(series["run_id"] == study["run_id"] and len(sessions) == study["sessions"]
            and len({s["id"] for s in sessions}) == len(sessions)
            and {s["id"] + ".txt" for s in sessions} == set(hashes)
            and sum(s["rows"] for s in sessions) == study["rows"]
            and sum(s["windows"] for s in sessions) == study["windows"], "study coverage")
    groups = {}
    for s in sessions:
        groups.setdefault(s["animal"], []).append(s)
    require(len(groups) == study["animals"], "animal coverage")
    rng = np.random.default_rng(SEED)
    plan = []
    for animal, group in groups.items():
        count = sum(s["windows"] for s in group)
        require(count >= PER_ANIMAL, f"insufficient windows for {animal}")
        picks = np.sort(rng.choice(count, PER_ANIMAL, replace=False))
        start = 0
        for s in group:
            offsets = scored_seconds(s)
            stop = start + len(offsets)
            take = picks[(picks >= start) & (picks < stop)] - start
            plan.append(dict(id=s["id"], animal=animal, sha256=hashes[s["id"] + ".txt"],
                             seconds=offsets[take].tolist()))
            start = stop
    return plan


def recording_features(path, sample, session, schemas, cache=None, source_key=None):
    """Use full native-clock context, then retain the same scored seconds for both feature sets."""
    require(digest(path) == sample["sha256"], f"{path.name} checksum")
    times = pd.Timestamp(session["start"]).value + np.asarray(sample["seconds"], dtype=np.int64) * SECOND
    if cache:
        key = fingerprint([sample, source_key, session["start"], session["end"], session["rows"]])
        cached = cache / (key + ".parquet")
        if cached.is_file() and cached.with_suffix(".sha256").is_file():
            require(digest(cached) == cached.with_suffix(".sha256").read_text(), f"{path.name} cache checksum")
            frame = pd.read_parquet(cached)
            require(np.array_equal(frame.index, times), f"{path.name} cache grid")
            return {k: frame[k] for k in schemas}
    data, audit = load_recording(path, paper_codes=True)
    require(audit["sampling"] == "native" and audit["sessions"] == 1 and len(data) == session["rows"]
            and audit["animals"] == [session["animal"]]
            and all(pd.Timestamp(audit[x]) == pd.Timestamp(session[x]) for x in ("start", "end")),
            f"{path.name} native clock")
    output = {}
    for key, model in schemas.items():
        config = model["config"]
        batch = extract_features(_rows(data, config, inference=True), config)
        index = pd.Index(batch.meta.window_start_ns).get_indexer(times)
        require((index >= 0).all() and np.array_equal(batch.meta.window_end_ns.to_numpy()[index], times + SECOND)
                and list(batch.X.columns) == model["feature_names"], f"{path.name} {key} targets")
        selected = batch.X.iloc[index].copy()
        selected.index = times
        output[key] = selected
        del batch
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        pd.concat(output, axis=1).to_parquet(cached)
        cached.with_suffix(".sha256").write_text(digest(cached))
    return output


def sensor_shares(model, features):
    """Sum mean absolute class-margin contributions, then divide by the class total."""
    labels = model["classes"]
    spec = feature_spec(model["config"])
    require(list(features.columns) == model["feature_names"] == [f["feature"] for f in spec],
            "TreeSHAP feature order")
    assignments = [feature_groups(f) for f in spec]
    booster = model["model"].get_booster()
    data = xgb.DMatrix(model["imputer"].transform(features), nthread=2)
    values = booster.predict(data, pred_contribs=True, approx_contribs=False, strict_shape=True)
    require(values.shape == (len(features), len(labels), len(spec) + 1), "TreeSHAP shape")
    margin = booster.predict(data, output_margin=True, strict_shape=True)
    reconstructed = values.sum(axis=-1, dtype=np.float64)
    require(np.isfinite(values).all() and np.allclose(reconstructed, margin, rtol=1e-5, atol=5e-5),
            "TreeSHAP values plus bias must recover the raw class margins")
    # Each class output is explained on every sampled row. Exclude the bias.
    absolute = np.abs(values[:, :, :-1]).mean(axis=0, dtype=np.float64)
    sensor = grouped_shares(labels, absolute, assignments, "sensor")
    views = {key: grouped_shares(labels, absolute, assignments, key) for key in ("family", "block", "scale")}
    predictors = [dict(name=entry["feature"], **assignment, mean_abs=contributions.tolist())
                  for entry, assignment, contributions in zip(spec, assignments, absolute.T)]
    return dict(sha256=model["sha256"], feature_counts=sensor["feature_counts"],
                max_margin_error=float(np.abs(reconstructed - margin).max()), classes=sensor["classes"],
                views=views, predictors=predictors)


def build(source=SOURCE, cache=None, models_dir=ROOT):
    study = evaluation() if models_dir == ROOT else read(models_dir / "evaluation.json")
    series = read(models_dir / "paper_series.json")
    hashes = {r["name"]: r["sha256"] for r in read(models_dir / "provenance.json")["source_hashes"]
              if r["name"].endswith(".txt")}
    plan = sample_plan(series, study, hashes)
    sessions = {s["id"]: s for s in series["sessions"]}
    models = {key: load_model(key) if models_dir == ROOT else _load(models_dir / key, key)
              for key in MODEL_IDS}
    schemas = {}
    for key, model in models.items():
        parent = key.removesuffix("-6")
        require(series["classes"][key] == model["classes"] and model["input_sha256"] == study["input_sha256"]
                and model["training_windows"] == study["windows"] and model["feature_names"] == models[parent]["feature_names"]
                and model["config"]["features"] == models[parent]["config"]["features"], f"{key} metadata")
        schemas[parent] = models[parent]

    code = [Path(__file__), *(ROOT.parent / "deer_studio" / (stem + ".py") for stem in
            ["features", "motion_features", "multitemporal_features", "field_engine", "recordings"])]
    metadata = {key: digest(models_dir / key / "model.json") for key in models}
    source_key = fingerprint([VERSIONS, metadata, [digest(f) for f in code]])
    chunks = {}
    missing = []
    for sample in plan:
        label = sample["id"]
        path = source / (label + ".txt")
        if not path.is_file():
            missing.append(path.name)
            continue
        print(f"{label} · {len(sample['seconds'])} sampled windows", flush=True)
        chunks[label] = recording_features(path, sample, sessions[label], schemas, cache, source_key)
    require(not missing, f"restore missing recordings and retry: {missing}")
    results = {}
    for key, model in models.items():
        print(f"{key} · exact TreeSHAP", flush=True)
        features = pd.concat([chunks[s["id"]][key.removesuffix("-6")] for s in plan], ignore_index=True)
        require(len(features) == PER_ANIMAL * study["animals"], "matched feature counts")
        results[key] = dict(metadata_sha256=metadata[key], **sensor_shares(model, features))
    return dict(run_id=study["run_id"], input_sha256=study["input_sha256"],
                method="Exact TreeSHAP for the all-animal deployment fits, in raw class-margin units",
                aggregation="Sum of mean absolute feature contributions over the same sampled seconds for "
                            "every output class, excluding bias. Percentages divide by the within-class total.",
                grouping="Family, block, scale and sensor are alternative partitions of the same predictors. "
                         "In the sensor view, accelerometer includes posture and VeDBA is separate. "
                         "Per-predictor mean_abs follows the output order in classes.",
                sampling="Uniform without replacement per deer across all eligible seconds. "
                         "Offsets are zero-based seconds from the first recorded timestamp.",
                versions=VERSIONS, seed=SEED, per_animal=PER_ANIMAL, animals=study["animals"],
                windows=PER_ANIMAL * study["animals"], families=FAMILIES, sample_sha256=fingerprint(plan),
                samples=plan, models=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT, help="Directory with the study tables and fitted models")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, help="Optional directory for sampled feature tables, one per recording")
    parser.add_argument("--output", type=Path, help="Override the default <models>/sensor_shap.json")
    args = parser.parse_args(argv)
    output = args.output or args.models / "sensor_shap.json"
    write_json(output, build(args.source, args.cache, args.models))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
