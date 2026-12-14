"""Replay *only held-out animals* with the Studio 10 Hz importer.

Run as python -m scripts.check_sampling RUN_DIR TXT_DIR on a trusted local
FULL run. The fold joblib files can execute code. Never use external uploads.
No model fitting, class selection or threshold search occurs here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.build_study import digest, read, require, verified
from validation_studio.engine import _predict
from validation_studio.features import extract_features
from validation_studio.field_engine import _rows
from validation_studio.metrics import basic_scores
from validation_studio.study_models import MODEL_IDS, ROOT

KEYS = ["model_id", "animal_id", "session_id", "window_start_ns", "window_end_ns"]


def recording(task):
    from validation_studio.recordings import load_recording

    path, animal, models, method = task
    data, _ = load_recording(path, paper_codes=True, force_10hz=method == "grid")
    require(set(data.animal_id) == {animal}, f"{path.name} animal identity")
    outputs = []
    for sensor in (True, False):
        batch = None
        for folder, asset, fold in models:
            config = read(folder / "config.json")
            if config["features"]["include_magnetometer"] != sensor:
                continue
            bundle = joblib.load(folder / asset)
            require(bundle["purpose"].startswith("outer-fold evaluation") and bundle["fold"] == fold
                    and bundle["config"] == config, asset)
            if batch is None:
                features = config["features"]
                config["tuning"]["threads"] = 2
                # No label filtering. Only the matched native OOF targets
                # supply reference behaviour, after computing predictions.
                batch = extract_features(_rows(data, config, inference=True), config)
            require(config["features"] == features, "shared sensor schema")
            bundle["model"].set_params(device="cpu", n_jobs=2)
            called, _ = _predict(bundle, batch.X, bundle["classes"])
            outputs.append(pd.DataFrame({"model_id": folder.name, "animal_id": animal, "session_id": path.stem,
                                         "window_start_ns": batch.meta.window_start_ns,
                                         "window_end_ns": batch.meta.window_end_ns, method: called}))
    print(path.name, method, len(data), "samples", flush=True)
    return pd.concat(outputs, ignore_index=True)


def sensitivity(run, source, workers):
    plan = read(run / "plan.json")
    require(plan["preset"] == "full", "FULL run required")
    files = {r["name"]: r["sha256"] for r in plan["source_hashes"] if r["name"].endswith(".txt")}
    for name, checksum in files.items():
        require(digest(source / name) == checksum, name)
    assignments = {animal: [] for animal in plan["animal_ids"]}
    originals = []
    for key in MODEL_IDS:
        folder = run / "outputs/cv" / key
        verified(folder, "split_summary.json", "config.json", "predictions_oof.csv")
        oof = pd.read_csv(folder / "predictions_oof.csv", usecols=[*KEYS[1:], "label", "prediction", "fold"])
        for split in read(folder / "split_summary.json"):
            animal, = split["test_animals"]
            fold = split["fold"]
            require(animal not in split["train_animals"] and split["isolation"]["passed"]
                    and set(oof.loc[oof.fold == fold, "animal_id"]) == {animal}, "animal holdout")
            asset = f"models/xgboost_fold_{fold:02}.joblib"
            verified(folder, asset)
            assignments[animal].append((folder, asset, fold))
        originals.append(oof.assign(model_id=key))
    targets = pd.concat(originals, ignore_index=True)
    pairs = targets[["session_id", "animal_id"]].drop_duplicates()
    require(len(pairs) == len(files) and set(pairs.session_id + ".txt") == set(files), "recording coverage")
    matched = targets
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for method in ["default", "grid"]:
            tasks = [(source / (session + ".txt"), animal, assignments[animal], method)
                     for session, animal in pairs.itertuples(index=False, name=None)]
            predictions = pd.concat(pool.map(recording, tasks), ignore_index=True)
            matched = matched.merge(predictions, on=KEYS, how="left", validate="one_to_one")
    results = []
    for key, group in matched.groupby("model_id"):
        for animal, frame in [("pooled", group), *group.groupby("animal_id")]:
            subset = frame.dropna(subset=["default", "grid"])
            require(len(subset) == len(frame), f"incomplete matched targets for {animal}")
            native = basic_scores(subset.label, subset.prediction)
            grid = basic_scores(subset.label, subset.grid)
            default = basic_scores(subset.label, subset["default"])
            results.append({"model_id": key, "animal_id": animal, "native_windows": len(frame),
                            "matched_windows": len(subset),
                            "agreement": np.mean(subset.prediction == subset.grid),
                            "native_accuracy": native["accuracy"], "grid_accuracy": grid["accuracy"],
                            "native_macro_f1": native["macro_f1"], "grid_macro_f1": grid["macro_f1"],
                            "default_accuracy": default["accuracy"], "default_macro_f1": default["macro_f1"],
                            "default_agreement": np.mean(subset.prediction == subset["default"])})
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("source", type=Path, help="Folder containing all original study TXT files")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "sampling.csv")
    args = parser.parse_args()
    results = sensitivity(args.run, args.source, args.workers)
    print(results[results.animal_id == "pooled"].to_string(index=False))
    results.to_csv(args.output, index=False)
