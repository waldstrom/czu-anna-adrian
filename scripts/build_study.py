"""Publish a verified, trusted Apollo FULL run. Never use downloaded joblibs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from deer_studio.study_models import MODEL_IDS, ROOT, _load
from scripts.roc_auc import write_summaries


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data, *, compact=False):
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(data, allow_nan=False, **options) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(checked, context):
    if not checked:
        raise ValueError(f"Inconsistent FULL evidence: {context}")


def verified(folder, *names):
    evidence = read(folder / "completion.json")
    hashes = {f["path"]: f["sha256"] for f in evidence["files"]}
    require(evidence["phase"] == "cv", folder)
    for name in names:
        require(digest(folder / name) == hashes[name], folder / name)
    return hashes


def package(folder, dest, input_hash):
    """Export the all-data fit and check native CPU predictions after reload."""
    asset = "models/xgboost_final.joblib"
    hashes = verified(folder, asset, "config.json", "deployment_fits.json")
    record, = read(folder / "deployment_fits.json")
    bundle = joblib.load(folder / asset)
    require(record["asset"] == asset and bundle["purpose"].startswith("deployment fit")
            and bundle["config"] == read(folder / "config.json")
            and bundle["feature_names"] == record["feature_order"]
            and bundle["classes"] == bundle["label_encoder"].classes_.tolist() == record["fitted_classes"]
            and bundle["input_sha256"] == input_hash, folder)
    dest.mkdir(exist_ok=True, parents=True)
    model = bundle["model"]
    model.set_params(device="cpu", n_jobs=2)
    model.save_model(dest / "model.ubj")
    metadata = {k: bundle[k] for k in ("purpose", "config", "classes", "feature_names", "selected_params", "input_sha256")}
    metadata.update(id=folder.name, medians=bundle["imputer"].statistics_.tolist(),
                    training_windows=record["training_windows"], original_sha256=hashes[asset],
                    sha256=digest(dest / "model.ubj"))
    write(dest / "model.json", metadata)
    reloaded = _load(dest, folder.name)
    names = metadata["feature_names"]
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.standard_normal((64, len(names))), columns=names)
    x.iloc[::3, ::2] = np.nan
    x.iloc[0] = np.nan
    original = bundle["imputer"].transform(x)
    fresh = reloaded["imputer"].transform(x)
    np.testing.assert_array_equal(original, fresh)
    np.testing.assert_array_equal(model.predict_proba(original), reloaded["model"].predict_proba(fresh))


def verify_splits(isolation, animals, inner):
    outer = isolation["outer"]
    require(isolation["strategy"] == "leave_one_animal_out" and len(outer) == animals,
            "expected one outer fold per individual")
    for split in outer:
        require(all(split[key]["passed"] for key in ("raw_split", "training_features", "test_features"))
                and split["raw_split"]["validation_groups_disjoint"]
                and len(split["inner"]) == inner, "outer split")
        for fold in split["inner"]:
            require(fold["within_outer_training"] and fold["raw_split"]["validation_groups_disjoint"]
                    and all(fold[key]["passed"] for key in ("raw_split", "training_features", "validation_features")),
                    "inner split")


def curve(y, probability, ap):
    """Use all OOF scores for AP, preserve both extremes in the small display curve."""
    precision, recall, _ = precision_recall_curve(y, probability)
    require(np.isclose(-np.diff(recall) @ precision[:-1], ap, atol=1e-9, rtol=0), "average precision")
    # Keep both sides of vertical jumps, including at complete recall.
    indices = np.unique(np.searchsorted(-recall, np.linspace(-1, 0, 101)))
    indices = np.unique(np.r_[indices, indices[1:] - 1, len(recall) - 1])[::-1]
    return np.column_stack([recall[indices], precision[indices]]).round(7).tolist()


def importance(folder, folds):
    # The same macro-F1 drop is repeated once per class in the long table.
    table = pd.read_csv(folder / "importance_summary.csv")
    drops = table[["fold", "scope", "family", "mean_macro_f1_drop"]].drop_duplicates()
    require(not drops.duplicated(["fold", "scope", "family"]).any(), "permutation summary")
    groups = drops.groupby(["scope", "family"]).mean_macro_f1_drop.agg(["mean", "std", "count"])
    require((groups["count"] == folds).all(), "permutation coverage")
    return [{"scope": scope, "feature": name, "value": row["mean"], "sd": row["std"]}
            for (scope, name), row in groups.sort_values("mean", ascending=False).iterrows()]


def summarize(folder, row, plan, submission):
    hashes = verified(folder, "partition_isolation.json", "metrics_summary.json", "config.json",
                      "predictions_oof.csv", "importance_summary.csv", "probability_columns.json",
                      "timings.csv", "tuning_trials.csv", "audit.json")
    config = read(folder / "config.json")
    animals = plan["animal_ids"]
    verify_splits(read(folder / "partition_isolation.json"), len(animals), submission["inner_splits"])
    trials = pd.read_csv(folder / "tuning_trials.csv")
    require(trials.groupby("outer_fold").size().to_dict()
            == {str(f): submission["trials"] for f in [*range(1, len(animals) + 1), "final"]},
            "tuning completeness")
    results = read(folder / "metrics_summary.json")[row.model]
    pooled = results["pooled"]
    columns = read(folder / "probability_columns.json")
    labels = list(columns.values())
    keys = ["animal_id", "session_id", "raw_start_row", "raw_end_row"]
    data = pd.read_csv(folder / "predictions_oof.csv", float_precision="round_trip",
                       usecols=[*keys, "label", "prediction", "fold", *columns])
    require(len(data) == row.n_windows == pooled["n_windows"]
            and not data.duplicated(keys).any()
            and set(data.animal_id) == set(animals)
            and data[["animal_id", "fold"]].drop_duplicates().fold.nunique() == len(animals)
            and data.groupby("animal_id").fold.nunique().eq(1).all(), folder)
    matrix = confusion_matrix(data.label, data.prediction, labels=labels)
    require(labels == pooled["confusion_matrix"]["labels"]
            and matrix.tolist() == pooled["confusion_matrix"]["matrix"]
            and matrix.sum() == len(data)
            and np.isclose(matrix.trace() / len(data), row.accuracy)
            and np.isclose((2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))).mean(),
                           row.pooled_macro_f1), "reported metrics")
    classes = []
    for (column, label), item in zip(columns.items(), pooled["per_class"], strict=True):
        require(item["label"] == label, "probability columns")
        ap = item["average_precision"]
        classes.append({**{k: item[k] for k in ("label", "support", "precision", "recall", "f1", "animals", "bouts")},
                        "ap": ap, "pr": curve(data.label == label, data[column], ap)})
    individuals = [{"id": a["animal_id"], "windows": a["n_windows"], "accuracy": a["accuracy"],
                    "macro_f1": a["macro_f1"]} for a in results["per_animal"]]
    imp = importance(folder, len(animals))
    model = {"id": folder.name, "name": row.label, "algorithm": row.model,
             "mag": config["features"]["include_magnetometer"], "packaged": folder.name in MODEL_IDS,
             "accuracy": pooled["accuracy"], "macro_f1": pooled["macro_f1"],
             "animal_macro_f1": row.animal_macro_f1, "intervals": results["bootstrap"]["intervals"],
             "classes": classes, "confusion": matrix.tolist(), "animals": individuals,
             "importance": [i for i in imp if i["scope"] == "feature"],
             "predictions_sha256": hashes["predictions_oof.csv"]}
    return model, imp, pd.read_csv(folder / "timings.csv").assign(id=folder.name), results


def paper_example(cv, dest):
    """Preserve native-clock held-out targets for the single example session."""
    folder = cv / "motion-6"
    verified(folder, "split_summary.json", "predictions_oof.csv", "probability_columns.json")
    fold, = [r for r in read(folder / "split_summary.json") if r["test_animals"] == ["DT1"]]
    probabilities = list(read(folder / "probability_columns.json"))
    keys = ["session_id", "animal_id", "fold", "timestamp", "window_start_ns", "label", "prediction"]
    data = pd.read_csv(folder / "predictions_oof.csv", usecols=keys + probabilities, float_precision="round_trip")
    example = data.loc[data.session_id == "032_DT1_3"].copy()
    require("DT1" not in fold["train_animals"] and set(example.animal_id) == {"DT1"}
            and set(example.fold) == {fold["fold"]}, "example animal identity")
    # First row of 032_DT1_3.txt, taken as a local wall clock with unknown zone.
    offsets = example.window_start_ns - pd.Timestamp("2019-03-14 14:35:03.300").value
    require((offsets >= 0).all() and (offsets % 10**9 == 0).all(), "original sample grid")
    example["elapsed_seconds"] = offsets // 10**9
    example["timestamp"] = pd.to_datetime(example.window_start_ns).dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    example[["timestamp", "elapsed_seconds", "label", "prediction", *probabilities]].to_csv(
        dest / "paper_example.csv", index=False)


def build(run, dest):
    plan = read(run / "plan.json")
    submission = read(run / "submission.json")
    scheduler = read(run / "scheduler.json")
    paper = pd.read_csv(run / "outputs/paper/comparisons.csv", float_precision="round_trip")
    require(plan["preset"] == "full" and scheduler["status"] == "completed"
            and scheduler["completed_folds"] == scheduler["total_folds"] == len(paper) * len(plan["animal_ids"])
            and set(paper.stage_id) == {arm["id"] for arm in plan["arms"]}
            and set(MODEL_IDS).issubset(paper.stage_id)
            and paper.status.eq("completed").all() and not paper.demo.any()
            and paper.input_sha256.nunique() == paper.n_windows.nunique() == 1
            and paper.groupby("classes").targets_sha256.nunique().eq(1).all(), "run summary")
    dest.mkdir(parents=True, exist_ok=True)
    cv = run / "outputs/cv"
    models, importance_rows, timings = [], [], []
    summaries = {}
    for row in paper.itertuples():
        folder = cv / row.stage_id
        print("Verifying", row.stage_id, flush=True)
        model, imp, timing, summaries[row.stage_id] = summarize(folder, row, plan, submission)
        if model["packaged"]:
            package(folder, dest / folder.name, row.input_sha256)
        models.append(model)
        importance_rows.extend(dict(id=folder.name, **i) for i in imp)
        timings.append(timing)
    models.sort(key=lambda m: (not m["packaged"], len(m["classes"]), -m["macro_f1"]))
    summary = read(cv / MODEL_IDS[0] / "audit.json")["summary"]
    evidence = {"run_id": submission["id"], "folds": scheduler["completed_folds"],
                "elapsed_seconds": scheduler["elapsed_seconds"], "animals": len(plan["animal_ids"]),
                "windows": int(paper.n_windows.iloc[0]), "trials": submission["trials"],
                "inner_splits": submission["inner_splits"], "input_sha256": paper.input_sha256.iloc[0],
                "rows": summary["row_count"], "sessions": summary["session_count"],
                "models": models}
    write(dest / "evaluation.json", evidence, compact=True)
    write(dest / "provenance.json", {key: plan[key] for key in ("scientific_identity", "source_hashes")})
    paper.to_csv(dest / "comparisons.csv", index=False)
    pd.concat(timings).to_csv(dest / "timings.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(dest / "importance.csv", index=False)
    overview, classes, curves, animals = [], [], [], []
    for m in models:
        overview.append({**{k: m[k] for k in ("id", "name", "algorithm", "mag", "packaged", "accuracy",
                                               "macro_f1", "animal_macro_f1", "predictions_sha256")},
                         "classes": len(m["classes"]), "n_windows": evidence["windows"],
                         **{f"{metric}_{key}": bounds[key] for metric, bounds in m["intervals"].items()
                            for key in ("lower", "upper")}})
        animals.extend({"model_id": m["id"], **a} for a in m["animals"])
        for c in m["classes"]:
            classes.append({"model_id": m["id"], **{k: v for k, v in c.items() if k != "pr"}})
            curves.extend({"model_id": m["id"], "label": c["label"], "recall": r, "precision": p}
                          for r, p in c["pr"])
    for filename, rows in [("overall", overview), ("classes", classes), ("pr", curves), ("animals", animals)]:
        pd.DataFrame(rows).to_csv(dest / f"{filename}.csv", index=False)
    write_summaries(dest / "roc_auc", {m["id"]: summaries[m["id"]] for m in models})
    paper_example(cv, dest)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Trusted local Apollo FULL directory including scheduler receipts")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.run, args.output)
