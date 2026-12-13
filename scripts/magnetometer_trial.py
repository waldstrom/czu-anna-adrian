"""Matched exploratory experiment: red-deer feature pruning and magnetic indices.

Usage:
    python -m scripts.magnetometer_trial --csv PATH/TO/Revised_continuous_logger_data.csv --out feature_trial
    python -m scripts.magnetometer_trial --csv PATH/TO/Revised_continuous_logger_data.csv --out feature_trial_all --all-animals

The Studio's original, audited 140-feature Motion representation is computed
separately per animal. The revised continuous CSV remains unchanged.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from validation_studio import engine, metrics
from validation_studio.features import FeatureBatch, extract_features, feature_spec
from validation_studio.overnight import automatic_threads, fixed_config
from validation_studio.screening import FIXED_PARAMS

SEED, EPS = 42, 1e-9
VARIANTS = ("full_mag", "no_mag", "compact_mag", "full_mag_corr",
            "no_mag_corr", "compact_mag_corr", "compact_mag_corr_gain")


def revision_config(threads=None):
    """Exact schema of the revised continuous importer; no guessed sampling clock."""
    columns = {"animal_id": "Animal_ID", "label": "Category", "timestamp": "Timestamp",
               "date": None, "time": None, "session": "Recording_ID",
               "acc_x": "Acc_x", "acc_y": "Acc_y", "acc_z": "Acc_z",
               "mag_x": "Mag_x", "mag_y": "Mag_y", "mag_z": "Mag_z",
               "supplied_vedba": None}
    cfg = fixed_config({"recognized": True, "config": {
        "columns": columns, "timestamp_format": "ISO8601", "timestamp_policy": "exact_elapsed",
        "input_stage": "raw", "animal_id_policy": "literal", "sampling_hz": 10.,
        "expected_animals": 7, "unlabelled_policy": "context_only"}}, threads=threads)
    cfg["features"].update(multitemporal="context_v1", motion="motion_v1",
                           motion_source="filtered", relative_posture=False, raw_gait=False)
    cfg["models"] = ["xgboost"]
    cfg["training"] = {"rare_phase_augmentation": False, "class_weight": "off"}
    return cfg


def magnetic_columns(columns):
    """All local and contextual magnetometry columns in the original design."""
    return [name for name in columns if name.startswith("mag_") or "__mag_" in name]


def _safe_ratio(numerator, denominator):
    a, b = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    return np.divide(a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan),
                     where=np.abs(b) > EPS)


def compact_magnetometer(X):
    """Scalar magnetometer indices with no raw magnetic XYZ features.

    Invariant to a common orthogonal rotation of the acceleration/magnetic
    sensor frames, but NOT to hard-/soft-iron distortion or non-rigid collars.
    """
    base = X.drop(columns=magnetic_columns(X.columns)).copy()
    mag = X[[f"mag_{axis}__mean" for axis in "xyz"]].to_numpy(float)
    acc = X[[f"acc_{axis}__mean" for axis in "xyz"]].to_numpy(float)
    norm_mag, norm_acc = np.linalg.norm(mag, axis=1), np.linalg.norm(acc, axis=1)
    mag_sigma = X[[f"mag_{axis}__std" for axis in "xyz"]].to_numpy(float)
    sigma = np.linalg.norm(mag_sigma, axis=1)
    base["mi_1s__field_mean_vector_norm"] = norm_mag
    base["mi_1s__axis_rms"] = sigma
    base["mi_1s__axis_cv"] = _safe_ratio(sigma, norm_mag)
    # A gravity *proxy*, not calibrated inclination or anatomical head posture.
    base["mi_1s__gravity_field_cosine"] = np.clip(
        _safe_ratio(np.einsum("ij,ij->i", acc, mag), norm_acc * norm_mag), -1, 1)
    for width in (3, 10, 30):
        prefix = f"ctx_{width}s__mag_"
        strength = X[prefix + "magnitude_mean"].to_numpy(float)
        magnitude_std = X[prefix + "magnitude_std"].to_numpy(float)
        vector_rms = X[prefix + "vector_rms"].to_numpy(float)
        base[f"mi_{width}s__field_magnitude"] = strength
        base[f"mi_{width}s__field_cv"] = _safe_ratio(magnitude_std, strength)
        base[f"mi_{width}s__direction_dispersion"] = X[prefix + "direction_dispersion"].to_numpy(float)
        base[f"mi_{width}s__center_angle"] = X[prefix + "center_angle"].to_numpy(float)
        base[f"mi_{width}s__half_angle"] = X[prefix + "half_angle"].to_numpy(float)
        base[f"mi_{width}s__relative_vector_rms"] = _safe_ratio(vector_rms, strength)
    base["mi_3to30s__relative_field_change"] = _safe_ratio(
        base["mi_3s__field_magnitude"] - base["mi_30s__field_magnitude"],
        base["mi_30s__field_magnitude"])
    return base.replace([np.inf, -np.inf], np.nan)


def training_sample(y, animal_ids, *, per_animal=1800, seed=SEED):
    """Equal-animal sampling with extra rare-class representation on training only."""
    rng = np.random.default_rng(seed)
    y, animal_ids = np.asarray(y, dtype=str), np.asarray(animal_ids, dtype=str)
    keep = set()
    for animal in np.unique(animal_ids):
        indices = np.flatnonzero(animal_ids == animal)
        keep.update(rng.choice(indices, min(per_animal, len(indices)), replace=False).tolist())
        for label in np.unique(y[indices]):
            subset = indices[y[indices] == label]
            keep.update(rng.choice(subset, min(80, len(subset)), replace=False).tolist())
    return np.asarray(sorted(keep), dtype=int)


def prune_correlations(X_train, labels, animal_ids, *, threshold=.95):
    """Rank-centered within-animal Spearman filter, fit ONLY on training animals."""
    if not 0 < threshold < 1:
        raise ValueError("Correlation threshold must lie between zero and one.")
    rows = training_sample(labels, animal_ids)
    sample, sample_animals = X_train.iloc[rows], np.asarray(animal_ids, dtype=str)[rows]
    coverage = sample.notna().mean().to_dict()
    variable = [c for c in X_train if coverage[c] >= .10 and sample[c].dropna().nunique() >= 2]
    preference = lambda c: (coverage[c], 2 if c.startswith("mi_") else
                            1 if "__mean" in c else 0, 1 if "_3s__" in c else 0, -len(c))
    order = sorted(variable, key=lambda c: tuple(-v for v in preference(c)) + (c,))
    groups = pd.Series(sample_animals, index=sample.index)
    ranked = sample[order].groupby(groups, sort=False).rank(pct=True)
    ranked -= ranked.groupby(groups, sort=False).transform("mean")
    corr = ranked.corr(min_periods=min(60, max(3, len(sample) // 20)))
    selected, removed = [], {}
    for c in order:
        sibling = next((s for s in selected if pd.notna(corr.at[c, s]) and
                        abs(corr.at[c, s]) >= threshold), None)
        if sibling is None:
            selected.append(c)
        else:
            removed[c] = f"within-animal Spearman correlation with {sibling}: {corr.at[c, sibling]:+.4f}"
    for c in X_train:
        if c not in variable:
            removed[c] = "Undefined, constant or <10% finite in training sample"
    if not selected:
        raise ValueError("No training predictors survive correlation pruning.")
    return [c for c in X_train if c in selected], removed


def gain_prune(train, y, meta, config, *, keep_fraction=.80, fit=None):
    """EXPLORATORY tree gain: refitted on training animals, not outer test data."""
    if not 0 < keep_fraction <= 1:
        raise ValueError("Keep fraction must be in (0,1].")
    if fit is None:
        fit = engine._fit(FeatureBatch(train, y, meta, {}), "xgboost",
                          FIXED_PARAMS["xgboost"], config, SEED)
    gains = dict(zip(fit["feature_names"], np.asarray(fit["model"].feature_importances_, dtype=float)))
    ranked = sorted(train.columns, key=lambda c: (-gains.get(c, 0.), c))
    count = max(min(25, len(ranked)), int(np.ceil(len(ranked) * keep_fraction)))
    retain = set(ranked[:count])
    return ([c for c in train if c in retain],
            {c: f"training-only tree gain={gains.get(c, 0.):.6g}" for c in train if c not in retain})


def build_feature_table(raw, config):
    """Let independent recordings share the worker budget, then verify each animal."""
    table = extract_features(raw, config)
    if table.meta.empty:
        raise ValueError("No labeled one-second windows survived feature extraction.")

    def selection(positions):
        # Canonically ordered animals occupy a slice of the input and output.
        if len(positions) and positions[-1] - positions[0] + 1 == len(positions):
            return slice(positions[0], positions[-1] + 1)
        return positions

    groups = table.meta.groupby("animal_id", sort=False).indices
    for animal, raw_positions in raw.groupby("_animal", sort=False).indices.items():
        rows = raw.iloc[selection(raw_positions)]
        positions = selection(groups.get(animal, []))
        animal_batch = FeatureBatch(table.X.iloc[positions], table.y[positions],
                                    table.meta.iloc[positions], table.diagnostics)
        engine._verify_feature_isolation(rows, animal_batch, config)
    return table


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True,
                        help="Importer-generated Revised_continuous_logger_data.csv")
    parser.add_argument("--out", type=Path, default=Path("feature_trial_results"))
    parser.add_argument("--holdout", default="DT5")
    parser.add_argument("--all-animals", action="store_true",
                        help="Exploratory LOAO with fixed fits; not nested model tuning")
    parser.add_argument("--threads", type=int, default=automatic_threads(),
                        help="CPU thread budget for table construction and model fits (default: automatic)")
    parser.add_argument("--correlation", type=float, default=.95)
    parser.add_argument("--keep-gain", type=float, default=.80)
    args = parser.parse_args(argv)
    if not args.csv.is_file():
        parser.error(f"CSV not found: {args.csv}")
    if args.threads < 1:
        parser.error("--threads must be at least one")
    args.out.mkdir(parents=True, exist_ok=True)
    config = revision_config(args.threads)
    started = perf_counter()
    print(f"Reading and auditing {args.csv.name}...", flush=True)
    raw, audit = engine._prepare(args.csv, config)
    preparation_seconds = perf_counter() - started
    if not audit["ok"]:
        raise ValueError("Source audit failed: " + "; ".join(e["message"] for e in audit["errors"]))
    config = audit["config"]
    animals = sorted(str(a) for a in raw["_animal"].unique())
    if len(animals) != 7 or args.holdout not in animals:
        raise ValueError(f"Need the seven DT animals and a valid holdout, found: {animals}")
    if len(feature_spec(config)) != 140:
        raise ValueError("The source must use the existing 140-feature Motion extractor.")
    print(f"Audited {len(raw):,} rows in {preparation_seconds:.1f} s. "
          f"Building the one-second feature table with a budget of {args.threads} threads...", flush=True)
    started = perf_counter()
    table = build_feature_table(raw, config)
    del raw
    table_seconds = perf_counter() - started
    print(f"Verified {len(table.X):,} windows × {len(table.X.columns)} features "
          f"in {table_seconds:.1f} s.", flush=True)
    animal_ids = table.meta["animal_id"].to_numpy(str)
    # These representations use only the signal within each recording.
    bases = {"full_mag": table.X, "no_mag": table.X.drop(columns=magnetic_columns(table.X.columns)),
             "compact_mag": compact_magnetometer(table.X)}
    holdouts = animals if args.all_animals else [args.holdout]
    results, decisions, predicted_tables, class_scores = [], [], {}, []
    for holdout in holdouts:
        is_test = animal_ids == holdout
        if not is_test.any():
            raise ValueError(f"No labeled one-second targets for held-out animal {holdout}.")
        train_y, heldout_y = table.y[~is_test], table.y[is_test]
        train_meta = table.meta.loc[~is_test].reset_index(drop=True)
        test_meta = table.meta.loc[is_test].reset_index(drop=True)
        partitions = {name: (X.loc[~is_test].reset_index(drop=True), X.loc[is_test].reset_index(drop=True))
                      for name, X in bases.items()}
        for n_classes in (7, 6):
            def labels(y):
                return (np.where(np.isin(y, ["Running", "Trotting"]), "Fast locomotion", y)
                        if n_classes == 6 else y)
            y_train, y_test = labels(train_y), labels(heldout_y)
            all_labels = sorted(np.unique(np.concatenate([y_train, y_test])))
            compact_corr_fit = None
            for variant in VARIANTS:
                name = variant.replace("_corr_gain", "").replace("_corr", "")
                X_train, X_test = partitions[name]
                chosen, removed = list(X_train), {}
                if variant == "compact_mag_corr_gain":
                    # Same training animals, label task, predictors, parameters and seed.
                    columns, previous_removals, fit = compact_corr_fit
                    chosen, discarded = gain_prune(X_train[columns], y_train, train_meta, config,
                                                   keep_fraction=args.keep_gain, fit=fit)
                    removed = {**previous_removals, **discarded}
                elif "_corr" in variant:
                    chosen, removed = prune_correlations(
                        X_train, y_train, train_meta["animal_id"].to_numpy(str),
                        threshold=args.correlation)
                model = engine._fit(FeatureBatch(X_train[chosen], y_train, train_meta, {}),
                                    "xgboost", FIXED_PARAMS["xgboost"], config, SEED)
                if variant == "compact_mag_corr":
                    compact_corr_fit = (chosen, removed, model)
                pred, probs = engine._predict(model, X_test[chosen], all_labels)
                score = metrics.evaluate(y_test, pred, probs, all_labels,
                                         test_meta.assign(label=y_test))
                results.append({"holdout": holdout, "classes": n_classes, "variant": variant,
                                "n_train": len(y_train), "n_test": len(y_test),
                                "features_before": len(X_train.columns), "features_selected": len(chosen),
                                "macro_f1": score["macro_f1"], "accuracy": score["accuracy"],
                                "mcc": score["mcc"]})
                for class_row in score["per_class"]:
                    class_scores.append({"holdout": holdout, "classes": n_classes,
                                         "variant": variant, "label": class_row["label"],
                                         "support": class_row["support"], "predicted_support": class_row["predicted_support"],
                                         "precision": class_row["precision"], "recall": class_row["recall"],
                                         "f1": class_row["f1"]})
                for feature in X_train.columns:
                    decisions.append({"holdout": holdout, "classes": n_classes, "variant": variant,
                                      "feature": feature, "retained": feature in chosen,
                                      "reason": removed.get(feature, "Retained")})
                if args.all_animals:
                    predicted_tables[(holdout, n_classes, variant)] = test_meta[["animal_id"]].assign(
                        label=y_test, prediction=pred)
                print(f"{holdout} | {n_classes} classes | {variant}: "
                      f"F1={score['macro_f1']:.4f}, accuracy={score['accuracy']:.4f}, "
                      f"{len(chosen)} predictors", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(args.out / "scores.csv", index=False)
    pd.DataFrame(decisions).to_csv(args.out / "feature_decisions.csv", index=False)
    pd.DataFrame(class_scores).to_csv(args.out / "per_class_scores.csv", index=False)
    pairs = []
    for holdout in holdouts:
        for n_classes in (7, 6):
            row = df[(df.holdout == holdout) & (df.classes == n_classes)].set_index("variant")
            references = {"no_mag": "full_mag", "compact_mag": "no_mag",
                          "full_mag_corr": "full_mag", "no_mag_corr": "no_mag",
                          "compact_mag_corr": "compact_mag", "compact_mag_corr_gain": "compact_mag_corr"}
            for variant, baseline in references.items():
                pairs.append({"holdout": holdout, "classes": n_classes, "comparison": variant,
                              "reference": baseline,
                              "delta_macro_f1": row.at[variant, "macro_f1"] - row.at[baseline, "macro_f1"],
                              "delta_accuracy": row.at[variant, "accuracy"] - row.at[baseline, "accuracy"]})
    pd.DataFrame(pairs).to_csv(args.out / "paired_deltas.csv", index=False)
    source_hash = sha256()
    with args.csv.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            source_hash.update(part)
    (args.out / "design.json").write_text(json.dumps({
        "source": str(args.csv), "sha256": source_hash.hexdigest(), "heldout_animals": holdouts,
        "tasks": [7, 6], "seed": SEED, "params": FIXED_PARAMS["xgboost"],
        "correlation_threshold": args.correlation, "gain_keep_fraction": args.keep_gain,
        "correlation_method": "rank-centered within-animal Spearman, training animals only",
        "config": config,
        "limitations": ("Exploratory fixed-setting comparison, no nested tuning. "
                        "A holdout already used in feature development cannot be an independent confirmation. "
                        "Gains are training-only tree importances, not independent permutation importance. "
                        "Magnetic scalar invariance requires a shared sensor frame and does not "
                        "remove hard-iron distortions or collar placement effects.")
    }, indent=2, default=str), encoding="utf-8")
    if args.all_animals:
        aggregate = []
        for n_classes in (7, 6):
            for variant in VARIANTS:
                all_pred = pd.concat([predicted_tables[(animal, n_classes, variant)]
                                      for animal in holdouts], ignore_index=True)
                labels, predictions = all_pred["label"].to_numpy(str), all_pred["prediction"].to_numpy(str)
                score = metrics.basic_scores(labels, predictions)
                ci = metrics.cluster_bootstrap(labels, predictions, all_pred["animal_id"].to_numpy(str),
                                               repeats=1000, seed=SEED)
                interval = ci["intervals"].get("macro_f1", {})
                aggregate.append({"classes": n_classes, "variant": variant, **score,
                                  "macro_f1_ci_lower": interval.get("lower"),
                                  "macro_f1_ci_upper": interval.get("upper")})
        pd.DataFrame(aggregate).to_csv(args.out / "all_animal_scores.csv", index=False)
    print("Saved results:", args.out.resolve(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
