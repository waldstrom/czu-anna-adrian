"""Recompute pooled and per-deer ROC AUC from Apollo's held-out probabilities.

By default, read models/oof. To create it once, supply --import-cv pointing
to the original run's outputs/cv directory. No model fitting is involved.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score


MODELS = Path(__file__).resolve().parents[1] / "models"
CSV = "predictions_oof.csv"
PARQUET = "predictions_oof.parquet"
MAP = "probability_columns.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original_csv(path):
    """Restore the exact Apollo CSV representation, including the original decimal precision."""
    frame = pd.read_parquet(path, engine="pyarrow")
    probs = [c for c in frame if c.startswith("probability_")]
    frame[probs] = frame[probs].astype("float64")
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def pack_csv(raw, path):
    """Retain every column and reject any conversion that changes the source bytes."""
    frame = pd.read_csv(BytesIO(raw), float_precision="round_trip", keep_default_na=False)
    probs = [c for c in frame if c.startswith("probability_")]
    # XGBoost emits single-precision scores. Keep doubles whenever narrowing would lose data.
    scores = frame[probs]
    if np.array_equal(scores.to_numpy(), scores.to_numpy(dtype="float32")):
        frame[probs] = scores.astype("float32")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    enc = {c: "DELTA_BINARY_PACKED" for c in frame.select_dtypes(include="integer")}
    if "timestamp" in frame:
        enc["timestamp"] = "DELTA_BYTE_ARRAY"
    enc.update({c: "BYTE_STREAM_SPLIT" for c in probs})
    pq.write_table(table, path, compression="zstd", compression_level=5,
                   use_dictionary=[c for c in table.column_names if c not in enc], column_encoding=enc)
    require(original_csv(path) == raw, f"{path.parent.name} did not round-trip to the original CSV")


def aucs(data, columns):
    """Omit a class only when its binary ROC curve is undefined in this group."""
    scores = {}
    for column, label in columns.items():
        positive = data.label == label
        if positive.any() and not positive.all():
            scores[label] = roc_auc_score(positive, data[column])
    return scores


def candidate(raw, mapping, model, sessions):
    key = model["id"]
    require(sha256(raw).hexdigest() == model["predictions_sha256"], f"{key} {CSV} SHA-256 mismatch")
    columns = {f"probability_{i}": row["label"] for i, row in enumerate(model["classes"])}
    require(json.loads(mapping) == columns, f"{key} probability column map differs from evaluation.json")
    groups = ["session_id", "animal_id", "fold"]
    fields = groups + ["window_start_ns", "label", "model", *columns]
    data = pd.read_csv(BytesIO(raw), usecols=fields, float_precision="round_trip")
    require(data.model.eq(model["algorithm"]).all() and data.label.isin(columns.values()).all(),
            f"{key} unexpected algorithm or label")
    require(not data.duplicated(["session_id", "window_start_ns"]).any()
            and data.groupby(groups, dropna=False).size().to_dict() == sessions,
            f"{key} duplicate windows or different recording, deer or fold coverage")
    p = data[list(columns)].to_numpy(dtype=float)
    require(((p >= 0) & (p <= 1)).all() and np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6),
            f"{key} invalid probabilities")
    pooled = aucs(data, columns)
    for column, row in zip(columns, model["classes"]):
        label = row["label"]
        positive = data.label == label
        require(label in pooled and positive.sum() == row["support"]
                and abs(average_precision_score(positive, data[column]) - row["ap"]) <= 1e-9,
                f"{key} {label} support or average precision differs")
    animals = []
    for deer, part in data.groupby("animal_id"):
        scores = aucs(part, columns)
        require(scores, f"{key} {deer} has no eligible classes")
        animals.append(dict(model_id=key, animal_id=deer, windows=len(part),
                            eligible_classes=len(scores), macro_auc=np.mean(list(scores.values()))))
    overall = dict(model_id=key, pooled_macro_auc=np.mean(list(pooled.values())),
                   mean_deer_macro_auc=np.mean([row["macro_auc"] for row in animals]))
    classes = [dict(model_id=key, label=label, auc_ovr=score) for label, score in pooled.items()]
    return overall, classes, animals


def write_summaries(dest, summaries):
    """Extract reference tables from the scheduler reports verified by build_study."""
    overall, classes, animals = [], [], []
    for key, report in summaries.items():
        pooled = report["pooled"]
        deer = sorted(report["per_animal"], key=lambda a: a["animal_id"])
        overall.append(dict(model_id=key, pooled_macro_auc=pooled["auc_ovr_macro"],
                            mean_deer_macro_auc=mean(a["auc_ovr_macro"] for a in deer)))
        classes.extend(dict(model_id=key, label=c["label"], auc_ovr=c["auc_ovr"])
                       for c in pooled["per_class"])
        animals.extend(dict(model_id=key, animal_id=a["animal_id"], windows=a["n_windows"],
                            eligible_classes=a["auc_eligible_classes"], macro_auc=a["auc_ovr_macro"])
                       for a in deer)
    dest.mkdir(exist_ok=True)
    for name, rows in (("overall", overall), ("classes", classes), ("animals", animals)):
        pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False, lineterminator="\n")


def compare(reference, tables):
    for name, keys in [("overall", ["model_id"]), ("classes", ["model_id", "label"]),
                       ("animals", ["model_id", "animal_id"])]:
        path = reference / f"{name}.csv"
        expected = pd.read_csv(path).set_index(keys, verify_integrity=True).sort_index()
        computed = tables[name].set_index(keys, verify_integrity=True).sort_index()
        require(computed.index.equals(expected.index), f"{path} row coverage differs")
        for column in computed:
            matches = (computed[column] - expected[column]).abs() <= 1e-9
            if not matches.all():
                raise ValueError(f"{path} {column} differs at {computed.index[~matches][0]}")


def verify(root=MODELS, import_cv=None):
    study = json.loads((root / "evaluation.json").read_bytes())
    series = json.loads((root / "paper_series.json").read_bytes())
    sessions = {(s["id"], s["animal"], s["fold"]): s["windows"] for s in series["sessions"]}
    models = study["models"]
    require(study["run_id"] == series["run_id"] and sum(sessions.values()) == study["windows"],
            "Study run or window count differs")
    require(len(models) == len({m["id"] for m in models}) == 20, "Expected 20 distinct candidates")
    package = root / "oof"
    if import_cv is not None:
        require(not package.exists(), f"Refusing to replace {package}")
    else:
        require(package.is_dir(), f"Missing {package}. Use --import-cv with the original outputs/cv first.")
    overall, classes, animals = [], [], []
    # Keep a failed import out of the release. Verification alone needs no write access to the study.
    with TemporaryDirectory(dir=root if import_cv is not None else None) as tmp:
        staged = Path(tmp) / "oof"
        for model in models:
            key = model["id"]
            require(key not in ("", ".", "..") and Path(key).name == key, "Invalid candidate ID")
            folder = (import_cv or package) / key
            mapping = (folder / MAP).read_bytes()
            raw = ((folder / CSV).read_bytes() if import_cv is not None
                   else original_csv(folder / PARQUET))
            row, labels, deer = candidate(raw, mapping, model, sessions)
            overall.append(row)
            classes.extend(labels)
            animals.extend(deer)
            if import_cv is not None:
                dest = staged / key
                dest.mkdir(parents=True)
                (dest / MAP).write_bytes(mapping)
                pack_csv(raw, dest / PARQUET)
        tables = dict(overall=pd.DataFrame(overall), classes=pd.DataFrame(classes), animals=pd.DataFrame(animals))
        compare(root / "roc_auc", tables)
        if import_cv is not None:
            staged.rename(package)
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=MODELS,
                        help="Study folder with evaluation.json, paper_series.json and roc_auc/")
    parser.add_argument("--import-cv", type=Path, help=f"Read each <id>/{CSV} and {MAP} and create models/oof")
    parser.add_argument("--out", type=Path, help="New directory for full-precision overall, classes and animals CSVs")
    args = parser.parse_args(argv)
    try:
        if args.out is not None and args.out.exists():
            raise ValueError(f"Refusing to replace {args.out}")
        tables = verify(args.models, args.import_cv)
        if args.out is not None:
            args.out.mkdir(parents=True)
            for name, data in tables.items():
                data.to_csv(args.out / f"{name}.csv", index=False)
    except (OSError, EOFError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(tables["overall"].to_string(index=False))
    print(f"Verified {len(tables['classes'])} class AUCs and {len(tables['animals'])} animal holdouts.")


if __name__ == "__main__":
    main()
