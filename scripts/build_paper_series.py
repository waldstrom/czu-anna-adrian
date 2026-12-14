"""Publish the FULL study's scored windows, grouped by original recording.

After restoring the original logger exports and publishing evaluation.json, run
python -m scripts.build_paper_series "$RUN_DIR" from the repository root.
This reads only the TXT clocks, fold assignments and held-out predictions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_study import digest, read, require, verified, write
from validation_studio.metrics import basic_scores
from validation_studio.revision_data import _file_identity
from validation_studio.study_models import ROOT

SECOND = 1_000_000_000
BUDGETS = ("observed", "predicted", "observed_bouts", "predicted_bouts")


def session_info(path, checksum):
    require(digest(path) == checksum, path)
    logger, animal = _file_identity(path)
    clock = pd.read_csv(path, sep="\t", usecols=["Date", "Time hh:mm:ss.ddd"])
    stamps = pd.to_datetime(clock.Date + " " + clock["Time hh:mm:ss.ddd"], format="%d/%m/%Y %H:%M:%S.%f")
    first, last = stamps.iloc[0], stamps.iloc[-1]
    intervals = np.diff(stamps.to_numpy(dtype="datetime64[ns]").astype(np.int64))
    require(len(intervals) and (intervals > 0).all() and intervals.max() <= 150_000_000,
            f"{path.name} needs multiple time origins")
    seconds = (last - first).total_seconds()
    return {"id": path.stem, "animal": animal, "logger": logger, "rows": len(clock),
            "rate_hz": round((len(clock) - 1) / seconds, 6), "seconds": seconds,
            "start": first.isoformat(timespec="milliseconds"), "end": last.isoformat(timespec="milliseconds"),
            "models": {}}


def score_part(part, labels, session):
    """Run-length encode both tracks together, but count their bouts separately."""
    offsets = part.window_start_ns.to_numpy() - pd.Timestamp(session["start"]).value
    require((offsets >= 0).all() and (offsets % SECOND == 0).all()
            and (np.diff(offsets) > 0).all()
            and (part.window_end_ns - part.window_start_ns == SECOND).all()
            and (not len(offsets) or offsets[-1] / SECOND + 1 <= session["seconds"] + .15),
            f"window grid for {session['id']}")
    seconds = offsets // SECOND
    gap = np.diff(seconds, prepend=-2) != 1
    result = basic_scores(part.label, part.prediction) if len(part) else {"accuracy": None, "macro_f1": None}
    tracks = []
    cuts = gap.copy()
    for tag, values in (("observed", part.label), ("predicted", part.prediction)):
        codes = pd.Categorical(values, categories=labels).codes
        require((codes >= 0).all(), f"unknown {tag} behaviour")
        starts = gap | (np.diff(codes, prepend=-1) != 0)
        for key, selected in [(tag, codes), (tag + "_bouts", codes[starts])]:
            result[key] = dict(zip(labels, np.bincount(selected, minlength=len(labels)).tolist()))
        cuts |= starts
        tracks.append(codes)
    indices = np.flatnonzero(cuts)
    lengths = np.diff(np.r_[indices, len(part)])
    result["timeline"] = np.column_stack([seconds[indices], lengths, *(t[indices] for t in tracks)]).tolist()
    return result


def add_variant(folder, model, sessions, labels):
    hashes = verified(folder, "predictions_oof.csv", "split_summary.json", "probability_columns.json")
    require(hashes["predictions_oof.csv"] == model["predictions_sha256"]
            and labels == list(read(folder / "probability_columns.json").values()), model["id"])
    folds = {}
    for split in read(folder / "split_summary.json"):
        animal, = split["test_animals"]
        require(animal not in split["train_animals"] and split["isolation"]["passed"]
                and animal not in folds, f"holdout for {animal}")
        folds[animal] = split["fold"]
    data = pd.read_csv(folder / "predictions_oof.csv", usecols=[
        "session_id", "animal_id", "fold", "label", "prediction", "window_start_ns", "window_end_ns"])
    require(set(data.session_id) <= set(sessions), "unknown recording")
    data.sort_values(["session_id", "window_start_ns"], inplace=True, ignore_index=True)
    parts = data.groupby("session_id", sort=False)
    for key, session in sessions.items():
        part = parts.get_group(key) if key in parts.groups else data.iloc[:0]
        animal = session["animal"]
        fold = session.setdefault("fold", folds[animal])
        windows = session.setdefault("windows", len(part))
        require(len(part) == windows and fold == folds[animal]
                and part.animal_id.eq(animal).all() and part.fold.eq(fold).all(), key)
        session["models"][model["id"]] = score_part(part, labels, session)
    # Both tasks must target the exact same seconds, with the only semantic
    # difference being the merger of running and trotting for six classes.
    targets = data[["session_id", "window_start_ns", "label"]].copy()
    targets["label"] = targets.label.replace({"Running": "Fast locomotion", "Trotting": "Fast locomotion"})
    return targets


def build(run, source, dest):
    study = read(dest / "evaluation.json")
    plan = read(run / "plan.json")
    require(read(run / "submission.json")["id"] == study["run_id"] and plan["preset"] == "full"
            and plan["source"]["sha256"] == study["input_sha256"], "mismatched study")
    originals = read(dest / "provenance.json")["source_hashes"]
    require(originals == plan["source_hashes"], "mismatched source files")
    files = [session_info(source / x["name"], x["sha256"]) for x in originals if x["name"].endswith(".txt")]
    sessions = {s["id"]: s for s in sorted(files, key=lambda s: (s["animal"], s["start"]))}
    require(len(sessions) == study["sessions"] and sum(s["rows"] for s in files) == study["rows"],
            "recording coverage")
    classes = {}
    reference = None
    for model in study["models"]:
        key = model["id"]
        classes[key] = [c["label"] for c in model["classes"]]
        targets = add_variant(run / "outputs/cv" / key, model, sessions, classes[key])
        require(len(targets) == study["windows"] and (reference is None or targets.equals(reference)),
                f"mismatched targets for {key}")
        reference = targets
    rows = []
    for session in sessions.values():
        common = {k: v for k, v in session.items() if k != "models"}
        for key, scores in session["models"].items():
            budgets = {f"{tag}_{label}": n for tag in BUDGETS for label, n in scores[tag].items()}
            rows.append({**common, "model_id": key, "accuracy": scores["accuracy"],
                         "macro_f1": scores["macro_f1"], **budgets})
    pd.DataFrame(rows).to_csv(dest / "paper_series.csv", index=False)
    write(dest / "paper_series.json", {"run_id": study["run_id"], "classes": classes,
          "sessions": list(sessions.values())}, compact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "example_data/revision-dataset")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.run, args.source, args.output)
