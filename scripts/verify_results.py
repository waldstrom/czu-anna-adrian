"""Recompute the reported classification scores from the released held-out timelines.

Run with standard Python. Only the JSON and CSV summaries are read. This checks
agreement among the public results, not how the underlying models were fitted.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

MODELS = Path(__file__).resolve().parents[1] / "models"
ANIMALS = {f"DT{i}": i for i in range(1, 8)}
GAITS = {"Running": "Fast locomotion", "Trotting": "Fast locomotion"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path, *keys):
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in keys)
            require(key not in table, f"{path.name} has duplicate rows for {key}")
            table[key] = row
    return table


def compare(location, row, **expected):
    for key, value in expected.items():
        actual = row[key]
        equal = (isclose(float(actual), value, abs_tol=1e-12, rel_tol=0)
                 if isinstance(value, (int, float)) else actual == value)
        require(equal, f"{location} {key} is {actual}, expected {value}")


def scores(counts, labels):
    """Rows are observations, columns are predictions. Average only supported classes."""
    total = sum(counts.values())
    correct = sum(counts[label, label] for label in labels)
    classes = {}
    for label in labels:
        support = sum(counts[label, other] for other in labels)
        called = sum(counts[other, label] for other in labels)
        hit = counts[label, label]
        if support:
            classes[label] = dict(support=support, precision=hit / called if called else 0.0,
                                  recall=hit / support, f1=2 * hit / (support + called))
    return (dict(accuracy=correct / total, macro_f1=fmean(v["f1"] for v in classes.values())), classes)


def timeline(session, key, labels, row):
    """Count one-second windows directly from run lengths, preserving gaps between bouts."""
    where = f"{session['id']} / {key}"
    result = session["models"][key]
    counts = Counter()
    budgets = {name: Counter() for name in ("observed", "predicted", "observed_bouts", "predicted_bouts")}
    targets = []
    end, old_truth, old_call = 0, None, None
    for segment in result["timeline"]:
        require(len(segment) == 4 and all(type(v) is int for v in segment), f"{where} invalid segment")
        start, length, ref, pred = segment
        require(start >= end and length > 0 and start + length <= session["seconds"] + 0.15,
                f"{where} overlapping or invalid interval at second {start}")
        require(0 <= ref < len(labels) and 0 <= pred < len(labels), f"{where} invalid class at second {start}")
        truth, call = labels[ref], labels[pred]
        counts[truth, call] += length
        for tag, label, previous in (("observed", truth, old_truth), ("predicted", call, old_call)):
            budgets[tag][label] += length
            if start != end or previous != label:
                budgets[tag + "_bouts"][label] += 1
        # Changes of prediction alone must not split an observed interval.
        if truth != old_truth or start != end:
            targets.append([start, start + length, truth])
        else:
            targets[-1][1] += length
        end, old_truth, old_call = start + length, truth, call

    require(sum(counts.values()) == session["windows"] > 0, f"{where} window count differs")
    metrics, _ = scores(counts, labels)
    compare(where, result, **metrics)
    compare(f"paper_series.csv {where}", row, **metrics,
            **{field: value for field, value in session.items() if field != "models"})
    for tag, budget in budgets.items():
        expected = {label: budget[label] for label in labels}
        require(result[tag] == expected, f"{where} {tag} counts differ")
        compare(f"paper_series.csv {where}", row, **{f"{tag}_{k}": v for k, v in expected.items()})
    return counts, targets, budgets["observed_bouts"]


def merge_gaits(targets):
    """Merge consecutive running and trotting seconds for the six-class comparison."""
    combined = []
    for start, end, label in targets:
        label = GAITS.get(label, label)
        if combined and combined[-1][1:] == [start, label]:
            combined[-1][1] = end
        else:
            combined.append([start, end, label])
    return combined


def verify(root=MODELS):
    study = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
    series = json.loads((root / "paper_series.json").read_text(encoding="utf-8"))
    require(series["run_id"] == study["run_id"], "Study run IDs differ")
    sessions = series["sessions"]
    models = study["models"]
    labels = {m["id"]: [c["label"] for c in m["classes"]] for m in models}
    require(len(labels) == len(models) == 20 and series["classes"] == labels, "Model or class lists differ")
    require(len({s["id"] for s in sessions}) == len(sessions) == 15, "Expected 15 distinct recordings")
    require({s["animal"] for s in sessions} == set(ANIMALS), "Expected animal IDs DT1 through DT7")
    compare("evaluation.json", study, rows=sum(s["rows"] for s in sessions), sessions=len(sessions),
            windows=sum(s["windows"] for s in sessions), animals=len(ANIMALS), folds=len(models) * len(ANIMALS))
    recordings = read_table(root / "paper_series.csv", "id", "model_id")
    overall = read_table(root / "overall.csv", "id")
    animals = read_table(root / "animals.csv", "model_id", "id")
    classes = read_table(root / "classes.csv", "model_id", "label")
    by_animal = {key: {animal: Counter() for animal in ANIMALS} for key in labels}
    bouts = {key: Counter() for key in labels}
    for session in sessions:
        sid, animal = session["id"], session["animal"]
        require(session["fold"] == ANIMALS[animal] and sid.split("_")[:2] == [session["logger"], animal],
                f"{sid} animal or fold differs")
        require(set(session["models"]) == set(labels), f"{sid} model coverage differs")
        span = (datetime.fromisoformat(session["end"]) - datetime.fromisoformat(session["start"])).total_seconds()
        compare(sid, session, seconds=span, rate_hz=round((session["rows"] - 1) / span, 6))
        reference = {}
        for key, names in labels.items():
            counts, targets, observed_bouts = timeline(session, key, names, recordings.pop((sid, key)))
            by_animal[key][animal].update(counts)
            bouts[key].update(observed_bouts)
            require(reference.setdefault(len(names), targets) == targets, f"{sid} / {key} observed seconds differ")
        require(merge_gaits(reference[7]) == reference[6], f"{sid} gait grouping differs")

    results = {}
    for model in models:
        key = model["id"]
        names = labels[key]
        grouped = by_animal[key]
        require(len(model["animals"]) == len(ANIMALS), f"{key} animal count differs")
        animal_scores = []
        for animal in model["animals"]:
            aid = animal["id"]
            metrics, _ = scores(grouped[aid], names)
            animal_scores.append(metrics["macro_f1"])
            compare(f"evaluation.json {key} / {aid}", animal, windows=sum(grouped[aid].values()), **metrics)
            compare(f"animals.csv {key} / {aid}", animals.pop((key, aid)), windows=sum(grouped[aid].values()), **metrics)
        pooled = sum(grouped.values(), Counter())
        matrix = [[pooled[ref, pred] for pred in names] for ref in names]
        require(matrix == model["confusion"], f"{key} pooled confusion matrix differs")
        metrics, per_class = scores(pooled, names)
        metrics["animal_macro_f1"] = fmean(animal_scores)
        compare(f"evaluation.json {key}", model, **metrics)
        compare(f"overall.csv {key}", overall.pop((key,)), n_windows=sum(pooled.values()), classes=len(names), **metrics)
        for entry in model["classes"]:
            label = entry["label"]
            n_animals = sum(any(obs == label for obs, pred in part) for part in grouped.values())
            expected = dict(per_class[label], animals=n_animals, bouts=bouts[key][label])
            compare(f"evaluation.json {key} / {label}", entry, **expected)
            compare(f"classes.csv {key} / {label}", classes.pop((key, label)), **expected)
        if model["packaged"]:
            results[key] = metrics
    require(not any((animals, classes, overall, recordings)), "Unexpected summary rows in the CSV tables")
    return study["windows"], results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=MODELS, help="Folder containing the study summaries")
    args = parser.parse_args(argv)
    try:
        windows, results = verify(args.models)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, csv.Error) as exc:
        print(f"Verification failed in {args.models} ({type(exc).__name__}) – {exc}", file=sys.stderr)
        return 1
    print("Verified 300 timelines across 15 recordings, 7 deer and 20 models.")
    print(f"All 140 animal holdouts and {windows:,} scored seconds per model agree with the summaries.")
    print(f"{'Packaged model':<21}{'Accuracy':>11}{'Macro F1':>11}{'Mean deer macro F1':>21}")
    for key, row in results.items():
        print(f"{key:<21}{row['accuracy']:>11.2%}{row['macro_f1']:>11.2%}{row['animal_macro_f1']:>21.2%}")
    print("Scores use held-out predictions. This check does not retrain models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
