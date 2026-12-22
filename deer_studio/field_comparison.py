"""Compare observed behaviour with saved, one-second model predictions."""
from __future__ import annotations

import csv
from itertools import groupby
import math
from pathlib import Path

from . import field_activity
from .runtime import write_json


class _Counts:
    """Keep one contingency table per current animal and one for the pool."""

    def __init__(self, classes):
        self.matrix = [[0] * len(classes) for _ in classes]
        self.excluded = dict(gap=0, mixed=0, unknown=0, abstained=0)
        self.complete = 0

    def add_time(self, session, left=None, right=None):
        """Count complete grid seconds, including intervals without a test target."""
        origin = session["start_ns"]
        step = field_activity.SECOND
        n = (session["end_ns"] - origin) // step
        first = (left - origin) // step if left is not None else 0
        last = min(n, (right - origin + step - 1) // step) if right is not None else n
        self.complete += max(0, last - first)

    def add(self, rows, indices):
        for status, observed, prediction, count in rows:
            if status == "matched":
                if observed not in indices or prediction not in indices:
                    raise ValueError("Saved observations and predictions do not match the model classes.")
                self.matrix[indices[observed]][indices[prediction]] += count
            elif status in self.excluded:
                self.excluded[status] += count
            else:
                raise ValueError("Unknown observation status in this run. Repeat the analysis.")

    def merge(self, other):
        self.complete += other.complete
        for key, count in other.excluded.items():
            self.excluded[key] += count
        for target, source in zip(self.matrix, other.matrix):
            for i, count in enumerate(source):
                target[i] += count

    def scores(self, classes, *, detailed=False):
        # Same support rules as metrics.evaluate. Unobserved classes have
        # undefined scores even if the model called them in this selection.
        rows = []
        for i, label in enumerate(classes):
            support = sum(self.matrix[i])
            called = sum(row[i] for row in self.matrix)
            tp = self.matrix[i][i]
            rows.append(dict(label=label, support=support, predicted_support=called,
                             true_positives=tp, precision=tp / called if support and called else None,
                             recall=tp / support if support else None,
                             f1=2 * tp / (support + called) if support else None))
        f1 = [row["f1"] for row in rows if row["support"]]
        correct = sum(row["true_positives"] for row in rows)
        scored = sum(row["support"] for row in rows)
        windows = scored + sum(self.excluded.values())
        matched = scored + self.excluded["abstained"]
        result = dict(windows=windows, matched=matched, scored=scored, correct=correct,
                      complete_seconds=self.complete, without_prediction=self.complete - windows,
                      time_coverage=scored / self.complete if self.complete else None,
                      coverage=scored / windows if windows else None,
                      accuracy=correct / scored if scored else None,
                      macro_f1=sum(f1) / len(f1) if f1 else None, **self.excluded)
        if detailed:
            result.update(confusion=self.matrix, per_class=rows)
        return result


# Group in SQLite, so memory use does not scale with the number of windows
# or the number of distinct unsupported annotation strings. The raw argmax
# survives a display threshold in the original run and can be re-scored.
_GROUPS = """
    SELECT CASE WHEN observation_status = 'matched' AND confidence < ?
                THEN 'abstained' ELSE observation_status END,
           CASE WHEN observation_status = 'matched' THEN observed END,
           CASE WHEN observation_status = 'matched' THEN prediction END,
           COUNT(*)
    FROM windows WHERE sid = ?
"""


def compare(job: Path, classes: list[str], *, animal: str | None = None,
            session: int | None = None, start: float = 0, stop: float | None = None,
            threshold: float = 0) -> dict:
    """Score the selected predictions in one snapshot, including during a run.

    A visible window counts once if it overlaps the half-open time range.
    Abstentions apply only to otherwise comparable windows. Coverage is the
    fraction of all selected predictions that enter the confusion matrix.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Choose a confidence threshold from 0 to 1.")
    if not math.isfinite(start) or start < 0 or (stop is not None and
                                                (not math.isfinite(stop) or stop <= start)):
        raise ValueError("Choose a valid time interval in seconds.")
    if session is None and (start != 0 or stop is not None):
        raise ValueError("Select a recording before choosing a time interval.")
    indices = {label: i for i, label in enumerate(classes)}
    if not classes or len(indices) != len(classes):
        raise ValueError("Choose a model with distinct class labels.")

    pooled, animals = _Counts(classes), []
    with field_activity.reader(job) as db:
        time_sql, time_args = "", ()
        left = right = None
        if session is not None:
            row, left, right = field_activity.bounds(db, session, start, stop)
            if animal is not None and row["animal"] != animal:
                raise ValueError("The selected recording belongs to a different animal.")
            # One-second windows with end > left and start < right.
            time_sql, time_args = " AND start_ns > ? AND start_ns < ?", (left - 1_000_000_000, right)
            sessions = [row]
            scope_sql, scope_args = " AND sid = ?" + time_sql, (session, *time_args)
        elif animal is not None:
            sessions = db.execute("SELECT * FROM sessions WHERE animal = ?", (animal,))
            scope_sql, scope_args = " AND sid IN (SELECT id FROM sessions WHERE animal = ?)", (animal,)
        else:
            sessions = db.execute("SELECT * FROM sessions ORDER BY animal")
            scope_sql, scope_args = "", ()

        query = _GROUPS + time_sql + " GROUP BY 1, 2, 3"
        for animal_id, records in groupby(sessions, key=lambda row: row["animal"]):
            counts = _Counts(classes)
            for record in records:
                counts.add_time(record, left, right)
                counts.add(db.execute(query, (threshold, record["id"], *time_args)), indices)
            animals.append(dict(animal_id=animal_id, **counts.scores(classes)))
            pooled.merge(counts)
        if animal is not None and not animals:
            raise ValueError("The selected animal has no recordings in this run.")

        unknown_labels = {}
        if pooled.excluded["unknown"]:
            unknown_labels = dict(db.execute(
                "SELECT observed, COUNT(*) FROM windows WHERE observation_status = 'unknown'" +
                scope_sql + " GROUP BY observed ORDER BY COUNT(*) DESC, observed LIMIT 20", scope_args))

    return dict(classes=list(classes), threshold=threshold, animals=animals, unknown_labels=unknown_labels,
                scope=dict(animal=animal, session=session, start=start, stop=stop),
                **pooled.scores(classes, detailed=True))


def export_comparison(out: Path, metrics: dict) -> None:
    """Publish pooled metrics and CSV tables in model class order."""
    write_json(out / "comparison.json", metrics)
    with (out / "confusion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["observed", *metrics["classes"]])
        for label, counts in zip(metrics["classes"], metrics["confusion"]):
            writer.writerow([label, *counts])
    with (out / "class_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics["per_class"][0]))
        writer.writeheader()
        writer.writerows(metrics["per_class"])
