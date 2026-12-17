"""Bounded feature extraction and incremental exports for desktop folder jobs."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import json

import numpy as np
import pandas as pd

from .runtime import write_json

BATCH_ROWS = 200_000
MAX_TRAIN_WINDOWS = 1_000_000
MAX_SESSIONS = 20_000
SECOND = 1_000_000_000
# Half the 30 s context window, a 1 s static estimate and SG filter support.
HALO = 18 * SECOND


@dataclass
class Section:
    data: pd.DataFrame
    name: str = ""
    anchor: int | None = None
    start: int | None = None
    stop: int | None = None
    resampled_seam: bool = False

    def core(self):
        if self.start is None:
            return self.data
        times = self.data.timestamp.to_numpy(dtype="datetime64[ns]").view("int64")
        left = times.searchsorted(self.start)
        right = times.searchsorted(self.stop) if self.stop is not None else len(times)
        return self.data.iloc[left:right]

    def trim(self, batch):
        if self.start is None or batch.X.empty:
            return
        starts = batch.meta.window_start_ns
        keep = starts.ge(self.start)
        if self.stop is not None:
            keep &= starts.lt(self.stop)
        batch.X = batch.X.loc[keep].reset_index(drop=True)
        batch.y = batch.y[keep.to_numpy()]
        batch.meta = batch.meta.loc[keep].reset_index(drop=True)


def _pieces(frames):
    for frame in frames:
        info = frame.attrs.get("source", {})
        # Never sort sessions alphabetically. Only adjacent, verified parts
        # of the same original file can supply one another's context.
        for _, segment in frame.groupby(["animal_id", "session"], sort=False):
            for start in range(0, len(segment), BATCH_ROWS):
                piece = segment.iloc[start:start+BATCH_ROWS].copy()
                piece.attrs.clear()
                yield piece, info


def _contiguous(left, right, previous, current, previous_session):
    a, b = left.iloc[-1], right.iloc[0]
    if a.animal_id != b.animal_id:
        return False, None
    same_part = current is previous and previous_session == b.session
    split = (previous.get("group_id") and previous.get("ends_part", previous.get("full_part"))
             and current.get("starts_part", current.get("full_part"))
             and previous["group_id"] == current.get("group_id")
             and previous["sha256"] == current["sha256"]
             and previous["part_index"] + 1 == current["part_index"]
             and previous["source_start"] + previous["source_rows"] == current["source_start"]
             and a.session.split("/", 1)[-1].rsplit("-", 1)[0] == b.session.split("/", 1)[-1].rsplit("-", 1)[0])
    if not (same_part or split):
        return False, None
    if split and previous.get("raw_end") and current.get("raw_start"):
        # A high-rate recording can lose several original samples without
        # leaving a 150 ms gap in the resampled data. Check both clocks.
        delta = (pd.Timestamp(current["raw_start"]) - pd.Timestamp(previous["raw_end"])).value
        rate = min(previous["median_hz"], current["median_hz"])
        cutoff = 150_000_000 if 9 <= rate <= 11 else round(1.5 * SECOND / rate)
        if delta <= 0 or delta > cutoff:
            return False, None
    distance = b.timestamp.value - a.timestamp.value
    if 0 < distance <= 150_000_000:
        return True, None
    if split and distance > 150_000_000 and (previous.get("resampled") or current.get("resampled")):
        from .recording_parts import bridge_samples
        extra = bridge_samples(left, right, previous, current)
        if len(extra):
            return True, extra
    return False, None


def sections(frames, log, *, live=False, training_labels=None):
    """Carry actual samples through internal cuts, retaining one grid per recording."""
    pending = previous = None
    sessions = annotation = 0
    previous_session = None
    # Return an early inference result after ~8 minutes of sensor time. The
    # right halo and global grid are identical to a regular processing cut.
    size = min(5_000, BATCH_ROWS) if live else BATCH_ROWS
    for piece, info in _pieces(frames):
        name = info.get("name", "")
        source_session = piece.session.iat[0]
        if pending is not None:
            join, bridge = _contiguous(pending, piece, previous, info, previous_session)
            if not join:
                yield Section(pending, previous.get("name", ""), anchor, start, None, resampled_seam)
                pending = None
        if pending is None:
            sessions += 1
            if sessions > MAX_SESSIONS:
                raise ValueError(f"Over {MAX_SESSIONS:,} sessions. Check clock resets and animal identifiers.")
            anchor = start = piece.timestamp.iat[0].value
            resampled_seam = False
            before = None
        else:
            if previous is not info:
                log(f"{name} · preserving the window grid and context across file parts")
                resampled_seam |= bool(previous.get("resampled") or info.get("resampled"))
            if bridge is not None:
                if training_labels is not None:
                    training_labels.label_samples(bridge)
                piece = pd.concat([bridge, piece], ignore_index=True)
            piece["session"] = pending.session.iat[0]
            before = pending
        if "label" in piece:
            # Allocate annotation IDs once, before any overlapping context
            # is retained. Per-class support counts then span all batches.
            labels = piece.label.fillna("").astype(str).str.strip()
            changes = labels.ne(labels.shift())
            if before is not None:
                changes.iat[0] = labels.iat[0] != str(before.label.iat[-1]).strip()
            piece["_annotation_id"] = changes.cumsum() + annotation
            annotation = int(piece["_annotation_id"].iat[-1])
        pending = piece if before is None else pd.concat([before, piece], ignore_index=True)
        del before
        previous, previous_session = info, source_session
        # Delay finalisation until the complete right-hand context is known.
        # The overlap on either side contributes signals, never extra targets.
        while len(pending) > size:
            times = pending.timestamp.to_numpy(dtype="datetime64[ns]").view("int64")
            next_row = times.searchsorted(start) + size
            if next_row >= len(times):
                break
            stop = anchor + ((times[next_row] - anchor) // SECOND) * SECOND
            if stop <= start or times[-1] <= stop + HALO:
                break
            end = times.searchsorted(stop + HALO, side="right")
            yield Section(pending.iloc[:end], name, anchor, start, stop, resampled_seam)
            size = min(40_000, BATCH_ROWS) if live else BATCH_ROWS
            cut = times.searchsorted(stop - HALO)
            pending = pending.iloc[cut:].reset_index(drop=True)
            start = stop
    if pending is not None:
        yield Section(pending, previous.get("name", ""), anchor, start, None, resampled_seam)


class Exports(ExitStack):
    """One continuous set of scientific tables, regardless of the batch count."""

    def __init__(self, out, job=None):
        super().__init__()
        self.out, self.job = out, job
        self.summary = {"counts": Counter(), "bout_count": 0, "bouts": []}
        self.budgets, self.frequencies = Counter(), Counter()
        self.features = self.predictions = self.bouts = self.previews = self.pairs = None
        self.offsets, self.sessions = [], []
        self.pending = None
        self.current = None
        self.traces = []

    def write_features(self, windows, X):
        first = self.features is None
        if first:
            self.features = self.enter_context(gzip.open(self.out / "features.csv.gz", "wt",
                newline="", encoding="utf-8", compresslevel=1))
        pd.concat([windows, X], axis=1).to_csv(self.features, header=first, index=False, chunksize=2000)

    def write_predictions(self, predicted, bouts, section=None, *, more=False):
        first = self.predictions is None
        if first:
            self.predictions = self.enter_context((self.out / "predictions.csv").open("w", encoding="utf-8", newline=""))
            self.bouts = self.enter_context((self.out / "bouts.csv").open("w", encoding="utf-8", newline=""))
        if section is not None and "observation_status" in predicted:
            if first:
                self.pairs = self.enter_context((self.out / "observed_predictions.csv").open(
                    "w", encoding="utf-8", newline=""))
            predicted[["animal_id", "session", "start", "end", "observed", "observation_status",
                       "prediction", "confidence", "label"]].to_csv(self.pairs, header=first, index=False)
            # Preserve the original label-independent predictions export.
            predicted = predicted.drop(columns=["observed", "observation_status"])
        predicted.to_csv(self.predictions, header=first, index=False)
        if section and self.job:
            from .field_jobs import sample_trace
            if self.current is None:
                self.current = {"counts": Counter(), "bout_count": 0, "bouts": []}
            columns = ["animal_id", "session", "timestamp", "acc_x", "acc_y", "acc_z", "vedba"]
            self.traces.append(sample_trace(section.core())[columns])
            # The live index already stores the complete signal. Bound the
            # independent legacy preview even on multi-week recordings.
            if len(self.traces) == 32:
                self.traces = [sample_trace(pd.concat(self.traces, ignore_index=True))]
        if self.pending is not None:
            tail, head = self.pending, bouts.iloc[0]
            if (tail["animal_id"] == head.animal_id and tail["session"] == head.session
                    and tail["label"] == head.label and pd.Timestamp(tail["end"]) == pd.Timestamp(head.start)):
                seconds = tail["seconds"] + head.seconds
                bouts.iloc[0, bouts.columns.get_loc("start")] = tail["start"]
                bouts.iloc[0, bouts.columns.get_loc("confidence")] = (
                    tail["confidence"] * tail["seconds"] + head.confidence * head.seconds) / seconds
                bouts.iloc[0, bouts.columns.get_loc("seconds")] = seconds
            else:
                bouts = pd.concat([pd.DataFrame([tail]), bouts], ignore_index=True)
            self.pending = None
        if more or (section and section.stop is not None):
            self.pending = bouts.iloc[-1].to_dict()
            bouts = bouts.iloc[:-1]
        self._append(bouts)
        if self.current is not None and section and section.stop is None:
            self.close_session()

    def _append(self, bouts):
        if bouts.empty:
            return
        bouts.to_csv(self.bouts, header=self.summary["bout_count"] == 0, index=False)
        for target in (self.summary, self.current):
            if target is None:
                continue
            target["bout_count"] += len(bouts)
            target["counts"].update(bouts.groupby("label", sort=False).seconds.sum().to_dict())
            target["bouts"].extend(bouts.head(300 - len(target["bouts"])).to_dict("records"))
        groups = bouts.groupby(["animal_id", "label"]).seconds
        self.budgets.update(groups.sum().to_dict())
        self.frequencies.update(groups.size().to_dict())

    def close_session(self):
        from .field_jobs import trace
        if self.pending is not None:
            self._append(pd.DataFrame([self.pending]))
            self.pending = None
        if self.current is None:
            return
        preview = trace(pd.concat(self.traces, ignore_index=True))
        self.current.update(trace=preview, windows=sum(self.current["counts"].values()))
        if not self.sessions:
            write_json(self.out / "trace.json", preview)
            self.previews = self.enter_context((self.job / "sessions.jsonl").open("wb"))
        self.offsets.append(self.previews.tell())
        self.previews.write((json.dumps(self.current, allow_nan=False, separators=(",", ":")) + "\n").encode())
        self.sessions.append(dict(animal=preview["id"], session=preview["session"], windows=self.current["windows"]))
        self.current = None
        self.traces = []

    def finish(self):
        self.close_session()
        if self.budgets:
            data = pd.DataFrame([{"animal_id": key[0], "label": key[1], "seconds": total, "bouts": self.frequencies[key]}
                                for key, total in self.budgets.items()])
            data["fraction"] = data.seconds / data.groupby("animal_id").seconds.transform("sum")
            data.to_csv(self.out / "time_budgets.csv", index=False)
        if len(self.sessions) > 1:
            write_json(self.job / "offsets.json", self.offsets)
            self.summary["sessions"] = self.sessions
            # The main chart defaults to the first session, with the full
            # collection available from the indexed previews.
            preview = json.loads((self.out / "trace.json").read_text(encoding="utf-8"))
            write_json(self.out / "trace.json", dict(preview, partial=True))
        self.summary["counts"] = dict(self.summary["counts"])
        return self.summary
