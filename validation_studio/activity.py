"""Bounded, process-safe diagnostic history for local Studio preparations and runs."""
from contextlib import closing
import json
import logging
import math
from pathlib import Path
import sqlite3
import time

from .runtime import now


_HISTORY = 20_000
_TAIL = 160
_LOG = logging.getLogger(__name__)


def _event(update, level, at=None):
    result = {"stage": str(update.get("stage") or "status")[:80], "level": level,
              "message": str(update.get("message") or "")[:2400]}
    for key, value in update.items():
        if key in result or key == "at" or len(result) >= 32 or len(key) > 64:
            continue
        if isinstance(value, str):
            result[key] = value[:240]
        elif isinstance(value, (bool, int)) or isinstance(value, float) and math.isfinite(value):
            result[key] = value
    if at:
        result["at"] = at
    return result


class ActivityLog:
    """One instance per producer. SQLite serializes other producers and live readers."""

    def __init__(self, directory):
        self.path = Path(directory) / "activity.sqlite3"
        self.last_event = None
        self.last_sample = {}

    def record(self, update, *, level="info", force=False):
        event = _event(update, level)
        if not event["message"] or (not force and event == self.last_event):
            return
        # Sample intermediate counts separately for each file or importance
        # calculation. Completion and errors bypass sampling.
        sample = None
        if update.get("event") == "file_progress":
            sample = ("file", update.get("file_index"))
        elif update.get("event") == "file_complete":
            self.last_sample.pop(("file", update.get("file_index")), None)
        elif event["stage"] == "importance" and update.get("model"):
            sample = tuple(update.get(k) for k in ("stage", "stage_id", "phase", "model", "fold", "animal"))
            if update.get("group_total") is not None and update.get("group_index") == update["group_total"]:
                self.last_sample.pop(sample, None)
                sample = None
        if sample is not None and level == "info" and not force:
            current = time.monotonic()
            if current - self.last_sample.get(sample, -float("inf")) < 1.0:
                return
            self.last_sample[sample] = current
        try:
            # Short transactions release file handles between progress updates
            # on Windows shares. The default rollback journal works without WAL.
            with closing(sqlite3.connect(self.path, timeout=.25)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, entry TEXT NOT NULL)")
                row = json.dumps({**event, "at": now()}, ensure_ascii=False, allow_nan=False)
                last_id = db.execute("INSERT INTO events (entry) VALUES (?)", (row,)).lastrowid
                if last_id > _HISTORY:
                    db.execute("DELETE FROM events WHERE id <= ?", (last_id - _HISTORY,))
            self.last_event = event
        except (sqlite3.Error, OSError) as error:
            # A locked/unwritable diagnostic store cannot abort a scientific run.
            _LOG.debug("Cannot persist activity in %s: %s", self.path, error)


def worker_log_tail(directory):
    try:
        with (directory / "worker.log").open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 16384))
            return stream.read(16384).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _rows(directory, query, params):
    path = directory / "activity.sqlite3"
    if path.is_file():
        try:
            # Use native paths, including mapped disks and UNC workspaces.
            # SQLite URI authorities are build-dependent on Windows.
            with closing(sqlite3.connect(path, timeout=.25)) as db:
                rows = db.execute(query, params).fetchall()
            return [(index, json.loads(entry)) for index, entry in rows]
        except (sqlite3.Error, OSError, ValueError) as error:
            _LOG.debug("Cannot read activity in %s: %s", path, error)
    return []


def _saved_status(status, latest):
    # Older workspaces still have status snapshots and sometimes a traceback.
    events = []
    progress = status.get("progress") or {}
    if not latest and progress.get("message"):
        events.append(_event(progress, "info", status.get("updated_at") or status.get("created_at")))
    error = status.get("error")
    if error and not any(e["level"] == "error" and e["message"] == str(error)[:2400] for e in latest[-2:]):
        events.append(_event({"stage": status.get("status"), "message": error}, "error", status.get("updated_at")))
    return events


def read_activity(directory, status, *, include_worker=False):
    rows = _rows(directory, "SELECT id, entry FROM events ORDER BY id DESC LIMIT ?", (_TAIL,))
    events = [event for _, event in reversed(rows)]
    events.extend(_saved_status(status, events))
    return {"events": events[-_TAIL:], "truncated": bool(rows and rows[-1][0] > 1) or len(events) > _TAIL,
            "worker_log": worker_log_tail(directory) if include_worker else ""}


def _line(event):
    details = " ".join(f"{k}={v}" for k, v in event.items() if k not in {"at", "level", "stage", "message"})
    line = f"{event.get('at', '')} [{event['level'].upper()}] [{event['stage']}] {event['message']}"
    return (line + ("  " + details if details else "") + "\n")


def activity_history(directory, status, *, include_worker=False):
    # Pin the upper bound once so a long-running job/download can finish.
    # Release the database between pages, before yielding to a slow client.
    head = _rows(directory, "SELECT id, entry FROM events ORDER BY id DESC LIMIT 1", ())
    upper = head[0][0] if head else 0
    previous = 0
    latest = []
    while previous < upper:
        page = _rows(directory, "SELECT id, entry FROM events WHERE id > ? AND id <= ? ORDER BY id LIMIT 128",
                     (previous, upper))
        if not page:
            yield "Some older activity records are no longer available.\n"
            break
        if page[0][0] > previous + 1:
            yield f"{page[0][0] - previous - 1:,} earlier activity records are no longer retained.\n"
        yield "".join(_line(event) for _, event in page)
        previous = page[-1][0]
        latest = (latest + [e for _, e in page[-2:]])[-2:]
    saved = _saved_status(status, latest)
    if saved:
        yield "".join(_line(event) for event in saved)
    elif not upper:
        yield "No activity has been recorded yet.\n"
    if include_worker:
        tail = worker_log_tail(directory)
        if tail:
            yield "\nWorker output (latest 16 KiB)\n" + tail
