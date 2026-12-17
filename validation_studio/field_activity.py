"""Live, bounded views over a run's activity on the original session clock.

One WAL transaction publishes windows, bouts and signal samples together. The
browser reads snapshots and never needs to open partially written export files.
The curve uses elapsed seconds. Calendar boundaries use integer milliseconds
on the original logger clock. SQL comparisons stay in integer nanoseconds.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
import csv
import io
import math
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

SECOND = 1_000_000_000
MAX_TRACKS = 2400
MAX_BOUTS = 5000
SIGNAL_BINS = 299  # up to eight distinct extrema per bin, plus two endpoints
DATABASE = "activity.sqlite3"
CHANNELS = ["acc_x", "acc_y", "acc_z", "vedba"]
SAMPLE = np.dtype([("ns", "<i8"), ("values", "<f4", 4)])
BLOCK = 64  # seconds per summary used only for very wide timeline views
MILLISECOND = 1_000_000
PROFILE_NS = 300 * SECOND  # five minutes on the wall clock, independent of session/batch start
MAX_CLOCK_MS = (2**63 - 1) // MILLISECOND

_SCHEMA = """
CREATE TABLE sessions (
    id INTEGER PRIMARY KEY, animal TEXT, session TEXT, start_ns INTEGER, end_ns INTEGER,
    windows INTEGER DEFAULT 0, bout_count INTEGER DEFAULT 0, UNIQUE(animal, session)
);
CREATE TABLE windows (
    sid INTEGER, start_ns INTEGER, end_ns INTEGER, label TEXT, prediction TEXT, confidence REAL,
    observed TEXT, observation_status TEXT, PRIMARY KEY (sid, start_ns)
) WITHOUT ROWID;
CREATE TABLE summaries (
    sid INTEGER, bin INTEGER, start_ns INTEGER, end_ns INTEGER, label TEXT, prediction TEXT,
    confidence REAL, observed TEXT, observation_status TEXT, n INTEGER, PRIMARY KEY (sid, bin)
) WITHOUT ROWID;
CREATE TABLE calendar (
    sid INTEGER, cell INTEGER, label TEXT, n INTEGER, confidence_sum REAL,
    matched INTEGER, disagree INTEGER, PRIMARY KEY (sid, cell, label)
) WITHOUT ROWID;
CREATE TABLE bouts (
    sid INTEGER, start_ns INTEGER, end_ns INTEGER, label TEXT, confidence REAL,
    PRIMARY KEY (sid, start_ns)
) WITHOUT ROWID;
CREATE INDEX filtered ON bouts(sid, label, start_ns);
CREATE TABLE budgets (sid INTEGER, label TEXT, seconds INTEGER, PRIMARY KEY (sid, label)) WITHOUT ROWID;
CREATE TABLE signal (
    sid INTEGER, scale INTEGER, start_ns INTEGER, end_ns INTEGER, samples BLOB,
    PRIMARY KEY (sid, scale, start_ns)
) WITHOUT ROWID;
CREATE TABLE progress (revision INTEGER);
INSERT INTO progress VALUES (0);
"""

# Count the displayed label (including Uncertain). As in the activity lanes,
# disagreement compares the raw top class to an unambiguous observation.
_PROFILE_VALUES = """
    label, COUNT(*), SUM(confidence), SUM(observation_status='matched'),
    SUM(observation_status='matched' AND observed<>prediction)
"""
# SQLite integer division truncates toward zero. Subtract one for a partial
# cell before the epoch to agree with floor division on the Python side.
_ADD_PROFILE = f"""
    INSERT INTO calendar
    SELECT sid, start_ns/{PROFILE_NS} - (start_ns%{PROFILE_NS}<0) AS cell, {_PROFILE_VALUES}
    FROM windows WHERE sid=? AND start_ns>=?
    GROUP BY cell, label
    ON CONFLICT(sid,cell,label) DO UPDATE SET
        n=n+excluded.n, confidence_sum=confidence_sum+excluded.confidence_sum,
        matched=matched+excluded.matched, disagree=disagree+excluded.disagree
"""

# Missing targets (e.g. a gap in a training fold) must never become labelled
# intervals at low resolution. A blank class here means "zoom for detail".
_AGGREGATE = f"""
    MIN(start_ns), MAX(end_ns),
    CASE WHEN MIN(label)=MAX(label) THEN MIN(label) ELSE '' END,
    CASE WHEN MIN(prediction)=MAX(prediction) THEN MIN(prediction) ELSE '' END,
    SUM(confidence * n) / SUM(n),
    CASE WHEN MIN(observed)=MAX(observed) THEN MIN(observed) ELSE '' END,
    CASE WHEN MAX(end_ns) - MIN(start_ns) > SUM(n) * {SECOND} THEN 'partial'
         WHEN MIN(observation_status)<>MAX(observation_status) OR MIN(observed)<>MAX(observed)
         THEN 'varied' ELSE MIN(observation_status) END,
    SUM(n)
"""


def _iso(ns):
    return str(np.datetime_as_string(np.datetime64(ns, "ns"), unit="ns" if ns % 1_000_000 else "ms"))


def _extrema(samples, size):
    """Keep complete measured rows at the extrema of each channel."""
    if size <= 8 or len(samples) <= 8:
        return samples
    values = samples["values"]
    tail = (-len(samples)) % size
    blocks = np.pad(values, ((0, tail), (0, 0)), mode="edge").reshape(-1, size, 4)
    starts = np.arange(0, len(samples), size)[:, None]
    low = starts + blocks.argmin(axis=1)
    high = starts + blocks.argmax(axis=1)
    return samples[np.unique(np.r_[0, low.ravel(), high.ravel(), len(samples)-1])]


class ActivityStore:
    """Append chronological one-second predictions, optionally with sensor data."""

    def __init__(self, job):
        self.path = Path(job) / DATABASE
        self.extents = {}

    def __enter__(self):
        self.db = sqlite3.connect(self.path)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.executescript("BEGIN;\n" + _SCHEMA + "COMMIT;")
        except Exception:
            self.db.close()
            raise
        return self

    def __exit__(self, *args):
        self.db.close()

    def add_extent(self, animal, session, start_ns, end_ns):
        """Retain leading/trailing unlabelled time for held-out predictions."""
        key = str(animal), str(session)
        a, b = self.extents.get(key, (int(start_ns), int(end_ns)))
        self.extents[key] = min(a, int(start_ns)), max(b, int(end_ns))

    def append(self, predicted, section=None):
        if predicted.empty:
            return
        samples = section.core() if section is not None else None
        with self.db:
            for (animal, session), group in predicted.groupby(["animal_id", "session"], sort=False):
                key = str(animal), str(session)
                starts = group.start.to_numpy("datetime64[ns]").view("int64")
                ends = group.end.to_numpy("datetime64[ns]").view("int64")
                first, last = int(starts[0]), int(ends[-1])
                if np.any(ends - starts != SECOND) or np.any(starts[1:] < ends[:-1]):
                    raise ValueError("Activity requires ordered, non-overlapping one-second predictions.")
                segment = None
                if samples is not None:
                    segment = samples[(samples.animal_id == animal) & (samples.session == session)]
                    if not segment.empty:
                        first = min(first, segment.timestamp.iat[0].value)
                        times = segment.timestamp.to_numpy("datetime64[ns]").view("int64")
                        step = int(np.median(np.diff(times))) if len(times) > 1 else 100_000_000
                        last = max(last, int(times[-1]) + step)
                current = self.db.execute("SELECT id,start_ns,end_ns FROM sessions WHERE animal=? AND session=?",
                                          key).fetchone()
                previous = None
                if current:
                    sid, origin, end = current
                    previous = self.db.execute("""SELECT start_ns,end_ns,label,confidence FROM bouts
                                                  WHERE sid=? ORDER BY start_ns DESC LIMIT 1""", (sid,)).fetchone()
                    if previous[1] > starts[0]:
                        raise ValueError("Overlapping activity batches. Check session IDs and recording order.")
                else:
                    sid = self.db.execute("SELECT COALESCE(MAX(id)+1,0) FROM sessions").fetchone()[0]
                    origin, end = self.extents.get(key, (first, last))
                    self.db.execute("INSERT INTO sessions(id,animal,session,start_ns,end_ns) VALUES (?,?,?,?,?)",
                                    (sid, *key, origin, end))
                observed = group.observed.fillna("").tolist() if "observed" in group else [""] * len(group)
                status = (group.observation_status.tolist() if "observation_status" in group
                          else ["matched" if v else "gap" for v in observed])
                values = zip(starts.tolist(), ends.tolist(), group.label, group.prediction,
                             group.confidence, observed, status)
                self.db.executemany("INSERT INTO windows VALUES (?,?,?,?,?,?,?,?)", ((sid, *v) for v in values))
                self._summarize(sid, origin, int(starts[0]))
                added = self._bouts(sid, starts, ends, group, previous)
                if segment is not None and not segment.empty:
                    self._signal(sid, segment)
                self.db.execute("""UPDATE sessions SET end_ns=?, windows=windows+?, bout_count=bout_count+?
                                   WHERE id=?""", (max(end, last), len(group), added, sid))
            self.db.execute("UPDATE progress SET revision=revision+1")

    def _summarize(self, sid, origin, first):
        # Recompute the one bin that can straddle the previous append.
        width = BLOCK * SECOND
        left = first - (first - origin) % width
        self.db.execute(f"""
            INSERT OR REPLACE INTO summaries
            SELECT sid, (start_ns - ?) / ? AS bin, {_AGGREGATE}
            FROM (SELECT *, 1 AS n FROM windows WHERE sid=? AND start_ns>=?)
            GROUP BY bin
        """, (origin, width, sid, left))
        # Only rows from this append. A cell straddling a batch boundary
        # accumulates its new seconds in the same transaction as the windows.
        self.db.execute(_ADD_PROFILE, (sid, first))
        self.db.execute("""
            INSERT INTO budgets
            SELECT sid, label, COUNT(*) FROM windows WHERE sid=? AND start_ns>=?
            GROUP BY label ON CONFLICT(sid,label) DO UPDATE SET seconds=seconds+excluded.seconds
        """, (sid, first))

    def _bouts(self, sid, starts, ends, group, previous):
        labels = group.label.to_numpy()
        split = (labels[1:] != labels[:-1]) | (starts[1:] != ends[:-1])
        pos = np.r_[0, np.flatnonzero(split) + 1]
        size = np.diff(np.r_[pos, len(starts)])
        first = starts[pos]
        last = ends[pos+size-1]
        conf = np.add.reduceat(group.confidence.to_numpy(float), pos) / size
        join = previous and previous[1] == first[0] and previous[2] == labels[0]
        if join:
            first[0] = previous[0]
            weight = (previous[1] - previous[0]) / (last[0] - first[0])
            conf[0] += weight * (previous[3] - conf[0])
        values = zip(first.tolist(), last.tolist(), labels[pos], conf.tolist())
        self.db.executemany("INSERT OR REPLACE INTO bouts VALUES (?,?,?,?,?)", ((sid, *v) for v in values))
        return len(pos) - int(bool(join))

    def _signal(self, sid, segment):
        # Store short, indexed binary blocks. Two additional levels keep broad
        # views bounded while preserving bursts in every selectable channel.
        data = np.empty(len(segment), dtype=SAMPLE)
        data["ns"] = segment.timestamp.to_numpy("datetime64[ns]").view("int64")
        data["values"] = segment[CHANNELS].to_numpy()
        for i in range(0, len(data), 16384):
            block = data[i:i+16384]
            for scale in (1, 64, 4096):
                self.db.execute("INSERT INTO signal VALUES (?,?,?,?,?)",
                                (sid, scale, int(block["ns"][0]), int(block["ns"][-1]),
                                 _extrema(block, scale).tobytes()))


@contextmanager
def reader(job):
    """Read one published snapshot even if another batch finishes meanwhile."""
    path = Path(job) / DATABASE
    if path.is_symlink() or not path.is_file():
        raise ValueError("No activity is available yet for this run.")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='progress'").fetchone():
            raise ValueError("The activity index is still being prepared.")
        yield db


def _revision(db):
    return db.execute("SELECT revision FROM progress").fetchone()[0]


def overview(job):
    try:
        with reader(job) as db:
            revision = _revision(db)
            if not revision:
                return None
            sessions = [dict(id=s["id"], animal=s["animal"], session=s["session"], start=_iso(s["start_ns"]),
                             seconds=(s["end_ns"] - s["start_ns"])/SECOND, windows=s["windows"],
                             bout_count=s["bout_count"]) for s in db.execute("SELECT * FROM sessions ORDER BY id")]
            return dict(revision=revision, sessions=sessions, windows=sum(s["windows"] for s in sessions),
                        bout_count=sum(s["bout_count"] for s in sessions))
    except ValueError:
        return None


def _profile_rows(db, sid, left, right, indexed):
    """Read whole five-minute cells once and count any cut edges exactly."""
    first = -(-left // PROFILE_NS)
    after = right // PROFILE_NS
    if indexed and first < after:
        yield from db.execute("""
            SELECT label, SUM(n), SUM(confidence_sum), SUM(matched), SUM(disagree)
            FROM calendar WHERE sid=? AND cell>=? AND cell<? GROUP BY label
        """, (sid, first, after))
        edges = ((left, first * PROFILE_NS), (after * PROFILE_NS, right))
    else:
        edges = ((left, right),)
    for a, b in edges:
        if a < b:
            yield from db.execute(f"""
                SELECT {_PROFILE_VALUES} FROM windows
                WHERE sid=? AND start_ns>=? AND start_ns<? GROUP BY label
            """, (sid, a, b))


def profile(job, session: int | None, start: int, stop: int, step: int):
    """Summarise [start, stop) in step-sized bins, all in logger epoch ms.

    Count each one-second prediction by its start. A bin contains its zero-based
    index, predicted seconds, most frequent displayed label (alphabetical tie
    break), that label's share, mean confidence, matched seconds, disagreements
    and seconds by displayed label. Omit empty bins so gaps stay distinguishable.
    Combining sessions sums their independent seconds even if clocks overlap.
    """
    if not -MAX_CLOCK_MS <= start < stop <= MAX_CLOCK_MS or step < 1000:
        raise ValueError("Choose a valid logger interval and bins of at least one second.")
    if stop - start > step * MAX_TRACKS:
        raise ValueError(f"Choose at most {MAX_TRACKS:,} time bins.")
    if session is not None and not 0 <= session < 2**63:
        raise ValueError("Unknown activity session.")
    left, right, width = start * MILLISECOND, stop * MILLISECOND, step * MILLISECOND
    bins, counts = {}, Counter()
    with reader(job) as db:
        revision = _revision(db)
        # Earlier jobs have a windows table but no calendar index. Their
        # exact predictions remain usable without migrating the recording.
        indexed = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='calendar'").fetchone()
        if session is None:
            sessions = db.execute("SELECT id,start_ns,end_ns FROM sessions WHERE start_ns<? AND end_ns>?",
                                  (right, left))
        else:
            row = db.execute("SELECT id,start_ns,end_ns FROM sessions WHERE id=?", (session,)).fetchone()
            if row is None:
                raise ValueError("Unknown activity session.")
            sessions = [row]
        for sid, origin, end in sessions:
            first = max(0, (origin - left) // width)
            last = (min(end, right) - 1 - left) // width
            for i in range(first, last + 1):
                a = left + i * width
                b = min(a + width, right)
                for label, n, score, matched, disagree in _profile_rows(db, sid, a, b, indexed):
                    if i not in bins:
                        bins[i] = [i, 0, None, None, 0., 0, 0, Counter()]
                    cell = bins[i]
                    cell[1] += n
                    cell[4] += score
                    cell[5] += matched
                    cell[6] += disagree
                    cell[7][label] += n
                    counts[label] += n
    ordered = [bins[i] for i in sorted(bins)]
    for cell in ordered:
        histogram = cell[7]
        top = min(histogram, key=lambda k: (-histogram[k], k))
        cell[2], cell[3] = top, histogram[top] / cell[1]
        cell[4] /= cell[1]
    return dict(session=session, start=start, stop=stop, step=step, revision=revision,
                bins=ordered, counts=counts, windows=sum(counts.values()),
                matched=sum(cell[5] for cell in ordered), disagree=sum(cell[6] for cell in ordered))


def bounds(db, session, start=0, stop=None):
    """Return the session and the half-open visible interval in nanoseconds."""
    if not 0 <= session <= 2**63-1:
        raise ValueError("Unknown activity session.")
    s = db.execute("SELECT * FROM sessions WHERE id=?", (session,)).fetchone()
    if s is None:
        raise ValueError("Unknown activity session.")
    duration = (s["end_ns"] - s["start_ns"]) / SECOND
    if stop is None:
        stop = duration
    if not math.isfinite(start) or not math.isfinite(stop) or not 0 <= start < min(stop, duration):
        raise ValueError("Choose a valid time interval within this recording.")
    left = s["start_ns"] + round(start * SECOND)
    right = s["start_ns"] + round(min(duration, stop) * SECOND)
    if left >= right:
        raise ValueError("Choose a longer time interval.")
    return s, left, right


def _time_extrema(samples, left, right):
    """Keep real per-channel minima and maxima within fixed display columns.

    The column boundaries depend only on the viewport. This lets successive
    blocks be reduced again without dropping earlier extrema or moving peaks.
    """
    if len(samples) <= SIGNAL_BINS * 8:
        return samples
    width = (right - left + SIGNAL_BINS - 1) // SIGNAL_BINS
    cells = (samples["ns"] - left) // width
    cuts = np.flatnonzero(np.diff(cells)) + 1
    indices = [0, len(samples)-1]
    start = 0
    for stop in np.append(cuts, len(samples)):
        values = samples["values"][start:stop]
        indices.extend(start + values.argmin(axis=0))
        indices.extend(start + values.argmax(axis=0))
        start = stop
    return samples[np.unique(indices)]


def _trace_samples(rows, left, right):
    blocks = []
    n = 0
    for row in rows:
        data = np.frombuffer(row[0], dtype=SAMPLE)
        data = data[data["ns"].searchsorted(left):data["ns"].searchsorted(right)]
        if not len(data):
            continue
        blocks.append(data)
        n += len(data)
        if n >= 65536:
            # The coarsest stored scale can still contain millions of points.
            blocks = [_time_extrema(np.concatenate(blocks), left, right)]
            n = len(blocks[0])
    if not blocks:
        return np.empty(0, dtype=SAMPLE)
    return _time_extrema(np.concatenate(blocks), left, right)


def _trace(db, session, left, right):
    origin = session["start_ns"]
    span = (right - left) / SECOND
    scale = 1 if span < 3000 else 64 if span < 180000 else 4096
    rows = db.execute("""
        SELECT samples FROM signal WHERE sid=:sid AND scale=:scale AND start_ns<:right AND end_ns>=:left
        AND start_ns>=COALESCE((SELECT MAX(start_ns) FROM signal
                                WHERE sid=:sid AND scale=:scale AND start_ns<=:left), :left)
        ORDER BY start_ns
    """, dict(sid=session["id"], scale=scale, left=left, right=right))
    samples = _trace_samples(rows, left, right)
    return dict(id=session["animal"], session=session["session"], start=_iso(origin),
                seconds=(session["end_ns"] - origin) / SECOND,
                offsets=((samples["ns"] - origin) / SECOND).tolist(),
                samples=samples["values"].astype(float).round(6).tolist())


def _tracks(db, session, left, right):
    """Show every visible window at high zoom, aggregate only at wider scales."""
    origin = session["start_ns"]
    resolution = math.ceil((right - left) / (MAX_TRACKS * SECOND))
    # A panned range can touch an additional partial bin on the right.
    step = resolution * SECOND
    if (right - 1 - origin) // step - (left - origin) // step >= MAX_TRACKS:
        resolution = math.ceil((right - left) / ((MAX_TRACKS - 1) * SECOND))
    params = dict(sid=session["id"], low=left-SECOND, high=right, origin=origin)
    if resolution == 1:
        rows = db.execute("""
            SELECT start_ns,end_ns,label,prediction,confidence,observed,observation_status,1
            FROM windows WHERE sid=:sid AND start_ns>:low AND start_ns<:high ORDER BY start_ns
        """, params)
    else:
        source = "SELECT *,1 AS n FROM windows WHERE sid=:sid AND start_ns>:low AND start_ns<:high"
        if resolution >= BLOCK:
            resolution = math.ceil(resolution / BLOCK) * BLOCK
            # Use the summary index for the interior only. Partial bins at both
            # edges should never reflect labels outside the viewport.
            lo = (left - origin + BLOCK*SECOND - 1) // (BLOCK*SECOND)
            hi = (right - origin) // (BLOCK*SECOND)
            params.update(lo=lo, hi=hi, first=origin + lo*BLOCK*SECOND, last=origin + hi*BLOCK*SECOND)
            source = """
                SELECT *, 1 AS n FROM windows WHERE sid=:sid AND start_ns>:low AND start_ns<:first
                UNION ALL
                SELECT sid,start_ns,end_ns,label,prediction,confidence,observed,observation_status,n
                FROM summaries WHERE sid=:sid AND bin>=:lo AND bin<:hi
                UNION ALL
                SELECT *, 1 AS n FROM windows WHERE sid=:sid AND start_ns>=:last AND start_ns<:high
            """
        params["step"] = resolution * SECOND
        rows = db.execute(f"""
            SELECT {_AGGREGATE} FROM ({source})
            GROUP BY (start_ns-:origin)/:step ORDER BY MIN(start_ns)
        """, params)
    tracks = []
    for a, b, label, prediction, confidence, observed, status, n in rows:
        if status == "partial":
            label = observed = prediction = ""
        tracks.append([(a-origin)/SECOND, (b-origin)/SECOND, label, confidence, observed, status, prediction])
    return tracks, resolution


def _bout_page(db, s, left, right, offset, limit, label):
    # Only one bout starting before the visible span can still overlap it.
    previous = db.execute("""SELECT start_ns,end_ns FROM bouts
                             WHERE sid=? AND start_ns<? ORDER BY start_ns DESC LIMIT 1""",
                          (s["id"], left)).fetchone()
    start = previous[0] if previous and previous[1] > left else left
    where = "WHERE sid=? AND start_ns>=? AND start_ns<?"
    args = [s["id"], start, right]
    if label:
        where += " AND label=?"
        args.append(label)
    if not label and left == s["start_ns"] and right == s["end_ns"]:
        total = s["bout_count"]
    else:
        total = db.execute("SELECT COUNT(*) FROM bouts " + where, args).fetchone()[0]
    rows = db.execute(f"SELECT * FROM bouts {where} ORDER BY start_ns LIMIT ? OFFSET ?", (*args, limit, offset))
    bouts = [dict(animal_id=s["animal"], session=s["session"], label=row["label"], confidence=row["confidence"],
                  start=_iso(row["start_ns"]), end=_iso(row["end_ns"]),
                  seconds=(row["end_ns"] - row["start_ns"]) // SECOND,
                  left=(row["start_ns"] - s["start_ns"]) / SECOND,
                  right=(row["end_ns"] - s["start_ns"]) / SECOND) for row in rows]
    return bouts, total


def detail(job, session, start=0, stop=None, offset=0, limit=300, label=""):
    """Page overlapping bouts without restricting either track to that page."""
    if not (1 <= limit <= MAX_BOUTS and 0 <= offset <= 2**63-1):
        raise ValueError(f"Choose a non-negative page offset and 1–{MAX_BOUTS} bouts per page.")
    with reader(job) as db:
        s, left, right = bounds(db, session, start, stop)
        counts = dict(db.execute("SELECT label,seconds FROM budgets WHERE sid=?", (session,)))
        bouts, total = _bout_page(db, s, left, right, offset, limit, label)
        tracks, resolution = _tracks(db, s, left, right)
        return dict(trace=_trace(db, s, left, right), counts=counts, windows=s["windows"],
                    bout_count=s["bout_count"], bouts=bouts, total=total, tracks=tracks,
                    revision=_revision(db), resolution=resolution)


def export_csv(job, session, start=0, stop=None):
    """Stream exact overlapping predictions in the region, including label gaps."""
    with reader(job) as db:
        s, left, right = bounds(db, session, start, stop)
        last = db.execute("SELECT MAX(start_ns) FROM windows WHERE sid=?", (session,)).fetchone()[0]
        right = min(right, last + SECOND)

    def chunks():
        # Release each read transaction before yielding to a slow client. These
        # rows are append-only, so fixing the end preserves the original range.
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["animal_id", "session", "start", "end", "observed", "observation_status",
                         "prediction", "confidence", "label"])
        cursor = left-SECOND
        while True:
            with reader(job) as db:
                rows = db.execute("""SELECT * FROM windows WHERE sid=? AND start_ns>? AND start_ns<?
                                     ORDER BY start_ns LIMIT 2048""", (session, cursor, right)).fetchall()
            for row in rows:
                writer.writerow([s["animal"], s["session"], _iso(row["start_ns"]), _iso(row["end_ns"]),
                                 row["observed"], row["observation_status"], row["prediction"],
                                 row["confidence"], row["label"]])
            if output.tell():
                yield output.getvalue().encode("utf-8")
            if len(rows) < 2048:
                break
            output.seek(0)
            output.truncate()
            cursor = rows[-1]["start_ns"]
    return chunks()
