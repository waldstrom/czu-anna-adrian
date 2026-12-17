"""Prepare large local uploads as bounded, disjoint source ranges.

Source indices are absolute, zero-based and half-open. A block can carry a
little extra original data for reconstructing whole-second timestamps. Only
its chosen rows are used to prepare sensor values, features and labels.
"""
from __future__ import annotations

from array import array
import math
from pathlib import Path
import shutil
import struct
import tempfile
import uuid

import numpy as np
import pandas as pd

from . import recordings as rec
from .runtime import digest, write_json

MAX_PARTS = 2048
# Bound a request by the capacity of the existing part format. The machine's
# free disk, actual row width and sampling rate usually bind well before this.
MAX_UPLOAD_BYTES = MAX_PARTS * rec.MAX_FILE_BYTES
MAX_PREPARED_ROWS = MAX_PARTS * rec.MAX_ROWS
DISK_RESERVE = 1024**3
CLOCK_ROWS = 1000
_INDEX_STEP = 1024


class InsufficientSpace(ValueError):
    """The private source copies and prepared data need more local storage."""


def _copy(stream, out, position, length):
    stream.seek(position)
    while length:
        data = stream.read(min(length, 1024**2))
        if not data:
            raise ValueError("Recording ended unexpectedly while preparing a block.")
        out.write(data)
        length -= len(data)


class _Text:
    """Sparse byte index. No list of individual rows or repeated full scans."""

    def __init__(self, path, start, stop, progress):
        self.path = path
        _, _, names, col = rec._text_layout(path)
        fields = rec._mapping(names)
        self.untimed = not set(fields).intersection({"date", "time", "timestamp"})
        self.length = path.stat().st_size
        with path.open("rb") as stream:
            self.header = b"" if col else stream.readline()
            # Only store offsets useful to the requested rows and the small
            # clock margins. Even a very late selection in a huge file needs
            # at most one 64-bit pointer per 1,024 selected source rows.
            self.base = max(0, start - CLOCK_ROWS) // _INDEX_STEP
            last = ((stop if stop is not None else start + MAX_PARTS * rec.MAX_ROWS)
                    + CLOCK_ROWS) // _INDEX_STEP
            self.positions = array("Q", [len(self.header)] if self.base == 0 else [])
            self.count = 0
            while block := stream.read(2**20):
                newline = np.flatnonzero(np.frombuffer(block, dtype="u1") == 10)
                first = _INDEX_STEP - 1 - self.count % _INDEX_STEP
                entry = self.count // _INDEX_STEP + 1
                keep = newline[first::_INDEX_STEP][max(0, self.base - entry):max(0, last - entry + 1)]
                self.positions.extend((keep.astype(np.int64) + stream.tell() - len(block) + 1).tolist())
                self.count += len(newline)
                if stream.tell() == self.length and block[-1] != 10:
                    self.count += 1
                if stop is None and self.count - start > MAX_PARTS * rec.MAX_ROWS:
                    raise ValueError(f"Over {MAX_PARTS:,} parts. Choose a shorter source interval.")
                if progress:
                    progress({"indexed_bytes": stream.tell(), "total_bytes": self.length})

    def _offset(self, stream, row):
        if row == self.count:
            return self.length
        index, extra = divmod(row, _INDEX_STEP)
        stream.seek(self.positions[index - self.base])
        for _ in range(extra):
            if len(stream.readline(65537)) > 65536:
                raise ValueError("Use one measurement per line, no longer than 64 KiB.")
        return stream.tell()

    def write(self, dest, start, stop):
        pad = 0 if self.untimed else CLOCK_ROWS
        with self.path.open("rb") as stream:
            while True:
                offset, end = max(0, start - pad), min(self.count, stop + pad)
                a, b = self._offset(stream, offset), self._offset(stream, end)
                if b - a + len(self.header) <= rec.MAX_FILE_BYTES:
                    break
                if not pad:
                    raise rec.PartLimitError("Block byte limit exceeded. Choose a smaller recording range.")
                pad //= 2
            with dest.open("xb") as out:
                out.write(self.header)
                _copy(stream, out, a, b - a)
        return offset


class _Binary:
    """Crop only complete input records or sectors and rewrite count headers."""

    def __init__(self, path, prefix):
        self.path = path
        self.length = path.stat().st_size
        self.untimed = False
        if prefix[1006:1009] == b"SPA" and self.length % 512 == 0:
            self.kind, self.count = "SPA", (self.length // 512 - 2) * 38
        elif prefix[:2] == b"RS" and self.length == 6 + 54 * int.from_bytes(prefix[2:6], "little"):
            self.kind, self.count = "RS", (self.length - 6) // 54
        elif (prefix[4:8] == b"\x0a\0\0\0" and self.length == 8 + 40 * int.from_bytes(prefix[:4], "little")
              and path.suffix.lower() == ".bin"):
            self.kind, self.count = "accel", (self.length - 8) // 40
            self.untimed = True
        else:
            raise ValueError(rec.BINARY_HELP)

    def write(self, dest, start, stop):
        offset, end = max(0, start - CLOCK_ROWS), min(self.count, stop + CLOCK_ROWS)
        with self.path.open("rb") as stream, dest.open("xb") as out:
            if self.kind == "SPA":
                first, last = offset // 38, (end + 37) // 38
                if 1024 + (last - first) * 512 > rec.MAX_FILE_BYTES:
                    first, last = start // 38, (stop + 37) // 38
                offset = first * 38
                _copy(stream, out, 0, 1024)
                _copy(stream, out, 1024 + first * 512, (last - first) * 512)
            elif self.kind == "RS":
                if 6 + (end - offset) * 54 > rec.MAX_FILE_BYTES:
                    offset, end = start, stop
                out.write(struct.pack("<2sI", b"RS", end - offset))
                position = 6
                for width in [4] * 10 + [1] * 6 + [4] * 2:
                    _copy(stream, out, position + width * offset, (end - offset) * width)
                    position += width * self.count
            else:
                offset = start
                out.write(struct.pack("<ii", stop - start, 10))
                _copy(stream, out, 8 + start * 40, (stop - start) * 40)
            if out.tell() > rec.MAX_FILE_BYTES:
                raise rec.PartLimitError("Block byte limit exceeded. Choose a smaller recording range.")
        return offset


def _ranges(first, last, limit, rate):
    """Keep both ends large enough to estimate cadence. Avoid tiny final tails."""
    size = last - first
    if limit < 2 or size < 2:
        raise ValueError("Insufficient measurements or memory. Select a continuous range with at least two rows.")
    count = math.ceil(size / limit)
    if count > MAX_PARTS:
        raise ValueError(f"Over {MAX_PARTS:,} parts. Choose a shorter source interval.")
    if size < 2 * count:
        raise ValueError("Insufficient rows to estimate the rate of each recording part.")
    # Align regular high-rate sources with the 100 ms target grid where
    # possible, including when a chosen source interval starts partway in.
    unit = int(rate) // math.gcd(int(rate), 10) if rate and rate > 11 and int(rate) == rate else 1
    left = first
    for i in range(1, count):
        right = first + i * size // count
        aligned = first + round((right - first) / unit) * unit
        remaining = count - i
        if 2 <= aligned - left <= limit and 2 * remaining <= last - aligned <= limit * remaining:
            right = aligned
        else:
            lower = max(left + 2, last - remaining * limit)
            upper = min(left + limit, last - 2 * remaining)
            right = min(max(right, lower), upper)
        yield left, right
        left = right
    yield left, last


def prepare_parts(path, name, sources, rate, paper, start, stop, thumb, prepare, *,
                  source_sha256=None, progress=None, target_rows=None):
    """Stage one upload. Publish its prepared directories only after all succeed."""
    path, sources = Path(path), Path(sources)
    size = path.stat().st_size
    if size < 1 or size > MAX_UPLOAD_BYTES:
        raise ValueError(f"Choose a nonempty recording up to {MAX_UPLOAD_BYTES // 1024**3} GiB.")
    if start < 0 or (stop is not None and stop <= start):
        raise ValueError("Select a valid source row interval.")
    if stop is not None and stop - start > MAX_PARTS * rec.MAX_ROWS:
        raise ValueError(f"Over {MAX_PARTS:,} parts. Choose a shorter source interval.")
    if rate is not None and not 1 <= rate <= 1000:
        raise ValueError("Enter 1–1000 Hz or leave the source rate blank.")
    suffix = path.suffix.lower()
    if suffix not in {".txt", ".csv", ".tsv", ".col", ".bin", ".raw"}:
        raise ValueError("Unsupported recording type.")
    sources.mkdir(parents=True, exist_ok=True)
    group_id = uuid.uuid4().hex
    uploaded_sha = source_sha256 or digest(path)
    infos, published = [], []
    prepared = source_rows = 0
    total_rows = stop - start if stop is not None else None
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=sources.parent) as temp:
        staging = Path(temp)

        def save(a, b, layout=None):
            nonlocal prepared, source_rows
            if len(infos) >= MAX_PARTS:
                raise ValueError(f"Over {MAX_PARTS:,} parts. Select a shorter source interval.")
            if shutil.disk_usage(staging).free < DISK_RESERVE + min(size, rec.MAX_FILE_BYTES):
                raise InsufficientSpace("Insufficient free disk space to prepare the next part. Free space and try again.")
            directory = staging / uuid.uuid4().hex
            directory.mkdir()
            raw = directory / ("upload" + suffix)
            try:
                if layout is None:
                    # Avoid indexing or reparsing small files. Keep a private
                    # copy so later partial selections can use original samples.
                    offset = 0
                    info = prepare(path, name, directory, rate, paper, a, b, thumb)
                    shutil.copyfile(path, raw)
                else:
                    offset = layout.write(raw, a, b)
                    info = prepare(raw, name, directory, rate, paper, a - offset,
                                   b - offset, thumb, source_offset=offset)
            except rec.PartLimitError:
                shutil.rmtree(directory)
                raise
            prepared += info["rows"]
            if prepared > MAX_PREPARED_ROWS:
                raise ValueError(f"Over {MAX_PREPARED_ROWS:,} prepared samples. Choose a shorter source interval.")
            if shutil.disk_usage(staging).free < DISK_RESERVE:
                raise InsufficientSpace("Too little free disk space after preparation. Free space and try again.")
            info.update(group_id=group_id, part_index=len(infos) + 1, raw_offset=offset,
                        local_start=a - offset, source_start=a, source_stop=b,
                        raw_sha256=info["sha256"], sha256=uploaded_sha, original_bytes=size)
            infos.append(info)
            source_rows += info["source_rows"]
            if progress:
                progress({"rows": source_rows, "total_rows": total_rows or source_rows, "parts": len(infos)})

        limit = rec.MAX_ROWS
        if target_rows is None and size <= rec.MAX_FILE_BYTES and (stop is None or stop - start <= limit):
            try:
                save(start, stop)
            except rec.PartLimitError as exc:
                limit = min(limit, exc.max_rows if exc.max_rows is not None else limit // 2)
        if not infos:
            with path.open("rb") as stream:
                prefix = stream.read(1024)
            binary = suffix in {".bin", ".raw"} or b"\0" in prefix or prefix[1006:1009] == b"SPA"
            layout = _Binary(path, prefix) if binary else _Text(path, start, stop, progress)
            if layout.untimed and not rate:
                raise ValueError("No timestamps. Enter the source sampling rate in Hz or export date and time.")
            last = layout.count if stop is None else stop
            if start >= last or last > layout.count:
                raise ValueError(f"Choose a range within the {layout.count:,} source measurements.")
            total_rows = last - start
            if progress:
                progress({"rows": 0, "total_rows": total_rows, "parts": 0})
            if target_rows is not None and not binary:
                # Bound the first sensor preparation before live scores. Grow
                # parts for very long recordings to preserve the full capacity.
                if rate and rate < 9:
                    target_rows = int(target_rows * rate / 10)
                limit = min(limit, max(target_rows, math.ceil(total_rows / MAX_PARTS)))
            if rate is not None and rate < 9:
                limit = min(limit, int(rec.MAX_ROWS * rate / 10))
            target = rate if rate and 9 <= rate <= 11 else 10
            if layout.untimed and rate and (last - start - 1) * target / rate >= MAX_PREPARED_ROWS:
                raise ValueError(f"Over {MAX_PREPARED_ROWS:,} prepared samples. Choose a shorter source interval.")
            # Estimate from average row size, then subdivide unusually long
            # parts and slow/irregular clocks using actual preparation limits.
            limit = min(limit, int(layout.count * .95 * rec.MAX_FILE_BYTES / size))
            pending = list(_ranges(start, last, limit, rate))[::-1]
            while pending:
                a, b = pending.pop()
                try:
                    save(a, b, layout)
                except rec.PartLimitError as exc:
                    if b - a < 4:
                        raise
                    smaller = min((b - a) // 2, exc.max_rows if exc.max_rows is not None else b - a)
                    pending.extend(reversed(list(_ranges(a, b, smaller, rate))))
            if len(infos) == 1:
                infos[0]["source_stop"] = stop

        for item in infos:
            if item.get("file_slice"):
                origin = item["file_slice"]["offset"]
                item["raw_offset"] += origin
                item["source_start"] += origin
                item["source_stop"] = item["source_start"] + item["source_rows"]
                item["original_bytes"] = item["file_slice"]["original_bytes"]
            item["part_count"] = len(infos)
            write_json(staging / item["id"] / "source.json", item)
        try:
            for item in infos:
                dest = sources / item["id"]
                (staging / item["id"]).rename(dest)
                published.append(dest)
        except Exception:
            for dest in published:
                shutil.rmtree(dest, ignore_errors=True)
            raise
    return infos


def bridge_samples(left_df, right_df, left_info, right_info):
    """Fill a split low-rate interval for a verified continuous assignment.

    Callers first check animal, original recording, adjacent parts, and whether
    both ranges were selected in full. Never fill a genuine missing interval.
    """
    left, right = left_df.iloc[-1], right_df.iloc[0]
    empty = left_df.iloc[:0]
    rate = min(left_info["rate_hz"], right_info["rate_hz"])
    if not 0.99 <= rate < 9 or left.animal_id != right.animal_id:
        return empty
    last = pd.Timestamp(left_info.get("raw_end", left.timestamp))
    first = pd.Timestamp(right_info.get("raw_start", right.timestamp))
    delta = (first - last).total_seconds()
    if delta <= 0 or delta > 1.5 / rate:
        return empty
    elapsed = (right.timestamp - left.timestamp).value
    if elapsed <= 150_000_000 or elapsed > 2_000_000_000:
        return empty
    steps = np.arange(rec.TARGET_NS, elapsed - rec.TARGET_NS // 2, rec.TARGET_NS)
    result = left_df.iloc[np.full(len(steps), len(left_df) - 1)].reset_index(drop=True)
    result["timestamp"] = left.timestamp + pd.to_timedelta(steps, unit="ns")
    weight = steps / elapsed
    for key in rec.ACC + rec.MAG + ["vedba", "vedba_ddmt"]:
        if key in left and key in right:
            result[key] = left[key] + weight * (right[key] - left[key])
    # The row copies above retain the left-hand annotation (or gap) until
    # the next sample. Never borrow a future label across a part boundary.
    return result
