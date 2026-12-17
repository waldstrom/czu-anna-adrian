"""DDMT bookmark imports from complete, saved inference bouts (manual, chapter 6)."""
from __future__ import annotations

from contextlib import nullcontext
import csv
from io import StringIO
from itertools import groupby
from operator import itemgetter
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .revision_data import BEHAVIORS

# Preserve the study's eight codes. A pooled prediction does not identify a gait.
STANDARD = (*BEHAVIORS, "Fast locomotion", "Uncertain")
COLOURS = (
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255),
    (128, 0, 255), (0, 128, 255), (255, 0, 128), (128, 128, 128), (128, 80, 128),
    (128, 50, 80), (110, 70, 20), (255, 64, 64),
)
NOTICE = ("DO NOT MOVE THIS LINE OR DELETE ANY OF THE LINES ABOVE IT. "
          "Note that if a value in the events column below > 0 then duration (seconds) "
          "is ignored and the width is calculated from the events value")


def codebook(result):
    """Use one mapping across recordings, including any Uncertain bouts."""
    counts = result.get("counts")
    if not isinstance(counts, dict) or not counts:
        raise ValueError("Missing behaviour counts. Use the saved bouts CSV for this run.")
    emitted = set(counts)
    labels = emitted.union(result.get("classes") or [])
    if len(labels) > len(COLOURS):
        labels = emitted
    if len(labels) > len(COLOURS):
        raise ValueError("DDMT supports 14 behaviours. Use the bouts CSV for all labels in this run.")
    if any(not isinstance(name, str) or not name.isprintable() or not name.strip() for name in labels):
        raise ValueError("DDMT needs single-line behaviour names. Use the bouts CSV for this run.")
    codes = {name: i for i, name in enumerate(STANDARD, 1) if name in labels}
    # Without study mapping Studio can train directly on numeric Marked event IDs.
    for i in range(1, len(COLOURS) + 1):
        if str(i) in labels and i not in codes.values():
            codes[str(i)] = i
    free = (i for i in range(1, len(COLOURS) + 1) if i not in codes.values())
    for name in sorted(labels - codes.keys()):
        codes[name] = next(free)
    return codes


def _header(codes):
    # DDMT reads the column names on line 17, even with fewer than 14 behaviours.
    text = StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(["type", "code", "Red (0-255)", "Green (0-255)", "Blue (0-255)", ""])
    names = {value: key for key, value in codes.items()}
    for i, rgb in enumerate(COLOURS, 1):
        writer.writerow([names.get(i, f"Unused {i}"), i, *rgb, ""])
    writer.writerow([NOTICE, "", "", "", "", ""])
    writer.writerow(["date", "start", "duration", "behavior", "decimal", "events width"])
    return text.getvalue().encode("utf-8")


def _write_session(output, rows, codes):
    output.write(_header(codes))
    previous_end = None
    windows = count = 0
    for row in rows:
        start = pd.Timestamp(row["start"])
        end = pd.Timestamp(row["end"])
        seconds = int(row["seconds"])
        if (seconds <= 0 or end.value - start.value != seconds * 1_000_000_000
                or (previous_end is not None and start < previous_end)):
            raise ValueError("Check the order and duration of the saved bouts.")
        previous_end = end
        # The decimal column is the fraction of the start second, not milliseconds.
        decimal = f"0.{start.value % 1_000_000_000:09d}".rstrip("0").rstrip(".")
        code = codes[row["label"]]
        output.write(f"{start:%d/%m/%Y,%H:%M:%S},{seconds},{code},{decimal},0\r\n".encode("ascii"))
        windows += seconds
        count += 1
    return windows, count


def write_ethograms(output, path, result, key, session=None, *, folder=""):
    """Read the full table once, keeping animals and discontinuous sessions in separate files."""
    codes = codebook(result)
    sessions = result.get("sessions") or []
    # A batch provides its open ZIP and a per-recording folder. Avoid
    # temporary per-session files and nested archives.
    bundle = not folder and len(sessions) > 1 and session is None
    base = f"ddmt-{key[:8]}"
    name = base + ".csv"
    total = count = 0
    groups = 0
    with path.open(encoding="utf-8", newline="") as source, (
        ZipFile(output, "w", ZIP_DEFLATED, compresslevel=1) if bundle else nullcontext(output if folder else None)
    ) as archive:
        for index, ((animal, recording), rows) in enumerate(
                groupby(csv.DictReader(source), itemgetter("animal_id", "session"))):
            groups += 1
            if sessions:
                if index >= len(sessions) or (animal, recording) != (
                        sessions[index]["animal"], sessions[index]["session"]):
                    raise ValueError("The saved recording list and bout table disagree.")
            elif index:
                raise ValueError("Missing session metadata for this multi-recording run.")
            if session is not None and index != session:
                continue
            if sessions:
                slug = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{animal}-{recording}").strip("-")[:90]
                name = f"{base}-{index + 1:03d}-{slug}.csv"
            with archive.open(folder + name, "w", force_zip64=True) if archive else nullcontext(output) as target:
                seconds, bouts = _write_session(target, rows, codes)
            if sessions and seconds != sessions[index]["windows"]:
                raise ValueError("Incomplete bout table for this recording.")
            total += seconds
            count += bouts
            if session is not None and sessions:
                return name
    if (not total or groups != (len(sessions) or 1)
            or total != result["windows"] or count != result["bout_count"]):
        raise ValueError("Incomplete saved bout table. Check the run exports.")
    return base + ".zip" if bundle else name
