"""Check the original inputs and recording index. Only --assemble needs Studio."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("example_data/revision-dataset")
INVENTORY = DATA.parent / "recordings.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_recording(path, expected_hash, session):
    """Count source samples and hash the unmodified bytes in a single pass."""
    logger, animal, *_ = path.stem.split("_")
    prefix = f"{logger}_{animal}\t".encode("ascii")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header = stream.readline()
        digest.update(header)
        columns = header.rstrip().split(b"\t")
        if columns[:1] != [b"Filename"] or columns[7:9] != [b"Date", b"Time hh:mm:ss.ddd"]:
            raise ValueError(f"{path.name} has an unexpected header")
        rows = 0
        for rows, line in enumerate(stream, 1):
            if rows == 1:
                first = line
            if not line.startswith(prefix):
                raise ValueError(f"{path.name} has a different logger or animal at line {rows + 1}")
            digest.update(line)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"{path.name} SHA-256 differs from the original FULL input")

    def timestamp(row):
        stamp = b" ".join(row.split(b"\t")[7:9]).decode("ascii")
        return datetime.strptime(stamp, "%d/%m/%Y %H:%M:%S.%f")

    if rows < 2:
        raise ValueError(f"{path.name} has fewer than two samples")
    start, end = timestamp(first), timestamp(line)
    seconds = (end - start).total_seconds()
    if seconds <= 0:
        raise ValueError(f"{path.name} has no measurable recording span")
    fields = dict(id=path.stem, logger=logger, animal=animal,
                  start=start.isoformat(timespec="milliseconds"), end=end.isoformat(timespec="milliseconds"),
                  rows=rows, seconds=seconds, rate_hz=round((rows - 1) / seconds, 6))
    for key, value in fields.items():
        if session[key] != value:
            raise ValueError(f"{path.name} {key} differs from paper_series.json")
    if animal != f"DT{session['fold']}":
        raise ValueError(f"{path.name} held-out fold does not match the study animal")
    for model, scores in session["models"].items():
        if sum(segment[1] for segment in scores["timeline"]) != session["windows"]:
            raise ValueError(f"{path.name} held-out seconds differ for {model}")
    return {**fields, "fold": session["fold"], "held_out_seconds": session["windows"],
            "path": (DATA / path.name).as_posix(), "bytes": path.stat().st_size, "sha256": expected_hash}


def verify_manifest(root, originals):
    """The two early ZIPs and CSV are preserved separately from the FULL inputs."""
    base = root / DATA.parent
    archive = read(base / "archive.json")
    full = {("revision-dataset/" if v["name"].endswith(".txt") else "") + v["name"]: v["sha256"]
            for v in originals}
    legacy = {"red_deer_examples.zip", "merge_train_data_ID.zip", "animal_recording_metadata.csv"}
    if set(archive) != set(full) | legacy or any(archive.get(k) != value for k, value in full.items()):
        raise ValueError("archive.json disagrees with the study sources or legacy file inventory")
    for name, expected in archive.items():
        if name.endswith(".txt"):
            continue  # Checked while counting the original samples.
        digest = hashlib.sha256()
        with (base / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name} SHA-256 mismatch")


def verify_preparation(root=ROOT):
    """Use the same importer as Validation Studio and compare with the CV input."""
    from validation_studio.revision_data import import_revision_dataset

    study = read(root / "models/evaluation.json")
    with tempfile.TemporaryDirectory(prefix="deer-review-") as temp:
        result = import_revision_dataset(root / DATA, Path(temp) / "review.csv",
                                         root / DATA.parent / "explanation_revision_data.xlsx")
        actual = result["audit"]["source"]["sha256"]
        if actual != study["input_sha256"]:
            raise ValueError(f"Prepared CSV SHA-256 {actual} differs from the FULL run")
        print(f"Verified the assembled input CSV against the FULL run. SHA-256 {actual}")


def build(root=ROOT):
    study = read(root / "models/evaluation.json")
    series = read(root / "models/paper_series.json")
    originals = read(root / "models/provenance.json")["source_hashes"]
    verify_manifest(root, originals)
    hashes = {item["name"]: item["sha256"] for item in originals if item["name"].endswith(".txt")}
    sessions = {s["id"] + ".txt": s for s in series["sessions"]}
    if (series["run_id"] != study["run_id"] or len(sessions) != len(series["sessions"])
            or len(sessions) != study["sessions"] or sessions.keys() != hashes.keys()):
        raise ValueError("The published study and recordings disagree")
    files = {p.name: p for p in (root / DATA).glob("*.txt")}
    if files.keys() != hashes.keys():
        raise ValueError(f"Missing or unexpected TXT files in {DATA}: {sorted(files.keys() ^ hashes.keys())}")
    animals = {}
    model_ids = {model["id"] for model in study["models"]}
    for name, session in sorted(sessions.items(), key=lambda pair: (pair[1]["animal"], pair[1]["start"])):
        if session["models"].keys() != model_ids:
            raise ValueError(f"{name} has a different set of models in paper_series.json")
        record = inspect_recording(files[name], hashes[name], session)
        group = animals.setdefault(record["animal"], {"fold": record["fold"], "rows": 0,
                                                      "held_out_seconds": 0, "recordings": []})
        group["recordings"].append(record)
        for key in ("rows", "held_out_seconds"):
            group[key] += record[key]
    held_out = {animal: group["held_out_seconds"] for animal, group in animals.items()}
    rows = sum(group["rows"] for group in animals.values())
    if len(animals) != study["animals"] or rows != study["rows"] or sum(held_out.values()) != study["windows"]:
        raise ValueError("Recording totals differ from evaluation.json")
    for model in study["models"]:
        if held_out != {item["id"]: item["windows"] for item in model["animals"]}:
            raise ValueError(f"Held-out seconds per animal differ for {model['id']}")
    return {"run_id": study["run_id"], "sessions": len(sessions), "rows": rows,
            "held_out_seconds": sum(held_out.values()),
            "definitions": {
                "path": "Relative to the repository root.",
                "start_end": "First and last sample on the recorded clock. Time zone unspecified.",
                "rate_hz": "(rows - 1) / seconds, where seconds is the elapsed time from start to end.",
                "held_out_seconds": "Scored one-second windows, counted once across all models.",
                "fold": "Outer validation fold that excluded this animal from training."
            }, "animals": animals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against the published JSON without writing")
    parser.add_argument("--assemble", action="store_true", help="Also check the prepared CSV using Studio dependencies")
    args = parser.parse_args()
    if args.assemble and not args.check:
        parser.error("Use --check with --assemble to verify without replacing the recording index.")
    try:
        data = build()
        if args.check:
            if data != read(ROOT / INVENTORY):
                raise ValueError(f"{INVENTORY} differs from the verified study data")
        else:
            (ROOT / INVENTORY).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
        if args.assemble:
            verify_preparation()
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(f"Verified {data['sessions']} recordings, {data['rows']} samples and "
          f"{data['held_out_seconds']} held-out seconds for {len(data['animals'])} animals.")


if __name__ == "__main__":
    main()
