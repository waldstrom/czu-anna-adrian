"""Restore original study sources from an existing Git clone without changing branches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "d8fb5a154e99b8c4d0dd286dca266c811913f02c"


def restore(name: str, checksum: str):
    target = ROOT / "example_data" / name
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
            raise SystemExit(f"Existing file differs. Move it aside first: {target}")
        return
    with NamedTemporaryFile(delete=False, dir=target.parent) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:
            subprocess.run(["git", "cat-file", "blob", f"{SOURCE}:example_data/{name}"],
                           check=True, stdout=stream, cwd=ROOT)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != checksum:
            raise SystemExit(f"Checksum mismatch: {name}")
        os.link(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true", help="Also check or recover both historical ZIP files")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "example_data/archive.json").read_text())
    try:
        for file, expected in manifest.items():
            if not file.endswith(".zip") or args.legacy:
                restore(file, expected)
                print("Verified", file)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"{exc}\nUse a full Git clone including commit {SOURCE} and check free disk space.")
