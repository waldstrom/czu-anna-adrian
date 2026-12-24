"""Create a versioned Zenodo ZIP from a clean Git checkout and verified study files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def archive(root, target, prefix, required):
    """Archive the committed tree and check its coverage before handing it over."""
    subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", f"--prefix={prefix}/",
                    f"--output={target}", "HEAD"], cwd=root, check=True)
    with ZipFile(target) as finished:
        names = set(finished.namelist())
        missing = {f"{prefix}/{path.relative_to(root).as_posix()}" for path in required} - names
        if missing:
            raise ValueError(f"Missing committed release file: {min(missing)}")
        if any(name.lower().endswith(".zip") for name in finished.namelist()):
            raise ValueError("Unexpected nested ZIP in the committed tree")
        bad_member = finished.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP integrity check failed for {bad_member}")


def build(root):
    if not (root / ".git").exists():
        raise ValueError("Build the release from a Git checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)
    version = json.loads((root / ".zenodo.json").read_bytes())["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Expected a numeric release version in .zenodo.json")
    prefix = f"Deer-Studio-{version}"
    target = root / "dist" / (prefix + ".zip")
    if target.exists():
        raise ValueError(f"Move the previous archive first: {target}")
    oof = root / "models/oof"
    if not oof.is_dir():
        raise ValueError("Missing models/oof. Restore the full study checkout.")
    for script in ("reproduction/verify.py", "scripts/verify_results.py", "scripts/roc_auc.py"):
        subprocess.run([sys.executable, script], cwd=root, check=True)
    models = json.loads((root / "models/evaluation.json").read_bytes())["models"]
    required = [oof / model["id"] / filename for model in models
                for filename in ("predictions_oof.parquet", "probability_columns.json")]
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        archive(root, staged, prefix, required)
        staged.rename(target)
    with target.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        build(ROOT)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
