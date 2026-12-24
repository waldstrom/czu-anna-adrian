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


def archive(root, target, prefix, extra):
    """Only add explicitly verified probability files to the committed tree."""
    subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", f"--prefix={prefix}/",
                    f"--output={target}", "HEAD"], cwd=root, check=True)
    with ZipFile(target, "a") as bundle:
        names = set(bundle.namelist())
        for path in extra:
            name = f"{prefix}/{path.relative_to(root).as_posix()}"
            if name not in names:
                bundle.write(path, name)
    # Reopen the finished ZIP so validation uses the stored directory and paths,
    # including the forward slashes written for files added on Windows.
    with ZipFile(target) as finished:
        if any(name.lower().endswith(".zip") for name in finished.namelist()):
            raise ValueError("Unexpected nested ZIP in the committed tree")
        bad_member = finished.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP integrity check failed for {bad_member}")


def build(root, allow_missing_oof=False):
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
    if not oof.exists() and not allow_missing_oof:
        raise ValueError("Missing models/oof. Import the Apollo outputs with scripts/roc_auc.py first.")
    for script in ("reproduction/verify.py", "scripts/verify_results.py"):
        subprocess.run([sys.executable, script], cwd=root, check=True)
    extra = []
    if oof.exists():
        subprocess.run([sys.executable, "scripts/roc_auc.py"], cwd=root, check=True)
        models = json.loads((root / "models/evaluation.json").read_bytes())["models"]
        extra = [oof / model["id"] / filename for model in models
                 for filename in ("predictions_oof.csv.gz", "probability_columns.json")]
    else:
        print("Preview only. This ZIP omits the full out-of-fold probabilities.")
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        archive(root, staged, prefix, extra)
        staged.rename(target)
    with target.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-missing-oof", action="store_true",
                        help="Build a preview before the original Apollo files have been imported")
    try:
        build(ROOT, parser.parse_args().allow_missing_oof)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
