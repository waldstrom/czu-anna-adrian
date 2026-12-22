"""Check the archived search against the recorded FULL study, without fitting models."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"
DATA = ROOT / "example_data/revision-dataset"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_file(path, expected):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    require(actual == expected, f"SHA-256 mismatch for {path}")


def check_archive(provenance, study):
    identity = provenance["scientific_identity"]
    sources = {**identity["source"], **identity["apollo"]}
    for name, checksum in sources.items():
        check_file(HERE / "validation_studio" / name, checksum)
    for name in ("apollo.py", "apollo_scheduler.py", "apollo_benchmark.py", "runtime.py", "revision_lab.py"):
        require((HERE / "validation_studio" / name).is_file(), f"Missing scheduler module {name}")
    for name in ("apollo.sh", "scripts/apollo_setup.sh"):
        require((HERE / name).is_file(), f"Missing {name}")
    pins = (HERE / "requirements-apollo.txt").read_text(encoding="utf-8").splitlines()
    for name, version in identity["packages"].items():
        if version is not None:
            require(f"{name}=={version}" in pins, f"Expected {name}=={version} in requirements-apollo.txt")
    print(f"Verified {len(sources)} recorded source hashes and the study package pins.")

    # The scheduler uses every TXT in this directory and the nearest workbook.
    expected = {item["name"]: item["sha256"] for item in provenance["source_hashes"]}
    workbook = DATA.parent / "explanation_revision_data.xlsx"
    paths = [*DATA.glob("*.txt"), workbook]
    require({p.name for p in paths} == expected.keys(), "Missing or unexpected recording in revision-dataset")
    for alternate in (DATA / workbook.name, DATA / "input.csv", DATA / "example_data/revision-dataset"):
        require(not alternate.exists(), f"An extra file or folder would override the study inputs: {alternate}")
    for path in paths:
        check_file(path, expected[path.name])
    packages = [model["id"] for model in study["models"] if model["packaged"]]
    require(len(set(packages)) == len(packages) == 4, "Expected four model packages")
    for key in packages:
        metadata = read(MODELS / key / "model.json")
        require(metadata["id"] == key and metadata["input_sha256"] == study["input_sha256"],
                f"Inconsistent model metadata for {key}")
        check_file(MODELS / key / "model.ubj", metadata["sha256"])
    print(f"Verified {len(paths) - 1} recordings, the event workbook and {len(packages)} fitted models.")


def check_plan(provenance, study):
    # Exercise the same importer and planner as 'start' without launching any workers.
    from validation_studio.apollo_tasks import prepare_plan

    with TemporaryDirectory(prefix="deer-plan-") as temp:
        run = Path(temp) / "run"
        prepare_plan(run, DATA, "full", threads=8, preparation_threads=2,
                     trials=12, inner_splits=3, xgboost_device="cuda")
        plan = read(run / "plan.json")

    require(plan["source_hashes"] == provenance["source_hashes"]
            and plan["source"]["sha256"] == study["input_sha256"], "The assembled FULL input differs")
    identity = plan["scientific_identity"]
    for key in ("source", "apollo", "packages", "protocol"):
        require(identity[key] == provenance["scientific_identity"][key], f"Study identity differs for {key}")
    print(f"Python {identity['python']} (original {provenance['scientific_identity']['python']}).")
    models = {model["id"]: model for model in study["models"]}
    require(Counter(arm["id"] for arm in plan["arms"]) == Counter(models.keys()), "Candidate IDs differ")
    require(set(plan["animal_ids"]) == {f"DT{i+1}" for i in range(study["animals"])}, "Animal IDs differ")
    folds = Counter((job["arm"], job["fold"]) for job in plan["jobs"] if job["kind"] == "fold")
    require(folds == Counter((key, i + 1) for key in models for i in range(study["animals"]))
            and len(folds) == study["folds"], "Outer folds differ")
    for arm in plan["arms"]:
        key, config = arm["id"], arm["config"]
        model = models[key]
        require(arm["model"] == model["algorithm"] and arm["classes"] == len(model["classes"])
                and config["features"]["include_magnetometer"] == model["mag"]
                and config["validation"]["strategy"] == "leave_one_animal_out"
                and config["validation"]["inner_splits"] == study["inner_splits"]
                and config["tuning"]["trials"] == study["trials"]
                and config["deployment"]["fit_final"], f"Search design differs for {key}")
        if model["packaged"]:
            require(config == read(MODELS / key / "model.json")["config"], f"Fit settings differ for {key}")
    print(f"Verified the assembled input, {len(models)} candidates and {len(folds)} outer folds. No fits started.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Also assemble the inputs and build the FULL plan in temporary storage")
    args = parser.parse_args()
    try:
        provenance = read(MODELS / "provenance.json")
        study = read(MODELS / "evaluation.json")
        check_archive(provenance, study)
        if args.plan:
            check_plan(provenance, study)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
