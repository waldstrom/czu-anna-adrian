"""Frozen scientific plans and independent model/fold tasks for the SSH runner."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import csv
import os
from pathlib import Path
import shutil
import tempfile

from . import paper_plan, revision_data, workbench
from .overnight import fingerprint
from .runtime import digest, read_json, write_json
from .source_identity import verified_digest


@contextmanager
def _cache_lock(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _dataset(source, cache, threads, progress):
    """Make an immutable local copy. Multiple preparations publish a given source once."""
    source = Path(source).expanduser().resolve(strict=True)
    companion = None
    sidecars = []
    if source.is_dir() and (source / "input.csv").is_file():
        source = source / "input.csv"
    is_csv = source.is_file() and source.suffix.lower() == ".csv"
    workbook = None
    if source.is_dir():
        if (source / "example_data/revision-dataset").is_dir():
            source = source / "example_data/revision-dataset"
        files = sorted(source.glob("*.txt"))
        for candidate in (source / "explanation_revision_data.xlsx", source.parent / "explanation_revision_data.xlsx"):
            if candidate.is_file():
                workbook = candidate
                break
        if not files or workbook is None:
            raise ValueError("Provide a revised CSV, a revision ZIP, or TXT files with explanation_revision_data.xlsx.")
        sources = [*files, workbook]
    elif is_csv or source.suffix.lower() == ".zip":
        files = sources = [source]
    else:
        raise ValueError("The Apollo source must be an importer-produced CSV, a revision ZIP or a revision TXT directory.")

    if is_csv:
        for parent in (source.parent, source.parent / "source_audit"):
            audit_file = parent / (source.stem + ".revision-import.json")
            if audit_file.is_file():
                companion = read_json(audit_file)
                sidecars = [p for suffix in (".revision-import.json", ".overlap-rows.csv", ".recording-boundaries.csv")
                            if (p := parent / (source.stem + suffix)).is_file()]
                sources = [source, *sidecars]
                break
    signatures = [(p.name, verified_digest(p)) for p in sources]
    importer = digest(Path(revision_data.__file__))
    expected_sha = signatures[0][1]
    if companion is not None and companion.get("source", {}).get("sha256") != expected_sha:
        raise ValueError("The accompanying import audit belongs to different CSV bytes.")
    key = fingerprint({"sources": signatures, "importer": importer})
    dataset_dir = cache / "datasets" / key[:32]
    csv_path = dataset_dir / "input.csv"
    with _cache_lock(cache / "locks" / (key[:32] + ".lock")):
        if dataset_dir.exists():
            record = read_json(dataset_dir / "dataset.json", {})
            if record.get("source_key") != key or verified_digest(csv_path) != record.get("sha256"):
                raise ValueError(f"Dataset integrity check failed in {dataset_dir}. Restore the cache before resuming.")
            return csv_path, record
        dataset_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dataset_dir.parent, prefix=".apollo-import-") as temp:
            staging = Path(temp) / "dataset"
            staging.mkdir()
            destination = staging / "input.csv"
            if is_csv:
                with source.open(encoding="utf-8-sig", newline="") as handle:
                    columns = set(next(csv.reader(handle), []))
                if not set(revision_data.OUTPUT_COLUMNS) <= columns:
                    raise ValueError("Expected the revised Studio importer CSV with recording, event, sensor and source-line columns.")
                shutil.copyfile(source, destination)
                sha = digest(destination)
                if sha != expected_sha:
                    raise ValueError("The CSV changed while it was copied. Retry with a stable source.")
                for sidecar, (_, checksum) in zip(sidecars, signatures[1:]):
                    copy = staging / ("input" + sidecar.name[len(source.stem):])
                    shutil.copyfile(sidecar, copy)
                    if digest(copy) != checksum:
                        raise ValueError(f"Import provenance changed while copying {sidecar.name}.")
                profile = {"recognized": True, "profile_id": revision_data.PROFILE_ID,
                           "config": revision_data.revision_csv_config()}
            else:
                imported = revision_data.import_revision_dataset(files, destination, workbook,
                                                                 max_workers=threads, progress=progress)
                if signatures != [(p.name, verified_digest(p)) for p in sources]:
                    raise ValueError("Revision source files changed during import. No dataset was registered.")
                sha, profile = imported["audit"]["source"]["sha256"], imported["profile"]
            record = {"id": dataset_dir.name, "source_key": key, "filename": source.name if is_csv else "Revised_continuous_logger_data.csv",
                      "sha256": sha, "profile": profile, "originals": [{"name": name, "sha256": sha256} for name, sha256 in signatures]}
            write_json(staging / "dataset.json", record)
            os.rename(staging, dataset_dir)
        return csv_path, record


def _arm_id(stage, model):
    return stage if model == "xgboost" else stage + "-" + model


def _science_identity():
    folder = Path(__file__).parent
    identity = workbench.analysis_identity()
    files = ("apollo_tasks.py", "apollo_cache.py", "apollo_hardware.py", "paper_results.py", "workbench_reports.py")
    identity["apollo"] = {name: digest(folder / name) for name in files}
    return identity


def prepare_plan(run_dir, source, preset, *, experiment_ids=None, threads=1, trials=12,
                 inner_splits=3, xgboost_device="cuda", cache_dir=None, progress=None, preparation_threads=None):
    """Audit the selected source and save exact Workbench hypotheses and the dependency graph."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "plan.json"
    if path.exists():
        raise FileExistsError("The run already has a frozen plan. Choose resume or create a new run.")
    if preset not in {"quick", "loao", "full"} or xgboost_device not in {"cuda", "cpu"}:
        raise ValueError("Choose quick, loao or full and explicit cuda or cpu XGBoost execution.")
    ids = list(paper_plan.PAPER_IDS if experiment_ids is None else experiment_ids)
    if not ids or not set(ids) <= set(paper_plan.PAPER_IDS):
        raise ValueError("Apollo supports the paper experiments with one-second targets and whole-animal folds.")
    options = workbench.checked_options({"experiment_ids": ids, "threads": threads, "trials": trials,
                                         "inner_splits": inner_splits, "smart_cv": False, "auto_cv": False})
    cache = Path(cache_dir).expanduser().resolve() if cache_dir else run_dir.parent / "cache"
    if preparation_threads is not None and (type(preparation_threads) is not int or preparation_threads < 1):
        raise ValueError("preparation_threads must be a positive CPU allocation.")
    csv_path, dataset = _dataset(source, cache, preparation_threads or threads, progress)
    original = workbench.build_plan(csv_path, dataset, options=options, progress=progress)
    if set(original["animals"]) != set(revision_data.ANIMALS):
        raise ValueError("The revised Apollo study requires all seven biological animals DT1 through DT7.")
    if set(original["audit_summary"]["modelled_classes"]) != set(revision_data.BEHAVIORS) - {"Other"}:
        raise ValueError("The revised Apollo study requires the original seven behavior classes.")

    arms, jobs, terminals = [], [], []
    for stage in original["stages"]:
        for index, model in enumerate(stage["config"]["models"]):
            arm = deepcopy(stage)
            identifier = _arm_id(stage["id"], model)
            arm.update(id=identifier, origin_id=stage["id"], model=model, model_index=index,
                       label=f"{stage['label']} ({model})",
                       expected_evaluation="fixed_loao" if preset == "loao" else "nested_cv")
            arm["config"]["models"] = [model]
            arm["config"]["deployment"]["fit_final"] = preset == "full"
            for phase in ("screening", "cv"):
                arm[phase] = {"status": "not_requested", "artifacts_path": phase + "/" + identifier}
            arms.append(arm)
            resource = "gpu" if model == "xgboost" and xgboost_device == "cuda" else "cpu"
            if preset == "quick":
                terminal = "screen-" + identifier
                jobs.append({"id": terminal, "kind": "screen", "resource": resource, "arm": identifier, "depends_on": []})
            else:
                parents = []
                for fold in range(1, stage["expected_outer_folds"] + 1):
                    name = f"fold-{identifier}-{fold:02d}"
                    parents.append(name)
                    jobs.append({"id": name, "kind": "fold", "fold": fold, "resource": resource,
                                 "arm": identifier, "depends_on": []})
                terminal = "assemble-" + identifier
                # FULL performs a separate all-animal fit here, on the same backend.
                jobs.append({"id": terminal, "kind": "assemble", "resource": resource if preset == "full" else "cpu",
                             "arm": identifier, "depends_on": parents})
            terminals.append(terminal)
    jobs.append({"id": "report", "kind": "report", "resource": "cpu", "depends_on": terminals})
    specs = deepcopy(original["paper_specs"])
    paired = list(original["comparisons"])
    for spec in specs:
        if spec["stage_id"] == "motion-6" and "motion" in ids:
            spec["pooling_source_stage"] = _arm_id("motion", spec["model"])
        spec["stage_id"] = _arm_id(spec["stage_id"], spec["model"])
        if spec.get("baseline_id"):
            spec["baseline_id"] = _arm_id(spec["baseline_id"], spec["baseline_model"])
            match = {"stage_id": spec["stage_id"], "baseline_id": spec["baseline_id"]}
            if match not in paired:
                paired.append(match)
    if "motion" in ids and "motion-6" in ids:
        paired.append({"stage_id": _arm_id("motion-6", "random_forest"), "baseline_id": _arm_id("motion", "random_forest")})
    plan = {"schema": 1, "preset": preset, "dataset_path": str(csv_path), "source": original["source"],
            "animal_ids": original["animals"], "screening": original["screening"],
            "source_coverage": original["source_coverage"], "config": original["config"],
            "features_cache": str(cache / "features"), "source_hashes": dataset["originals"],
            "scientific_identity": _science_identity(), "template_plan_id": original["plan_id"],
            "method": {"outer": "representative animal holdout" if preset == "quick" else "leave one animal out",
                       "inner_splits": inner_splits if preset == "full" else 0,
                       "trials_per_study": trials if preset == "full" else 0,
                       "fixed_params": None if preset == "full" else original["screening"]["fixed_params"],
                       "deployment_fit": preset == "full"},
            "threads": threads, "xgboost_device": xgboost_device, "arms": arms, "jobs": jobs,
            "paper_specs": specs, "comparison_specs": paired}
    write_json(path, plan)
    return {"jobs": jobs, "plan_sha256": digest(path), "source_sha256": dataset["sha256"],
            "dataset_path": str(csv_path), "preset": preset}


def _load_plan(run_dir):
    manifest = read_json(run_dir / "manifest.json", {})
    path = run_dir / "plan.json"
    if not path.is_file() or digest(path) != manifest.get("plan_sha256"):
        raise ValueError("The Apollo plan differs from the frozen run manifest.")
    plan = read_json(path)
    if plan["jobs"] != manifest.get("jobs") or plan["source"]["sha256"] != manifest.get("source_sha256"):
        raise ValueError("The Apollo task graph or dataset differs from the frozen run manifest.")
    return plan


def validate_resume(run_dir):
    """Reject scientific changes before the scheduler accepts any completed job."""
    plan = _load_plan(Path(run_dir).resolve())
    if _science_identity() != plan["scientific_identity"]:
        raise ValueError("Apollo scientific code or package versions changed. Keep this run and create a fresh plan.")
    if verified_digest(plan["dataset_path"]) != plan["source"]["sha256"]:
        raise ValueError("The registered dataset differs from the frozen Apollo plan.")
    return plan


def _shard(run_dir, arm, fold):
    return run_dir / "shards" / arm / f"fold-{fold:02d}"


def _stage_evidence(folder, stage, plan, phase):
    return workbench.verify_phase(stage, folder, {"source": plan["source"], "animals": plan["animal_ids"],
                                                  "screening": plan["screening"]}, phase)


def _report(run_dir, plan):
    from .workbench_reports import write_workbench_report
    outputs = run_dir / "outputs"
    phase = "screening" if plan["preset"] == "quick" else "cv"
    stages = deepcopy(plan["arms"])
    for stage in stages:
        record = stage[phase]
        folder = outputs / record["artifacts_path"]
        analysis = _stage_evidence(folder, stage, plan, phase)
        record.update(result=analysis, verified=True, status="completed", completed_folds=len(analysis["folds"]),
                      report_html=record["artifacts_path"] + "/index.html")
    result = {"preset": plan["preset"], "source": plan["source"], "config": plan["config"], "stages": stages,
              "paper_specs": plan["paper_specs"] if phase == "cv" else [],
              "comparison_specs": plan["comparison_specs"], "plan_id": digest(run_dir / "plan.json")}
    write_workbench_report(result, outputs)
    return [p for name in ("paper", "workbench") for p in sorted((outputs / name).glob("*")) if p.is_file()]


def run_job(run_dir, job, *, threads, device, progress=None, cancelled=None):
    """Execute one frozen DAG node. Only the report node writes cross-arm outputs."""
    from .engine import run_validation
    from .screening import run_screening
    from .workbench_reports import write_phase_report
    run_dir = Path(run_dir).resolve()
    plan = _load_plan(run_dir)
    if job not in plan["jobs"] or _science_identity() != plan["scientific_identity"]:
        raise ValueError("The task or scientific implementation differs from the frozen plan.")
    required = "cuda:0" if job["resource"] == "gpu" else "cpu"
    if device != required:
        raise ValueError(f"Frozen task {job['id']} requires {required}, received {device}.")
    if job["kind"] == "report":
        return _report(run_dir, plan)
    if threads != plan["threads"]:
        raise ValueError("Assigned threads differ from this scientific run's frozen per-job budget.")
    stage = next(s for s in plan["arms"] if s["id"] == job["arm"])
    model = stage["model"]
    source = Path(plan["dataset_path"])
    if verified_digest(source) != plan["source"]["sha256"]:
        raise ValueError("The registered dataset differs from the frozen Apollo plan.")
    execution = {"preset": plan["preset"], "device": device, "model_index": stage["model_index"],
                 "feature_cache": plan["features_cache"]}
    if job["kind"] == "assemble" and plan["preset"] == "loao":
        # LOAO assembly verifies existing checkpoints and never calls the fitter.
        # The checkpoints were trained on the declared original backend.
        execution["device"] = "cuda:0" if model == "xgboost" and plan["xgboost_device"] == "cuda" else "cpu"
    kwargs = {"progress": progress, "cancelled": cancelled, "execution": execution}
    outer = stage["expected_outer_folds"]
    if job["kind"] == "fold":
        fold = job["fold"]
        folder = _shard(run_dir, stage["id"], fold)
        run_validation(source, stage["config"], folder, outer_fold=fold,
                       resume=(folder / ".checkpoints/run.json").is_file(), **kwargs)
        checkpoint = folder / ".checkpoints" / f"fold_{fold:02d}" / "manifest.json"
        inventory = read_json(checkpoint)["files"]
        return [folder / ".checkpoints/run.json", checkpoint, *[folder / key for key in inventory]]
    phase = "screening" if job["kind"] == "screen" else "cv"
    folder = run_dir / "outputs" / stage[phase]["artifacts_path"]
    if (folder / "completion.json").is_file():
        analysis = _stage_evidence(folder, stage, plan, phase)
    else:
        if phase == "screening":
            analysis = run_screening(source, stage["config"], folder, plan["screening"]["animal_ids"],
                                     resume=(folder / ".screening_identity.json").is_file(), **kwargs)
        else:
            shards = {i: _shard(run_dir, stage["id"], i) for i in range(1, outer + 1)}
            analysis = run_validation(source, stage["config"], folder, verified_folds=shards,
                                      resume=(folder / ".checkpoints/run.json").is_file(), **kwargs)
        workbench._verify_analysis(analysis, stage, {"source": plan["source"], "animals": plan["animal_ids"],
                                                     "screening": plan["screening"]}, phase)
        # The screening engine already seals this file in its own recovery inventory.
        if phase == "cv":
            write_json(folder / "analysis_result.json", analysis)
        inventory = workbench._phase_inventory(stage, folder, phase, analysis)
        write_json(folder / "completion.json", {"phase": phase, "config_hash": fingerprint(stage["config"]),
                                               "files": inventory})
    write_phase_report({**analysis, "experiment_label": stage["label"]}, stage["config"], folder, phase)
    files = [folder / f["path"] for f in read_json(folder / "completion.json")["files"]]
    return [*files, folder / "completion.json", folder / "index.html"]


def export_run(run_dir, destination=None):
    """Expose completed reports or copy their sealed evidence to a new directory."""
    run_dir = Path(run_dir).resolve()
    plan = _load_plan(run_dir)
    outputs = run_dir / "outputs"
    phase = "screening" if plan["preset"] == "quick" else "cv"
    for stage in plan["arms"]:
        _stage_evidence(outputs / stage[phase]["artifacts_path"], stage, plan, phase)
    from .apollo_scheduler import _verified
    if not _verified(run_dir, "report", digest(run_dir / "manifest.json")):
        raise ValueError("Combined reports are pending. Resume the run to finish the report job.")
    if destination is None:
        return outputs
    destination = Path(destination).expanduser().resolve()
    if destination == run_dir or destination.is_relative_to(run_dir) or destination.exists():
        raise ValueError("Choose a new export directory outside this run.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".apollo-export-", dir=destination.parent) as temp:
        staged = Path(temp) / "export"
        shutil.copytree(outputs, staged)
        for name in ("plan.json", "manifest.json"):
            shutil.copy2(run_dir / name, staged / name)
        os.rename(staged, destination)
    return destination
