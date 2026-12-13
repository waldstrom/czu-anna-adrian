"""Progressive scientific experiments: screen every hypothesis, then validate.

Numerical plans are immutable. The server alone writes scheduler controls;
workers only read their atomic snapshot. A completed screening fit can never
satisfy a cross-validation checkpoint or overwrite an older analysis.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import ExitStack
from pathlib import Path
import time
import traceback

from .overnight import (automatic_threads, fingerprint, run_lock, verify_stage,
                        _stage_files, analysis_identity as base_identity)
from .runtime import digest, now, read_json, write_json
from .source_identity import verified_digest
from . import paper_plan

KIND = "workbench"
PROTOCOL = "matched-paper-workbench-v2"
DEFAULT_IDS = paper_plan.PAPER_IDS
PHASES = ("screening", "cv")
DECISIONS = ("undecided", "promising", "not_supported", "inconclusive")
CATALOG = (
    *paper_plan.paper_catalog(),
    ("weighted", "Mild class weights", "The movement model with capped weights from original training support.", "hypothesis", True),
    ("rare-phase", "Rare-behavior training alignments", "Running and Trotting gain 0.25-second training offsets; evaluation stays at one second.", "hypothesis", True),
    ("pooled", "Running + Trotting pooled", "A six-class Fast locomotion task, compared in the same six-class label space.", "hypothesis", True),
    ("raw-motion", "Raw movement peaks", "Only the 36 motion additions use unsmoothed acceleration; compare with filtered movement.", "hypothesis", True),
    ("primary", "XGBoost and Random Forest reference", "Rerun the original one-second model comparison on the selected source.", "reviewer", False),
    ("no-magnetometer", "Remove magnetometer", "Acceleration and its derived VeDBA on matched animal holdouts.", "reviewer", False),
    ("temporal-15s", "15-second recording blocks", "Within-animal temporal sensitivity with a three-second boundary exclusion.", "reviewer", False),
    ("temporal-60s", "60-second recording blocks", "Longer within-animal held-out intervals, with a three-second boundary exclusion.", "reviewer", False),
    ("window-2s", "2-second output intervals", "Rerun the original output-resolution sensitivity on the selected source.", "reviewer", False),
    ("window-3s", "3-second output intervals", "Rerun the original output-resolution sensitivity on the selected source.", "reviewer", False),
)
COMPARISONS = (
    *((name + suffix, baseline + suffix) for name, baseline in paper_plan.BASELINE.items() for suffix in ("", "-6")),
    # On the same six-label task, compare a direct fit to post-hoc pooling.
    *((name + "-6", name) for name in paper_plan.CORE + paper_plan.CANDIDATES),
    ("weighted", "motion"), ("rare-phase", "weighted"), ("pooled", "rare-phase"),
    ("raw-motion", "motion"), ("no-magnetometer", "local"))


class PhasePaused(RuntimeError):
    """A stage yields after a durable fold, without stopping other stages."""


def catalog():
    return [{"id": identifier, "label": label, "description": description, "family": family,
             "default_selected": identifier in DEFAULT_IDS, "requires_continuous": continuous}
            for identifier, label, description, family, continuous in CATALOG]


def defaults():
    return {"auto_cv": True, "smart_cv": True, "screening_animal_count": 1, "trials": 12,
            "inner_splits": 3, "threads": automatic_threads()}


def analysis_identity():
    value = base_identity()
    value["protocol"] = PROTOCOL
    folder = Path(__file__).parent
    for name in ("workbench.py", "paper_plan.py", "animal_cache.py", "model_bundle.py", "screening.py", "revision_data.py", "multitemporal_features.py", "motion_features.py", "importance.py", "__init__.py"):
        if (folder / name).is_file():
            value["source"][name] = digest(folder / name)
    return value


def checked_options(options=None):
    options = deepcopy(options or {})
    allowed = {*defaults(), "experiment_ids", "fresh_run", "request_id"}
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError("Unknown workbench settings. Select experiments, screening coverage and a CV budget.")
    result = {**defaults(), **options}
    for name, low, high in (("screening_animal_count", 1, 3), ("trials", 1, 100), ("inner_splits", 2, 6), ("threads", 1, 256)):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer between {low} and {high}.")
    for name in ("auto_cv", "smart_cv", "fresh_run"):
        if name in result and not isinstance(result[name], bool):
            raise ValueError(f"{name} must be a boolean.")
    chosen = result.setdefault("experiment_ids", list(DEFAULT_IDS))
    known = {item[0] for item in CATALOG}
    if not isinstance(chosen, list) or not chosen or any(not isinstance(x, str) or x not in known for x in chosen) or len(set(chosen)) != len(chosen):
        raise ValueError("Choose at least one unique experiment from the workbench catalog.")
    request_id = result.get("request_id")
    if request_id is not None and (not isinstance(request_id, str) or not 1 <= len(request_id) <= 100):
        raise ValueError("request_id must be a nonempty string of at most 100 characters.")
    return result


def stage_config(base, identifier):
    from .revision_lab import STAGES
    value = deepcopy(base)
    if identifier in DEFAULT_IDS:
        paper_plan.configure(value, identifier)
    elif identifier in {"weighted", "rare-phase", "pooled", "raw-motion"}:
        definition = next(row for row in STAGES if row[0] == identifier)
        _, _, context, motion, weights, dense, pooling, _ = definition
        value["features"].update(multitemporal=context, motion=motion,
            motion_source="raw" if identifier == "raw-motion" else "filtered")
        value["training"].update(class_weight=weights, rare_phase_augmentation=dense)
        value["label_pooling"] = pooling
    if identifier == "primary":
        value["models"] = ["xgboost", "random_forest"]
    if identifier == "no-magnetometer":
        value["features"]["include_magnetometer"] = False
    if identifier.startswith("temporal-"):
        value["validation"].update(strategy="blocked_time", n_splits=5,
            block_seconds=15. if identifier == "temporal-15s" else 60., gap_seconds=3.)
    if identifier.startswith("window-"):
        seconds = 2. if identifier == "window-2s" else 3.
        value["features"].update(window_seconds=seconds, stride_seconds=seconds)
    return value


def build_plan(path, dataset, *, parent_run_id=None, options=None, progress=None):
    from .engine import audit_dataset, _config_errors
    from .features import feature_spec
    from .overnight import fixed_config
    from .screening import screening_cohort, FIXED_PARAMS
    options = checked_options(options)
    path = Path(path).resolve()
    config = fixed_config(dataset.get("profile", {}), threads=options["threads"])
    config["models"] = ["xgboost"]
    config["features"].update(multitemporal="off", motion="off", motion_source="filtered")
    config["training"] = {"class_weight": "off", "rare_phase_augmentation": False}
    config["label_pooling"] = "off"
    config["tuning"].update(trials=options["trials"], search_space="expanded")
    config["validation"]["inner_splits"] = options["inner_splits"]
    config["importance"].update(enabled=True, repeats=3, max_samples=5000, detail="multiscale")
    audit = audit_dataset(str(path), config, progress=progress)
    if not audit.get("ok"):
        raise ValueError("Source audit needs attention: " + "; ".join(str(item.get("message", item)) for item in audit.get("errors", [])))
    # Confirm the audited content and the current file both match the registry.
    expected_sha = dataset.get("sha256")
    if audit["file_info"]["sha256"] != expected_sha or verified_digest(path) != expected_sha:
        raise ValueError("The registered input changed. Import it again before starting new experiments.")
    animals = sorted(str(item["animal_id"]) for item in audit["animals"])
    if options["screening_animal_count"] >= len(animals):
        raise ValueError("Screening must leave at least one complete animal for training.")
    screening_animals, ranking = screening_cohort(audit, count=options["screening_animal_count"])
    continuous = config.get("timestamp_policy") == "exact_elapsed" and config.get("unlabelled_policy") == "context_only"
    descriptions = {item["id"]: item for item in catalog()}
    stages = []
    for identifier in options["experiment_ids"]:
        description = descriptions[identifier]
        if description["requires_continuous"] and not continuous:
            raise ValueError(f"{description['label']} requires the revised continuous TXT recordings. Original reviewer tests and Local reference can use the older CSV.")
        supplied = stage_config(config, identifier)
        if supplied["label_pooling"] == "locomotion" and not {"Running", "Trotting"} <= set(audit["summary"]["modelled_classes"]):
            raise ValueError("Pooled comparisons require Running and Trotting in the source.")
        errors = _config_errors(supplied)
        if errors:
            raise ValueError(description["label"] + ": " + "; ".join(item["message"] for item in errors))
        stages.append({**description, "config": supplied, "features": len(feature_spec(supplied)),
            "classes": len(audit["summary"]["modelled_classes"]) - int(supplied["label_pooling"] == "locomotion"),
            "expected_outer_folds": supplied["validation"]["n_splits"] if supplied["validation"]["strategy"] == "blocked_time" else len(animals),
            "screening": {"status": "pending", "artifacts_path": "screening/" + identifier},
            "cv": {"status": "pending", "artifacts_path": "cv/" + identifier}})
    comparisons = []
    selected = set(options["experiment_ids"])
    for candidate, baseline in COMPARISONS:
        if candidate == "no-magnetometer" and baseline not in selected and "primary" in selected:
            # The original reviewer package calls its local XGBoost reference
            # primary; its additional RF predictions do not enter these pairs.
            baseline = "primary"
        if candidate in selected and baseline in selected:
            comparisons.append({"stage_id": candidate, "baseline_id": baseline})
    plan = {"kind": KIND, "protocol": PROTOCOL, "config": config, "stages": stages,
        "source": {"sha256": dataset["sha256"], "filename": dataset["filename"], "dataset_id": dataset["id"]},
        "parent_run_id": parent_run_id, "analysis_identity": analysis_identity(),
        "options": {key: value for key, value in options.items() if key not in {"fresh_run", "request_id"}},
        "audit_summary": audit["summary"], "source_coverage": audit.get("coverage", []), "animals": animals,
        "screening": {"animal_ids": screening_animals, "count": len(screening_animals), "fits_per_model": 1,
            "fixed_params": FIXED_PARAMS, "tuning_trials": 0,
            "ranking": ranking, "selection": "Smallest total variation distance between an animal’s labelled time budget and the mean proportions of the other animals. Equal animal weights. All observed classes must remain in training. Temporal checks use one fixed time-block fold."},
        "paper_specs": paper_plan.paper_specs(stages), "selection_policy": paper_plan.POLICY,
        "comparisons": comparisons,
        "workload": {"screening_model_fits": sum(len(s["config"]["models"]) for s in stages),
            "cv_model_fits": sum(s["expected_outer_folds"] * len(s["config"]["models"]) * (options["trials"] * options["inner_splits"] + 1) for s in stages),
            "final_model_fits": sum(len(s["config"]["models"]) * (options["trials"] * options["inner_splits"] + 1)
                                    for s in stages if s["config"]["deployment"]["fit_final"]),
            "upper_bound_before_selection": True, "duration_guaranteed": False},
        "assumptions": [
            "All quick hypotheses are attempted before automatic CV begins. Screening is exploratory and uses fixed settings without inner tuning.",
            "Quick screening, partial CV and completed CV are separate evidence. A quick fit cannot satisfy a nested CV fold.",
            "The holdout minimizes the distance to the other animals’ mean behavior proportions before fitting. Sparse or missing behaviors limit conclusions.",
            "Core paper comparisons are retained whatever their quick score. Optional posture and gait combinations use a prespecified screening rule when automatic selection is enabled.",
            "Short and long context use maximum widths of 10 and 30 seconds on the same one-second grid. VeDBA is derived from acceleration in both.",
            "After each paper validation, the final models are tuned separately on all eligible data. Their training scores are not validation results.",
            "All data, splits, feature definitions and CV budgets are frozen. Pause, skip, priority and scientific decisions are separately recorded scheduler actions.",
            "Inspecting screening or previous animal results can guide exploration, but later CV on those animals does not erase model-selection bias. The original manuscript primary analysis is preserved.",
            "Running/Trotting pooling is compared in the same six-class space on identical targets. Different epoch lengths or split strategies are not reported as paired improvements.",
            "OTHER/0 remains context only in revised recordings. Temporal block checks describe within-animal performance, not unseen-animal generalization.",
            "Background work continues while the browser is closed; the local launcher and machine must keep running. Completed folds are saved for compatible resumption."]}
    plan["plan_id"] = fingerprint(plan)
    if progress:
        progress({"stage": "plan", "message": f"Prepared {len(stages)} experiments for {len(animals)} animals. "
                  f"Representative screening holdout: {', '.join(screening_animals)}. CPU budget: {options['threads']}."})
    return plan


def initial_controls(plan):
    return {"version": 1, "automation_revision": 0, "auto_cv": plan["options"]["auto_cv"], "order": [s["id"] for s in plan["stages"]],
        "stages": {s["id"]: {"screening": "run", "cv": "run", "cv_requested": False,
            "decision": "undecided", "note": "", "schedule_revision": 0} for s in plan["stages"]}, "history": []}


def initialize_run(directory, path, dataset, plan, *, metadata=None, request_id=None):
    from .author_metadata import parse_metadata
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Use a fresh workbench run directory.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "artifacts").mkdir()
    request = {"kind": KIND, "dataset_path": str(Path(path).resolve()), "dataset": deepcopy(dataset),
        "demo": bool(dataset.get("demo")), "config": plan["config"], "plan": plan,
        "metadata": metadata or parse_metadata(study=plan["config"].get("metadata", {})), "request_id": request_id}
    state = {"id": directory.name, "kind": KIND, "operation": KIND, "dataset_id": dataset["id"],
        "filename": dataset["filename"], "demo": request["demo"], "status": "queued",
        "created_at": now(), "updated_at": now(), "plan_id": plan["plan_id"],
        "progress": {"stage": "queued", "phase": "screening", "message": "Quick hypothesis tests are queued before background CV.", "completed": 0, "total": len(plan["stages"])}}
    write_json(directory / "request.json", request)
    write_json(directory / "status.json", state)
    write_json(directory / "controls.json", initial_controls(plan))
    write_json(directory / "artifacts/workbench_plan.json", plan)
    write_json(directory / "artifacts/dataset_provenance.json", dataset)
    return state


def verify_request(directory, request=None, *, reports_only=False):
    directory = Path(directory)
    request = request or read_json(directory / "request.json", {})
    if request.get("kind") != KIND:
        raise ValueError("Select a progressive workbench run.")
    plan = request["plan"]
    if fingerprint(plan) != fingerprint(read_json(directory / "artifacts/workbench_plan.json")):
        raise ValueError("The frozen workbench plan changed. Its previous evidence is preserved.")
    if not reports_only and plan["analysis_identity"] != analysis_identity():
        raise ValueError("Numerical code or packages changed. Start a new workbench run; the previous results stay available.")
    path = Path(request["dataset_path"])
    if not path.is_file() or verified_digest(path) != plan["source"]["sha256"]:
        raise ValueError("The frozen input changed or is missing. Restore it or import a new source.")
    return path


def apply_control(directory, payload):
    """Atomic scheduling edits; no model settings or worker result are rewritten."""
    directory = Path(directory)
    request = read_json(directory / "request.json", {})
    if request.get("kind") != KIND:
        raise ValueError("Select a workbench run for experiment controls.")
    if not isinstance(payload, dict) or set(payload) - {"action", "stage_id", "phase", "auto_cv", "order", "decision", "note"}:
        raise ValueError("Invalid experiment control.")
    action, identifier, phase = payload.get("action"), payload.get("stage_id"), payload.get("phase")
    valid_actions = {"pause", "resume", "skip", "queue_cv", "prioritize", "reorder", "set_auto_cv", "decision"}
    if action not in valid_actions:
        raise ValueError("Unknown workbench action.")
    # A separate OS-held lock also protects concurrent server instances. Workers
    # never write this document, so their progress cannot lose a user's edit.
    with run_lock(directory / ".scheduler"):
        controls = read_json(directory / "controls.json", initial_controls(request["plan"]))
        if action not in {"reorder", "set_auto_cv"} and identifier not in controls["stages"]:
            raise ValueError("Unknown experiment in this frozen run.")
        if action in {"pause", "resume", "skip"}:
            if phase not in PHASES:
                raise ValueError("Choose screening or cv for this action.")
            controls["stages"][identifier][phase] = {"pause": "pause", "resume": "run", "skip": "skip"}[action]
            if phase == "cv" and action == "resume":
                controls["stages"][identifier]["cv_requested"] = True
        elif action == "queue_cv":
            controls["stages"][identifier].update(cv="run", cv_requested=True)
        elif action == "prioritize":
            controls["order"] = [identifier] + [x for x in controls["order"] if x != identifier]
        elif action == "reorder":
            order = payload.get("order")
            if not isinstance(order, list) or len(order) != len(controls["order"]) or set(order) != set(controls["order"]):
                raise ValueError("The new order must contain every experiment exactly once.")
            controls["order"] = order
        elif action == "set_auto_cv":
            if not isinstance(payload.get("auto_cv"), bool):
                raise ValueError("auto_cv must be a boolean.")
            controls["auto_cv"] = payload["auto_cv"]
        elif action == "decision":
            if payload.get("decision") not in DECISIONS:
                raise ValueError("Unknown scientific decision.")
            note = payload.get("note", "")
            if not isinstance(note, str) or len(note) > 5000:
                raise ValueError("A decision note must contain at most 5000 characters.")
            controls["stages"][identifier].update(decision=payload["decision"], note=note)
        if action in {"pause", "resume", "skip", "queue_cv"}:
            controls["stages"][identifier]["schedule_revision"] = controls["stages"][identifier].get("schedule_revision", 0) + 1
        if action == "set_auto_cv":
            controls["automation_revision"] = controls.get("automation_revision", 0) + 1
        controls["version"] += 1
        controls["history"].append({"at": now(), "version": controls["version"], **deepcopy(payload)})
        write_json(directory / "controls.json", controls)
        write_json(directory / "artifacts/workbench_decisions.json", controls)
    return controls


def _verify_analysis(analysis, stage, plan, phase):
    if analysis.get("status") != "completed" or analysis.get("summary", {}).get("input_sha256") != plan["source"]["sha256"]:
        raise ValueError("Completed phase evidence has a different source or incomplete status.")
    folds = analysis.get("folds", [])
    if not folds or any(not f.get("train_row_hash") or not f.get("test_row_hash") for f in folds):
        raise ValueError("Raw partition fingerprints are missing from phase evidence.")
    if phase == "screening":
        if analysis.get("evaluation_kind") != "screening" or len(folds) != 1:
            raise ValueError("Screening requires one explicitly marked fixed-setting holdout fit.")
        if stage["config"]["validation"]["strategy"] != "blocked_time":
            expected = set(plan["screening"]["animal_ids"])
            if set(folds[0].get("test_animals", [])) != expected or set(folds[0].get("train_animals", [])) != set(plan["animals"]) - expected:
                raise ValueError("Screening animals differ from the frozen shared cohort.")
        return
    if analysis.get("evaluation_kind") == "screening" or analysis.get("summary", {}).get("outer_folds") != stage["expected_outer_folds"] or len(folds) != stage["expected_outer_folds"] or len({f.get("fold") for f in folds}) != len(folds):
        raise ValueError("Nested CV has not completed every required outer fold.")
    if stage["config"]["validation"]["strategy"] == "leave_one_animal_out":
        expected = set(plan["animals"])
        tests = [f.get("test_animals", []) for f in folds]
        if any(len(x) != 1 for x in tests) or {a for x in tests for a in x} != expected or any(set(f.get("train_animals", [])) != expected - set(f.get("test_animals", [])) for f in folds):
            raise ValueError("Nested CV does not contain the distinct frozen animal holdouts.")


def _required_phase_files(stage, phase, analysis=None):
    required = {"analysis_result.json", "predictions_oof.csv", "config.json", "metrics_summary.json", "partition_isolation.json"}
    if phase == "screening":
        required.update({"screening.json", "split_manifest.json"})
        required.update("models/" + name + "_screening.joblib" for name in stage["config"]["models"])
    else:
        required.add("split_manifest.csv")
        folds = (analysis or {}).get("folds", [])
        required.update(f"models/{name}_fold_{fold['fold']:02d}.joblib" for fold in folds for name in stage["config"]["models"])
        if stage["config"].get("deployment", {}).get("fit_final"):
            required.update({"deployment_fits.json", "inference_bundle.zip"})
            required.update(f"models/{name}_final.joblib" for name in stage["config"]["models"])
    return required


def _phase_inventory(stage, folder, phase, analysis):
    """Check the engine's original digests before sealing a phase.

    Old Windows CV reports used native separators, unlike screening and fold
    manifests. Normalize only in memory so the saved numerical report is intact.
    """
    expected = {}
    for item in analysis.get("artifacts", []):
        name = item["filename"].replace("\\", "/")
        if ":" in name or any(part in {"", ".", ".."} for part in name.split("/")) or name in expected:
            raise ValueError(f"Invalid or duplicate numerical artifact path: {name}")
        # On retries the engine may have seen a previous workbench wrapper.
        # _stage_files independently hashes the current wrapper below.
        if name != "analysis_result.json":
            expected[name] = item["sha256"]
    inventory = _stage_files(folder, {"artifacts": [{"filename": name} for name in expected]})
    missing = _required_phase_files(stage, phase, analysis) - {item["path"] for item in inventory}
    if missing:
        raise ValueError("Missing required numerical artifacts: " + ", ".join(sorted(missing)))
    for item in inventory:
        if item["path"] != "analysis_result.json" and expected[item["path"]] != item["sha256"]:
            raise ValueError("Numerical artifact checksum changed: " + item["path"])
    return inventory


def verify_phase(stage, folder, plan, phase):
    folder = Path(folder)
    completion = read_json(folder / "completion.json", {})
    files = completion.get("files")
    if completion.get("phase") != phase or not isinstance(files, list) or any(not isinstance(item, dict) or not item.get("path") or not item.get("sha256") for item in files):
        raise ValueError("The saved phase completion or artifact inventory is invalid.")
    names = [item["path"] for item in files]
    analysis = read_json(folder / "analysis_result.json", {})
    if len(set(names)) != len(names) or not _required_phase_files(stage, phase, analysis) <= set(names):
        raise ValueError("Required numerical artifacts are missing from the completed phase inventory.")
    analysis = verify_stage(stage, folder, plan["source"]["sha256"])
    _verify_analysis(analysis, stage, plan, phase)
    return analysis


def _frozen_stage_design(stage):
    """Include paths and completion expectations, not just model settings."""
    return {**{key: value for key, value in stage.items() if key not in PHASES},
        "phase_paths": {phase: stage.get(phase, {}).get("artifacts_path") for phase in PHASES}}


def refresh_idle_overview(directory):
    """Refresh derived discussion pages without rewriting numerical run state.

    API polling retries a refresh deferred while the worker releases its final
    lock. The source marker avoids repeated rendering of unchanged idle runs.
    """
    from .workbench_reports import write_workbench_report
    directory = Path(directory)
    if read_json(directory / "status.json", {}).get("status") in {"queued", "running", "cancelling", "pausing"}:
        return False
    with ExitStack() as stack:
        try:
            stack.enter_context(run_lock(directory))
        except ValueError:
            return False
        if read_json(directory / "status.json", {}).get("status") in {"queued", "running", "cancelling", "pausing"}:
            return False
        result_path = directory / "result.json"
        result = read_json(result_path)
        if not result:
            return False
        request = read_json(directory / "request.json", {})
        plan = request.get("plan", {})
        if request.get("kind") != KIND or result.get("plan_id") != plan.get("plan_id") or (
                fingerprint([_frozen_stage_design(s) for s in result.get("stages", [])]) !=
                fingerprint([_frozen_stage_design(s) for s in plan.get("stages", [])])):
            raise ValueError("The saved experiment design differs from its frozen plan; the overview was not regenerated.")
        controls = read_json(directory / "controls.json", initial_controls(plan))
        marker = directory / "artifacts/workbench/.overview_source.json"
        source = {"controls_version": controls["version"], "result_sha256": digest(result_path)}
        if read_json(marker) == source and (marker.parent / "index.html").is_file():
            return False
        # Keep existing integrity_failure flags intact: the report refuses their
        # metrics and links even if older derived fields remain in the record.
        result["controls"] = controls
        write_workbench_report(result, directory / "artifacts")
        write_json(marker, source)
        return True


def _partial_cv(folder, stage, plan):
    """Build read-only descriptive summaries from verified complete fold files."""
    import pandas as pd
    from .engine import _load_fold_checkpoint
    from .metrics import evaluate
    folder = Path(folder)
    identity = read_json(folder / ".checkpoints/run.json")
    if not identity:
        return None
    states, predictions = [], {name: [] for name in stage["config"]["models"]}
    for checkpoint in sorted((folder / ".checkpoints").glob("fold_*")):
        state = read_json(checkpoint / "state.json", {})
        summary = state.get("summary", {})
        if not summary:
            raise ValueError("A completed fold checkpoint has no split summary.")
        verified = _load_fold_checkpoint(folder, identity, summary["fold"], stage["config"]["models"], summary)
        states.append(verified)
        for name, table in verified["predictions"].items():
            predictions[name].append(table)
    if not states:
        return None
    models = {}
    tables = []
    for name, pieces in predictions.items():
        table = pd.concat(pieces, ignore_index=True)
        tables.append(table)
        classes = plan["audit_summary"]["modelled_classes"]
        if stage["config"].get("label_pooling") == "locomotion":
            classes = sorted({"Fast locomotion" if label in {"Running", "Trotting"} else label for label in classes})
        models[name] = {"pooled": evaluate(table["label"], table["prediction"], None, classes, table),
            "per_animal": [{"animal_id": animal, **evaluate(part["label"], part["prediction"], None, classes, part)} for animal, part in table.groupby("animal_id")],
            "bootstrap": {"intervals": {}, "limitation": "Partial CV; conditional intervals are deferred until the full design completes."}}
    partial = folder / "partial"
    partial.mkdir(exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(partial / "predictions_oof.csv", index=False)
    importance = [row for value in states for row in value.get("importance_rows", [])]
    if importance:
        pd.DataFrame(importance).to_csv(partial / "importance_raw.csv", index=False)
    result = {"status": "partial", "evaluation_kind": "partial_cv", "summary": {
        "input_sha256": plan["source"]["sha256"], "outer_folds": len(states), "expected_outer_folds": stage["expected_outer_folds"],
        "models": list(models), "strategy": stage["config"]["validation"]["strategy"]},
        "folds": [value["summary"] for value in states], "metrics": models, "models": models,
        "limitations": ["Only saved, checksummed outer folds are shown. These are partial results; do not compare different sets of held-out animals as a paired effect."],
        "artifacts": []}
    write_json(partial / "analysis_result.json", result)
    return result, partial


def execute(directory):
    from .activity import ActivityLog
    from .engine import run_validation, ValidationCancelled
    from .screening import run_screening
    from .workbench_reports import write_phase_report, write_workbench_report
    from .worker import publish_single
    directory = Path(directory).resolve()
    request = read_json(directory / "request.json", {})
    path = verify_request(directory, request)
    plan = request["plan"]
    with run_lock(directory):
        log = ActivityLog(directory)
        out = directory / "artifacts"
        result = read_json(directory / "result.json") or {"kind": KIND, "plan_id": plan["plan_id"],
            "status": "running", "source": plan["source"], "config": plan["config"], "demo": request["demo"],
            "screening": plan["screening"], "assumptions": plan["assumptions"], "stages": deepcopy(plan["stages"]), "sessions": [],
            "comparison_specs": plan["comparisons"]}
        if (result.get("plan_id") != plan["plan_id"] or
                fingerprint([_frozen_stage_design(s) for s in result["stages"]]) !=
                fingerprint([_frozen_stage_design(s) for s in plan["stages"]])):
            raise ValueError("The saved experiment design differs from its frozen plan.")
        result["paper_specs"] = plan.get("paper_specs", [])
        state = read_json(directory / "status.json", {})
        state.update(status="running", error=None, started_at=state.get("started_at") or now(), finished_at=None)
        result.update(status="running", error=None)
        result["sessions"].append({"started_at": now()})
        by_id = {s["id"]: s for s in result["stages"]}
        cache = {}
        selection_key = None

        def choose():
            nonlocal selection_key
            # Changing a screen invalidates the decision, changing an outer
            # score never can. On restart verification has already run.
            key = [(stage["id"], stage["screening"]["status"], stage["screening"].get("finished_at"))
                   for stage in result["stages"]]
            if selection_key != key:
                def compare(candidate, baseline):
                    from .workbench_reports import _matched
                    try:
                        return _matched(candidate, baseline, out, "screening")
                    except (OSError, KeyError, ValueError):
                        return {"status": "unavailable"}
                result["selection"] = paper_plan.select_for_cv(result["stages"], plan["options"]["smart_cv"], compare)
                write_json(out / "selection.json", result["selection"])
                selection_key = key
            return result["selection"]["decisions"]

        def controls():
            return read_json(directory / "controls.json", initial_controls(plan))

        def cancelled():
            return (directory / "cancel.requested").exists()

        def globally_paused():
            return (directory / "pause.requested").exists()

        def save(packet=False):
            result["controls"] = controls()
            if packet:
                try:
                    result["workbench_packet"] = write_workbench_report(result, out)
                    result.pop("packet_error", None)
                except Exception as exc:
                    result["packet_error"] = str(exc)
                    log.record({"stage": "report", "message": f"Comparison report export failed: {type(exc).__name__}: {exc}"}, level="error")
                    traceback.print_exc()
            state.update(updated_at=now(), screening_completed=sum(s["screening"]["status"] == "completed" for s in result["stages"]),
                cv_completed=sum(s["cv"]["status"] == "completed" for s in result["stages"]), stages_total=len(result["stages"]))
            write_json(directory / "result.json", result)
            write_json(out / "workbench_result.json", result)
            write_json(directory / "status.json", state)

        def publish_partial(stage):
            value = _partial_cv(out / stage["cv"]["artifacts_path"], stage, plan)
            if value:
                partial, folder = value
                partial["experiment_label"] = stage["label"]
                rendered = write_phase_report(partial, stage["config"], folder, "cv", demo=request["demo"])
                stage["cv"].update(completed_folds=len(partial["folds"]), partial_result=partial,
                    partial_report_html=stage["cv"]["artifacts_path"] + "/partial/" + rendered["report_html"])
                save(packet=True)

        # Verify prior completed evidence before exposing it as a reusable phase.
        for stage in result["stages"]:
            for phase in PHASES:
                record = stage[phase]
                if record["status"] == "completed" or (out / record["artifacts_path"] / "completion.json").exists():
                    try:
                        analysis = verify_phase(stage, out / record["artifacts_path"], plan, phase)
                        record.update(result=analysis, verified=True, status="completed", reused=True)
                    except (ValueError, OSError, KeyError) as exc:
                        record.update(status="failed", verified=False, integrity_failure=True, error=str(exc))
                        log.record({"stage": "verification", "stage_id": stage["id"], "phase": phase,
                            "message": f"{stage['label']} · Saved {phase} evidence failed verification: {exc}"}, level="error")
                        for key in ("result", "report_html", "partial_result", "partial_report_html",
                                    "publication_report_html", "completed_folds"):
                            record.pop(key, None)
        save(packet=True)
        try:
            attempted = {phase: {} for phase in PHASES}
            while True:
                setting = controls()
                selected = None
                # Re-evaluate priority and phase after every saved analysis.
                # A screening phase explicitly resumed while CV runs takes the
                # next slot, before another expensive experiment begins.
                for phase in PHASES:
                    if phase == "cv":
                        # Release large raw frames and screening matrices before
                        # allocating the nested training partitions.
                        cache.clear()
                        decisions = choose()
                    for identifier in setting["order"]:
                        stage, choice = by_id[identifier], setting["stages"][identifier]
                        record = stage[phase]
                        revision = (choice.get("schedule_revision", 0), setting.get("automation_revision", 0) if phase == "cv" else 0)
                        if record.get("integrity_failure") or attempted[phase].get(identifier) == revision:
                            continue
                        if record["status"] == "completed" and not record.get("publication_error"):
                            continue
                        if choice[phase] == "skip":
                            record.update(status="skipped", skipped_at=record.get("skipped_at") or now())
                            continue
                        if choice[phase] == "pause":
                            record["status"] = "paused"
                            continue
                        if (phase == "cv" and not choice["cv_requested"] and not decisions[identifier]["promote"]
                                and record["status"] in {"pending", "screen_only", "skipped", "paused"}
                                and not record.get("started_at")):
                            record["status"] = "screen_only"
                            continue
                        if phase == "cv" and not (setting["auto_cv"] or choice["cv_requested"]):
                            if record["status"] not in {"completed", "failed"}:
                                record["status"] = "pending"
                            continue
                        selected = stage
                        break
                    if selected is not None:
                        break
                if selected is None:
                    save(packet=True)
                    break
                if cancelled():
                    raise ValidationCancelled("Workbench stopped; completed numerical evidence remains saved.")
                if globally_paused():
                    raise PhasePaused("Workbench paused at a saved computation boundary.")
                stage = selected
                identifier = stage["id"]
                record = stage[phase]
                attempted[phase][identifier] = revision
                folder = out / record["artifacts_path"]
                record.update(status="running", verified=False, error=None, started_at=record.get("started_at") or now())
                state["progress"] = {"stage": identifier, "stage_id": identifier, "stage_label": stage["label"], "phase": phase,
                    "message": ("Quick screen: " if phase == "screening" else "Nested CV: ") + stage["label"],
                    "completed": len(attempted[phase])-1, "total": len(result["stages"])}
                log.record(state["progress"], force=True)
                save(packet=True)
                last_status_key, last_status_at = None, 0.

                def progress(update):
                    nonlocal last_status_key, last_status_at
                    event = {**update, "stage_id": identifier, "stage_label": stage["label"], "phase": phase,
                             "message": stage["label"] + " · " + update.get("message", "")}
                    log.record(event)
                    key = tuple(event.get(k) for k in ("stage", "model", "fold", "animal"))
                    current = time.monotonic()
                    if (event.get("stage") == "importance" and key == last_status_key and current - last_status_at < 1.
                            and event.get("group_index") != event.get("group_total")):
                        return
                    last_status_key, last_status_at = key, current
                    state.update(updated_at=now(), status="pausing" if globally_paused() else "running", progress=event)
                    write_json(directory / "status.json", state)
                    if phase == "cv" and update.get("stage") in {"fold_checkpoint", "fold_reused"}:
                        publish_partial(stage)
                    boundary = update.get("stage") in {"features", "fold_checkpoint", "fold_reused"}
                    if boundary:
                        choice = controls()
                        command = choice["stages"][identifier]
                        if (globally_paused() or command[phase] in {"pause", "skip"} or
                                phase == "cv" and not (choice["auto_cv"] or command["cv_requested"])):
                            raise PhasePaused("Paused after preserving completed work.")

                try:
                    if (folder / "completion.json").is_file():
                        analysis = verify_phase(stage, folder, plan, phase)
                        progress({"stage": "verification", "message": f"Reusing verified {phase} results from this run."})
                    elif phase == "screening":
                        analysis = run_screening(path, stage["config"], folder, plan["screening"]["animal_ids"],
                            progress=progress, cancelled=cancelled, resume=folder.exists(), cache=cache)
                    else:
                        analysis = run_validation(path, stage["config"], folder, progress=progress, cancelled=cancelled,
                            resume=(folder / ".checkpoints").exists())
                    _verify_analysis(analysis, stage, plan, phase)
                    if not (folder / "completion.json").is_file():
                        write_json(folder / "analysis_result.json", analysis)
                        inventory = _phase_inventory(stage, folder, phase, analysis)
                        write_json(folder / "completion.json", {"phase": phase, "config_hash": fingerprint(stage["config"]), "files": inventory})
                    record.update(status="completed", result=analysis, verified=True, finished_at=now(),
                        completed_folds=len(analysis.get("folds", [])))
                    try:
                        progress({"stage": "report", "message": f"Writing the {phase} report and updating the experiment overview."})
                        rendered = write_phase_report({**analysis, "experiment_label": stage["label"]}, stage["config"], folder, phase, demo=request["demo"])
                        record["report_html"] = record["artifacts_path"] + "/" + rendered["report_html"]
                        record.pop("publication_error", None)
                        save(packet=True)
                        if phase == "cv":
                            enriched = publish_single(deepcopy(analysis), stage["config"], folder, request, request["metadata"])
                            record["publication_report_html"] = record["artifacts_path"] + "/" + enriched["publication"]["report_html"]
                        log.record({"stage": "report_saved", "stage_id": identifier, "phase": phase,
                            "message": f"{stage['label']} · {phase.capitalize()} report saved at {record['report_html']}."})
                    except Exception as exc:
                        record["publication_error"] = str(exc)
                        log.record({"stage": "report_failed", "stage_id": identifier, "phase": phase,
                            "message": f"{stage['label']} · Report export failed: {type(exc).__name__}: {exc}"}, level="error")
                        traceback.print_exc()
                except PhasePaused:
                    command = controls()["stages"][identifier][phase]
                    record["status"] = "skipped" if command == "skip" else "paused"
                    log.record({"stage": record["status"], "stage_id": identifier, "phase": phase,
                        "message": f"{stage['label']} · {phase.capitalize()} {record['status']}."})
                    if globally_paused():
                        raise
                except ValidationCancelled:
                    record["status"] = "paused"
                    raise
                except Exception as exc:
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    log.record({"stage": "phase_failed", "stage_id": identifier, "phase": phase,
                        "message": f"{stage['label']} · {phase.capitalize()} failed: {record['error']}"}, level="error")
                    traceback.print_exc()
                save(packet=True)
            statuses = [s[p]["status"] for s in result["stages"] for p in PHASES]
            final = "completed" if all(x in {"completed", "skipped", "screen_only"} for x in statuses) else "needs_attention" if "failed" in statuses else "paused"
            if result.get("packet_error") or any(s[p].get("publication_error") for s in result["stages"] for p in PHASES):
                final = "needs_attention"
            result["status"] = state["status"] = final
            state["progress"] = {**state.get("progress", {}), "stage": final, "message":
                "All selected phases finished; skipped phases remain recorded." if final == "completed" else
                "Available results are saved. Use phase controls to continue selected experiments."}
        except (PhasePaused, ValidationCancelled) as exc:
            result["status"] = state["status"] = "cancelled" if cancelled() else "paused"
            result["error"] = state["error"] = str(exc)
        except Exception as exc:
            result["status"] = state["status"] = "needs_attention"
            result["error"] = state["error"] = str(exc)
            traceback.print_exc()
        result["sessions"][-1]["finished_at"] = state["finished_at"] = now()
        log.record({"stage": state["status"], "message": f"Workbench {state['status']}. "
            + (state.get("error") or state.get("progress", {}).get("message", ""))},
            level="error" if state["status"] == "needs_attention" else "info", force=True)
        save(packet=True)
        return 0 if state["status"] in {"completed", "paused"} else 2
