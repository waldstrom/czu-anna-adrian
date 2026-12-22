"""A fixed, resumable revision queue, shared by the browser and a headless CLI.

The clock controls how much of the prespecified queue is attempted. It never
changes a model, split, trial budget or headline result in response to scores.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.metadata
from itertools import chain
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

from .runtime import digest, now, read_json, write_json, visible_artifact

PROTOCOL_VERSION = "revision-overnight-v2"
DEFAULT_HOURS = 12.0
ACTIVE = {"queued", "running", "pausing", "cancelling"}
RETIRED_STAGE_ID = "window-0p1s"
RETAINED_STAGE_IDS = ("primary", "no-magnetometer", "no-vedba", "temporal-15s", "temporal-60s",
                      "window-2s", "window-3s", "axes-only")
RETIREMENT_KIND = "withdraw_0p1s_output"


class PauseRequested(RuntimeError):
    """Cooperative pause before the next outer fold, preserving completed folds."""


def automatic_threads():
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        process_count = getattr(os, "process_cpu_count", os.cpu_count)
        count = process_count() or 1
    return max(1, min(256, count - 1))


def checked_hours(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 168:
        raise ValueError("The time budget must be greater than zero and at most 168 hours.")
    return float(value)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def analysis_identity():
    folder = Path(__file__).parent
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "optuna", "xgboost", "xgboost-cpu", "joblib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"protocol": PROTOCOL_VERSION, "python": sys.version.split()[0], "packages": versions,
            "source": {name: digest(folder / name) for name in
                       ("engine.py", "prepared_cache.py", "source_identity.py", "features.py", "feature_parallel.py", "metrics.py", "study_data.py", "overnight.py")}}


def fixed_config(profile=None, *, threads=None):
    """Only the input interpretation comes from the source profile."""
    from .engine import default_config
    config = default_config()
    if profile and profile.get("recognized"):
        suggested = profile.get("config") or profile.get("suggested_config") or {}
        for key in ("columns", "animal_id_policy", "expected_animals", "sampling_hz", "timestamp_format",
                    "timestamp_policy", "unlabelled_policy", "input_stage", "metadata"):
            if key in suggested:
                config[key] = deepcopy(suggested[key])
    config["other_policy"] = "exclude"
    config["features"].update(window_seconds=1., stride_seconds=1., target_hz=config["sampling_hz"],
                              feature_set="combined", include_magnetometer=True, include_vedba=True,
                              include_pose=False, transition_policy="drop", smoothing_samples=5,
                              smoothing_polyorder=2, static_window_seconds=2.)
    config["validation"].update(strategy="leave_one_animal_out", n_splits=7, inner_splits=3,
                                block_seconds=15., gap_seconds=3., seed=42)
    config["models"] = ["xgboost", "random_forest"]
    config["tuning"].update(trials=20, metric="macro_f1", threads=threads or automatic_threads())
    config["importance"].update(enabled=True, repeats=5, max_samples=1000)
    config["uncertainty"]["bootstrap_repeats"] = 1000
    config["deployment"]["fit_final"] = False
    return config


def fixed_stages(base):
    specs = [
        ("primary", "Primary 1-second XGBoost and Random Forest", True,
         "Independent animal validation, fair model comparison and revised main results."),
        ("no-magnetometer", "Remove magnetometer", True,
         "Direct reviewer request: acceleration and its derived VeDBA, on the same animal folds."),
        ("no-vedba", "Remove derived VeDBA", True,
         "Quantify the contribution of the derived acceleration representation."),
        ("temporal-15s", "15-second recording blocks", True,
         "Prespecified within-animal temporal sensitivity, with a 3-second boundary exclusion."),
        ("temporal-60s", "60-second recording blocks", True,
         "Check sensitivity to longer held-out intervals; block length does not prove independence."),
        ("window-2s", "2-second output intervals", False,
         "Supplementary comparison for the existing temporal-resolution table."),
        ("window-3s", "3-second output intervals", False,
         "Supplementary comparison for the existing temporal-resolution table."),
        ("axes-only", "Acceleration axes only", False,
         "Remove both magnetometer and derived VeDBA together."),
    ]
    result = []
    for index, (identifier, label, required, reason) in enumerate(specs, 1):
        config = deepcopy(base)
        if identifier != "primary":
            config["models"] = ["xgboost"]
            config["importance"]["enabled"] = False
        if identifier in {"no-magnetometer", "axes-only"}:
            config["features"]["include_magnetometer"] = False
        if identifier in {"no-vedba", "axes-only"}:
            config["features"]["include_vedba"] = False
        if identifier.startswith("temporal-"):
            seconds = 15. if identifier == "temporal-15s" else 60.
            config["validation"].update(strategy="blocked_time", n_splits=5, block_seconds=seconds)
        if identifier.startswith("window-"):
            seconds = {"window-2s": 2., "window-3s": 3.}[identifier]
            config["features"].update(window_seconds=seconds, stride_seconds=seconds)
        folds = config["validation"]["n_splits"] if identifier.startswith("temporal-") else config["expected_animals"]
        fits = folds * len(config["models"]) * (config["tuning"]["trials"] * config["validation"]["inner_splits"] + 1)
        result.append({"id": identifier, "label": label, "priority": index, "required": required,
                       "reason": reason, "config": config, "status": "pending", "model_fits": fits,
                       "artifacts_path": "stages/" + identifier})
    return result


def current_stages(base):
    """Keep the original eight-stage definition intact for saved-plan recovery."""
    active = [stage for stage in fixed_stages(base) if stage["id"] not in {"no-vedba", "axes-only"}]
    for priority, stage in enumerate(active, 1):
        stage["priority"] = priority
    return active


def build_plan(path, dataset=None, *, threads=None):
    from .engine import _prepare, _eligible, _folds, _fold_summary
    from .experiments import _count_windows
    from .study_data import profile_csv
    path = Path(path)
    dataset = dataset or {}
    profile = dataset.get("profile")
    if profile is None:
        profile = profile_csv(path)
    config = fixed_config(profile, threads=threads)
    frame, audit = _prepare(path, config)
    config = audit["config"]
    errors = [e.get("message", str(e)) for e in audit.get("errors", [])]
    folds = []
    if not errors:
        try:
            for item in _folds(_eligible(frame, config), config):
                summary = _fold_summary(item, config)
                inner = _folds(item[1], config, inner=True)
                for _, a, b, _ in chain((item,), inner):
                    if not _count_windows(a, config) or not _count_windows(b, config):
                        raise ValueError("The fixed 1-second primary design has an empty training or validation partition after window eligibility checks.")
                folds.append(summary)
        except ValueError as exc:
            errors.append(str(exc))
    stages = current_stages(config)
    source = {"sha256": audit.get("file_info", {}).get("sha256") or digest(path),
              "filename": dataset.get("filename", path.name), "bytes": path.stat().st_size}
    assumptions = [
        "The primary analysis is fixed before fitting: 1-second output, XGBoost and Random Forest, leave-one-animal-out validation, 20 tuning trials and three inner group folds for each model.",
        "Other is excluded from both fitting and evaluation. Mixed-label windows are dropped and their coverage is reported. The seven defined behaviors remain the prediction task.",
        "Only source-profile input interpretation is reused. Earlier exploratory settings and favorable scores do not select the primary analysis.",
        "New smoothing, VeDBA computation and feature extraction stay inside each training or held-out partition. Supplied VeDBA and supplied smoothed columns are not used.",
        "Each sensitivity is an XGBoost analysis with the same tuning budget. Random Forest is fitted once in the primary matched comparison.",
        "The time budget pauses before the next outer fold. A current fold may finish after the budget. Completed folds and stages are retained; incomplete folds restart on resume.",
        "No model ranking changes the headline analysis. Failure and unavailable evidence remain visible. No final deployment model or new feature search is requested.",
    ]
    if config.get("timestamp_policy") == "uniform_within_second":
        assumptions.append("Authorized time reconstruction: rows are evenly distributed within each recorded second using observed row counts. Repetitions and overlaps are retained and audited by source line; entire source-second buckets stay within one split. Assigned times do not verify physical 10-Hz or 1-Hz acquisition.")
    assumptions.append("There is no acquisition-rate experiment in this deadline-focused queue. Describe 1-second behavioral output; physical low-rate acquisition and battery-life claims remain unsupported.")
    assumptions.append("The study team withdrew the 0.1-second output sensitivity. All six stages retain VeDBA computed from acceleration. The sensor comparison removes only magnetometry.")
    if config.get("animal_id_policy") == "logger_individual_suffix":
        assumptions.append("The established study identity mapping is retained: DT suffix identifies the biological animal; the prefix identifies logger hardware. Neither is a predictor.")
    identity = analysis_identity()
    plan = {"kind": "overnight", "protocol": PROTOCOL_VERSION, "ok": not errors, "errors": errors,
            "config": config, "stages": stages, "source": source, "analysis_identity": identity,
            "assumptions": assumptions, "primary_folds": folds, "audit_summary": audit.get("summary", {}),
            "warnings": audit.get("warnings", []), "default_hours": DEFAULT_HOURS,
            "workload": {"stages": len(stages), "core_stages": sum(s["required"] for s in stages),
                         "core_model_fits": sum(s["model_fits"] for s in stages if s["required"]),
                         "maximum_model_fits": sum(s["model_fits"] for s in stages),
                         "threads": config["tuning"]["threads"], "duration_guaranteed": False}}
    plan["plan_id"] = fingerprint({"source": source["sha256"], "config": config, "identity": identity,
                                   "stages": [{"id": s["id"], "config": s["config"]} for s in stages]})
    return plan


def initialize_run(directory, path, dataset, plan, *, hours=DEFAULT_HOURS, metadata=None):
    from .author_metadata import parse_metadata
    directory, path = Path(directory), Path(path).resolve()
    hours = checked_hours(hours)
    if not plan.get("ok"):
        raise ValueError("Resolve the primary data checks first: " + "; ".join(plan.get("errors", [])))
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("The output directory already contains files. Use resume to preserve its frozen plan.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "artifacts").mkdir(exist_ok=True)
    metadata = metadata or parse_metadata(study=plan["config"].get("metadata", {}))
    if not metadata.get("validation", {}).get("ok", True):
        raise ValueError("Correct the saved author metadata before starting the overnight queue.")
    dataset = deepcopy(dataset)
    dataset.setdefault("id", uuid.uuid4().hex)
    dataset.setdefault("filename", path.name)
    dataset.setdefault("sha256", plan["source"]["sha256"])
    dataset.setdefault("demo", False)
    request = {"kind": "overnight", "dataset_path": str(path), "dataset": dataset,
               "demo": bool(dataset.get("demo")), "config": plan["config"], "plan": plan,
               "hours": hours, "metadata": metadata}
    state = {"id": directory.name, "kind": "overnight", "dataset_id": dataset["id"],
             "filename": dataset["filename"], "demo": request["demo"], "status": "queued",
             "operation": "overnight", "created_at": now(), "updated_at": now(),
             "plan_id": plan["plan_id"], "progress": {"stage": "queued", "message": "Fixed revision plan queued", "completed": 0, "total": len(plan["stages"])}}
    write_json(directory / "request.json", request)
    write_json(directory / "status.json", state)
    write_json(directory / "artifacts" / "dataset_provenance.json", dataset)
    write_json(directory / "artifacts" / "overnight_plan.json", plan)
    return state


def verify_request(request):
    path = Path(request["dataset_path"])
    if not path.is_file() or digest(path) != request["plan"]["source"]["sha256"]:
        raise ValueError("The input CSV changed or is missing. This frozen run cannot resume on different data.")
    if analysis_identity() != request["plan"]["analysis_identity"]:
        raise ValueError("Analysis code or numerical software changed. Keep the recorded environment to resume this run, or start a new output directory; existing evidence has been preserved.")
    return path


@contextmanager
def run_lock(directory):
    """Prevent browser/headless workers from writing the same queue together."""
    from .engine import _validation_output_lock
    with _validation_output_lock(Path(directory)):
        yield


def _stage_files(folder, analysis):
    # Rendering replaces report.json and adds publication files. Only immutable
    # analysis evidence belongs in this manifest so a crashed plot can be retried.
    names = {a["filename"] for a in analysis.get("artifacts", [])
             if a.get("filename") not in {"report.json", "studio_result.json", "completion.json"}}
    names.add("analysis_result.json")
    files = []
    for name in sorted(names):
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError("Missing analysis artifact: " + name)
        if visible_artifact(path, folder.resolve()):
            files.append({"path": name, "sha256": digest(path)})
    return files


def verify_stage(stage, folder, expected_sha, *, check_cancel=None, progress=None):
    completion = read_json(folder / "completion.json")
    if not completion or completion.get("config_hash") != fingerprint(stage["config"]):
        raise ValueError("Completed stage identity is missing or different; preserved evidence cannot be reused.")
    for index, item in enumerate(completion["files"]):
        if check_cancel:
            check_cancel()
        if progress:
            progress(index, len(completion["files"]), item["path"])
        file = (folder / item["path"]).resolve()
        if not file.is_relative_to(folder.resolve()) or not file.is_file() or digest(file) != item["sha256"]:
            raise ValueError("Completed stage artifact changed: " + item["path"])
    if check_cancel:
        check_cancel()
    analysis = read_json(folder / "analysis_result.json")
    if not analysis or analysis.get("status") != "completed":
        raise ValueError("The recorded stage has no completed analysis.")
    if analysis.get("summary", {}).get("input_sha256") != expected_sha:
        raise ValueError("The stage belongs to a different dataset; evidence cannot be mixed.")
    return analysis


def _same_stage_design(saved, planned):
    return (saved.get("id") == planned.get("id")
            and fingerprint(saved.get("config")) == fingerprint(planned.get("config"))
            and saved.get("artifacts_path") == planned.get("artifacts_path")
            and saved.get("required") == planned.get("required"))


def _legacy_retained_plan(plan):
    """Recognize only the exact old nine-stage design, never an arbitrary skip."""
    stages = plan.get("stages", [])
    if [s.get("id") for s in stages] != [*RETAINED_STAGE_IDS, RETIRED_STAGE_ID]:
        raise ValueError("This action is only available for the saved nine-stage overnight plan ending in 0.1-second outputs.")
    expected = fixed_stages(plan["config"])
    if any(not _same_stage_design(a, b) for a, b in zip(stages[:-1], expected)):
        raise ValueError("The retained stage settings differ from the fixed overnight design.")
    retired_config = deepcopy(plan["config"])
    retired_config["models"] = ["xgboost"]
    retired_config["importance"]["enabled"] = False
    retired_config["features"].update(window_seconds=.1, stride_seconds=.1)
    retired = {"id": RETIRED_STAGE_ID, "config": retired_config, "required": False,
               "artifacts_path": "stages/" + RETIRED_STAGE_ID}
    if not _same_stage_design(stages[-1], retired):
        raise ValueError("The final stage is not the original optional 0.1-second output sensitivity.")
    return stages[:-1]


def valid_scope_amendment(result, plan):
    """Permit exactly the documented 0.1-second withdrawal in dependency checks.

    This is a structural check, not a substitute for verification of analysis
    artifacts. The report-only finalizer verifies those before publishing.
    """
    try:
        retained = _legacy_retained_plan(plan)
        amendment = result.get("scope_amendment", {})
        stages = result.get("stages", [])
        return (amendment.get("schema_version") == 1 and amendment.get("kind") == RETIREMENT_KIND
                and amendment.get("original_plan_id") == plan.get("plan_id")
                and result.get("plan_id") == plan.get("plan_id")
                and amendment.get("retired_stage_id") == RETIRED_STAGE_ID
                and amendment.get("retained_stage_ids") == list(RETAINED_STAGE_IDS)
                and amendment.get("retained_config_hashes") == {s["id"]: fingerprint(s["config"]) for s in retained}
                and amendment.get("analysis_refitted") is False
                and len(stages) == len(plan["stages"])
                and all(_same_stage_design(a, b) for a, b in zip(stages, plan["stages"]))
                and all(s.get("status") != "withdrawn" for s in stages[:-1])
                and stages[-1].get("status") == "withdrawn")
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def _retirement_context(directory):
    request = read_json(directory / "request.json", {})
    if request.get("kind") != "overnight":
        raise ValueError("Select a saved overnight run.")
    plan = request["plan"]
    retained = _legacy_retained_plan(plan)
    if fingerprint(request.get("config")) != fingerprint(plan.get("config")):
        raise ValueError("The saved request configuration differs from its frozen plan.")
    result = read_json(directory / "result.json", {})
    if (result.get("plan_id") != plan.get("plan_id")
            or len(result.get("stages", [])) != len(plan["stages"])
            or any(not _same_stage_design(a, b) for a, b in zip(result.get("stages", []), plan["stages"]))):
        raise ValueError("Saved stage settings differ from the frozen plan. Existing output has been preserved.")
    if result.get("scope_amendment") and not valid_scope_amendment(result, plan):
        raise ValueError("The recorded scope amendment is invalid; no stage can be omitted.")
    if result["stages"][-1].get("status") == "withdrawn" and not valid_scope_amendment(result, plan):
        raise ValueError("The final stage has no valid withdrawal record.")
    return request, result, retained


def ten_hz_retirement_info(directory):
    """Cheap UI preflight; the worker must still verify every checksum.

    Avoid hashing the source CSV or model artifacts during browser polling.
    Presence of a completion marker is eligibility for inspection, not evidence
    that its contents are trusted or that a numerical result is complete.
    """
    directory = Path(directory)
    info = {"available": False, "eligible": False, "already_withdrawn": False,
            "retired_stage_id": RETIRED_STAGE_ID, "retained_stage_ids": list(RETAINED_STAGE_IDS),
            "missing_stage_ids": [], "verification": "required_on_finalize"}
    try:
        request, result, retained = _retirement_context(directory)
        info["available"] = True
        info["already_withdrawn"] = valid_scope_amendment(result, request["plan"])
        missing = [stage["id"] for stage in retained if not all(
            (directory / "artifacts" / stage["artifacts_path"] / name).is_file()
            for name in ("analysis_result.json", "completion.json"))]
        info["missing_stage_ids"] = missing
        info["eligible"] = not missing
        info["reason"] = ("All eight retained analyses have completion records. Verify their evidence and finish reports without the withdrawn 0.1-second test."
            if not missing else "Report-only completion requires saved complete analyses for all eight retained stages. Missing: " + ", ".join(missing))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        info["reason"] = str(exc)
    return info


def finalize_without_10hz(directory):
    """Withdraw the old final sensitivity and finish reports without fitting.

    This report-only path accepts the original numerical source identity, but
    verifies the source, frozen design and every retained completion manifest.
    Pause/cancel requests are honored at file, report and bootstrap checkpoints.
    """
    directory = Path(directory).resolve()
    with run_lock(directory):
        try:
            return _finalize_without_10hz(directory)
        except PauseRequested as exc:
            status = "cancelled" if (directory / "cancel.requested").exists() else "paused"
            state = read_json(directory / "status.json", {})
            state.update(status=status, operation="finish_without_10hz", error=None,
                         updated_at=now(), finished_at=now())
            state["progress"] = {**state.get("progress", {}), "message": str(exc)}
            write_json(directory / "status.json", state)
            result = read_json(directory / "result.json", {})
            # A pause during initial verification must not amend unverified
            # evidence. After withdrawal, persist the incomplete package state.
            if result.get("scope_amendment"):
                result["status"] = status
                result["scope_amendment"].pop("completed_at", None)
                write_json(directory / "result.json", result)
                write_json(directory / "artifacts/overnight_report.json", result)
                write_json(directory / "artifacts/scope_amendment.json", result["scope_amendment"])
            print(str(exc), flush=True)
            return 2


def _finalize_without_10hz(directory):
    from .worker import publish_single
    from .revision_packet import generate_revision_packet, _verified
    request, result, retained = _retirement_context(directory)
    plan, out = request["plan"], directory / "artifacts"
    state = read_json(directory / "status.json", {})
    state.update(status="running", operation="finish_without_10hz", error=None, finished_at=None)
    last_progress_write, last_phase = 0., None

    def check_pause():
        if (directory / "cancel.requested").exists():
            raise PauseRequested("Report completion stopped at a safe checkpoint. Saved analyses are preserved; no model was refitted.")
        if (directory / "pause.requested").exists():
            raise PauseRequested("Report completion paused at a safe checkpoint. Resume the saved run to finish its reports; no model was refitted.")

    def progress(update):
        nonlocal last_progress_write, last_phase
        check_pause()
        phase = (update.get("stage"), update.get("scenario_id"))
        elapsed = time.monotonic()
        # Check requests on every callback, but avoid hundreds of status-file
        # replacements on a network drive when bootstrap batches are fast.
        boundary = update.get("completed", 0) == 0 or update.get("completed") == update.get("total")
        if phase != last_phase or boundary or elapsed - last_progress_write >= 1.:
            state.update(progress=update, updated_at=now())
            write_json(directory / "status.json", state)
            if phase != last_phase:
                print(update["message"], flush=True)
            last_phase, last_progress_write = phase, elapsed

    progress({"stage": "verifying", "message": "Checking the saved source CSV and frozen analysis settings.",
              "completed": 0, "total": len(retained)})
    if fingerprint(read_json(out / "overnight_plan.json", {})) != fingerprint(plan):
        raise ValueError("The saved original plan differs from the request; existing evidence has been preserved.")
    amendment = result.get("scope_amendment")
    if amendment and (amendment.get("original_request_sha256") != digest(directory / "request.json")
            or amendment.get("original_plan_sha256") != digest(out / "overnight_plan.json")):
        raise ValueError("The original request or plan changed after withdrawal; existing evidence has been preserved.")
    path = Path(request["dataset_path"])
    if not path.is_file() or digest(path) != plan["source"]["sha256"]:
        raise ValueError("The input CSV changed or is missing. Report-only recovery cannot mix different data.")
    analyses = {}
    # Verify everything before changing any saved evidence or report. Incomplete
    # or corrupted retained analyses are never silently fitted under new code.
    for index, stage in enumerate(retained):
        progress({"stage": "verifying", "scenario_id": stage["id"],
                  "message": f"Verifying saved analysis {index + 1} / {len(retained)}: {stage['label']}.",
                  "completed": index, "total": len(retained)})
        folder = out / stage["artifacts_path"]
        completion = read_json(folder / "completion.json", {})
        files = completion.get("files", [])
        if (not isinstance(files, list) or not files
                or "analysis_result.json" not in {item.get("path") for item in files if isinstance(item, dict)}):
            raise ValueError("No complete artifact manifest for retained stage " + stage["id"] + ". Restore its complete saved evidence; this action never refits models.")
        def file_progress(done, total, name):
            progress({"stage": "verifying", "scenario_id": stage["id"],
                      "message": f"Verifying saved analysis {index + 1} / {len(retained)}: {stage['label']}; artifact {done + 1} / {total}: {name}.",
                      "completed": index + done / max(1, total), "total": len(retained)})

        analysis = verify_stage(stage, folder, plan["source"]["sha256"],
                                check_cancel=check_pause, progress=file_progress)
        valid, reason = _verified({**stage, "status": "completed", "verified": True, "result": analysis})
        if not valid:
            raise ValueError("Retained stage " + stage["id"] + " is incomplete: " + reason)
        analyses[stage["id"]] = analysis
    if not result.get("scope_amendment"):
        result["scope_amendment"] = {"schema_version": 1, "kind": RETIREMENT_KIND,
            "authorized_at": now(), "reason": "Study-team decision to withdraw the 0.1-second output sensitivity.",
            "original_plan_id": plan["plan_id"], "original_request_sha256": digest(directory / "request.json"),
            "original_plan_sha256": digest(out / "overnight_plan.json"),
            "retired_stage_id": RETIRED_STAGE_ID, "retained_stage_ids": list(RETAINED_STAGE_IDS),
            "retained_config_hashes": {s["id"]: fingerprint(s["config"]) for s in retained},
            "previous_stage": deepcopy(result["stages"][-1]),
            "numerical_analysis_identity": deepcopy(plan["analysis_identity"]),
            "analysis_refitted": False}
    amendment = result["scope_amendment"]
    amendment.pop("completed_at", None)
    amendment["reporting_identity"] = analysis_identity()
    amendment["last_verification_at"] = now()
    result["stages"][-1].update(status="withdrawn", verified=False,
        withdrawal_reason=amendment["reason"], withdrawn_at=amendment["authorized_at"])
    for key in ("error", "publication_error", "integrity_failure", "result", "publication", "report_html"):
        result["stages"][-1].pop(key, None)
    result.update(status="running", sensor_comparisons=[])
    result.pop("error", None)
    result.pop("packet_error", None)

    def save():
        write_json(directory / "result.json", result)
        write_json(out / "overnight_report.json", result)
        write_json(out / "scope_amendment.json", amendment)
        state.update(updated_at=now(), core_completed=sum(s["required"] and s.get("status") == "completed" for s in result["stages"][:-1]),
                     core_total=sum(s["required"] for s in retained),
                     stages_completed=sum(s.get("status") == "completed" for s in result["stages"][:-1]),
                     stages_total=len(retained), stages_withdrawn=1)
        write_json(directory / "status.json", state)

    save()
    for index, stage in enumerate(result["stages"][:-1]):
        stage.update(result=analyses[stage["id"]], status="completed", verified=True, reused=True, error=None)
        stage.pop("integrity_failure", None)
        progress({"stage": "reporting", "scenario_id": stage["id"],
            "message": f"Checking retained report {index + 1} / {len(retained)}: {stage['label']}.",
            "completed": index, "total": len(retained)})
        folder = out / stage["artifacts_path"]
        report = stage.get("report_html")
        existing = (out / report).resolve() if isinstance(report, str) else None
        if (stage.get("publication_error") or not existing or not existing.is_relative_to(out.resolve())
                or not existing.is_file()):
            try:
                enriched = publish_single(deepcopy(stage["result"]), stage["config"], folder, request, request["metadata"])
                stage["report_html"] = stage["artifacts_path"] + "/" + enriched["publication"]["report_html"]
                stage["publication"] = enriched["publication"]
                stage.pop("publication_error", None)
            except Exception as exc:
                stage["publication_error"] = str(exc)
                traceback.print_exc()
        save()
    try:
        progress({"stage": "sensor_comparisons", "message": "Comparing saved predictions for the three sensor ablations; all model fitting is complete.",
                  "completed": 0, "total": 3})
        update_sensor_comparisons(result, out, progress=progress, check_cancel=check_pause)
        progress({"stage": "revision_packet", "message": "Writing the final revision brief, manuscript changes and evidence tables.",
                  "completed": 0, "total": 1})
        # Only the packet's in-memory snapshot has its final status here; the
        # saved run stays running until all publication work succeeds.
        result["status"] = "needs_attention" if any(s.get("publication_error") for s in result["stages"][:-1]) else "completed"
        result["revision_packet"] = generate_revision_packet(result, out)
        check_pause()
        result.pop("packet_error", None)
    except PauseRequested:
        raise
    except Exception as exc:
        result["packet_error"] = str(exc)
        traceback.print_exc()
    failed = any(s.get("publication_error") for s in result["stages"][:-1]) or result.get("packet_error")
    result["status"] = state["status"] = "needs_attention" if failed else "completed"
    state["finished_at"] = now()
    state["progress"] = {"stage": state["status"], "message": ("Retained reports need attention; no models were refitted."
        if failed else "Eight retained stages and reports complete; 0.1-second sensitivity withdrawn."),
        "completed": len(retained), "total": len(retained)}
    if not failed:
        amendment["completed_at"] = now()
    save()
    print(state["progress"]["message"], flush=True)
    return 2 if failed else 0


def update_sensor_comparisons(result, out, *, progress=None, check_cancel=None):
    """Use paired effects only when the exact held-out windows and labels match."""
    import pandas as pd
    from .metrics import paired_comparison
    by_id = {stage["id"]: stage for stage in result["stages"]}
    primary = by_id.get("primary", {})
    if primary.get("status") != "completed" or primary.get("verified") is not True:
        result["sensor_comparisons"] = []
        return
    recorded = result.setdefault("sensor_comparisons", [])
    present = {item["stage_id"] for item in recorded}
    identifiers = [key for key in ("no-magnetometer", "no-vedba", "axes-only") if key in by_id]
    baseline = None
    for index, identifier in enumerate(identifiers):
        if check_cancel:
            check_cancel()
        stage = by_id.get(identifier, {})
        if identifier in present or stage.get("status") != "completed" or stage.get("verified") is not True:
            continue
        if progress:
            progress({"stage": "sensor_comparisons", "scenario_id": identifier,
                      "message": f"Sensor comparison {index + 1} / {len(identifiers)}: {stage.get('label', identifier)}; loading saved predictions.",
                      "completed": index, "total": len(identifiers)})
        entry = {"stage_id": identifier, "baseline_id": "primary"}
        try:
            def observations(item):
                table = pd.read_csv(out / item["artifacts_path"] / "predictions_oof.csv",
                    dtype={"animal_id": str, "session_id": str, "label": str, "prediction": str}, keep_default_na=False,
                    usecols=["animal_id", "session_id", "raw_start_row", "raw_end_row", "label", "prediction", "model"])
                return table.loc[table["model"] == "xgboost"].copy()
            signatures = lambda item: [(f.get("fold"), f.get("train_row_hash"), f.get("test_row_hash")) for f in item["result"]["folds"]]
            if signatures(stage) != signatures(primary):
                raise ValueError("The raw training/test assignments differ; no paired sensor effect is reported.")
            if baseline is None:
                baseline = observations(primary)
            left = observations(stage)
            if left.empty or baseline.empty:
                raise ValueError("No completed XGBoost observations are available for both settings.")
            if check_cancel:
                check_cancel()

            def bootstrap_progress(done, total):
                if progress:
                    progress({"stage": "sensor_comparisons", "scenario_id": identifier,
                              "message": f"Sensor comparison {index + 1} / {len(identifiers)}: {stage.get('label', identifier)}; bootstrap {done} / {total}.",
                              "completed": index + done / max(1, total), "total": len(identifiers)})

            entry.update(status="completed", comparison=paired_comparison(left, baseline,
                identifier + " XGBoost", "primary XGBoost",
                repeats=int(stage["config"]["uncertainty"]["bootstrap_repeats"]),
                seed=int(stage["config"]["validation"]["seed"]),
                check_cancel=check_cancel, progress=bootstrap_progress if progress else None))
        except (ValueError, KeyError, OSError) as exc:
            entry.update(status="unavailable", error=str(exc))
        recorded.append(entry)
        # Save each completed comparison independently. A later pause never
        # removes already-published numerical or derived evidence.
        write_json(out / "sensor_comparisons.json", recorded)
        if progress:
            progress({"stage": "sensor_comparisons", "scenario_id": identifier,
                      "message": f"Sensor comparison {index + 1} / {len(identifiers)} saved: {stage.get('label', identifier)} ({entry['status']}).",
                      "completed": index + 1, "total": len(identifiers)})
    write_json(out / "sensor_comparisons.json", recorded)


def execute(directory, *, hours=None):
    """Run/resume the queue. Failure of one stage never hides later evidence."""
    from .engine import run_validation, ValidationCancelled
    from .worker import publish_single
    from .revision_packet import generate_revision_packet
    directory = Path(directory).resolve()
    request = read_json(directory / "request.json")
    if not request or request.get("kind") != "overnight":
        raise ValueError("Select a saved overnight run.")
    hours = checked_hours(request["hours"] if hours is None else hours)
    path = verify_request(request)
    with run_lock(directory):
        out = directory / "artifacts"
        state = read_json(directory / "status.json", {})
        result = read_json(directory / "result.json") or {"kind": "overnight", "status": "running",
            "plan_id": request["plan"]["plan_id"], "config": request["config"], "source": request["plan"]["source"],
            "assumptions": request["plan"]["assumptions"], "stages": deepcopy(request["plan"]["stages"]),
            "demo": request["demo"], "dataset": request["dataset"], "sessions": []}
        if result.get("plan_id") != request["plan"]["plan_id"]:
            raise ValueError("The saved queue does not match the frozen plan.")
        expected = request["plan"]["stages"]
        if ([s.get("id") for s in result["stages"]] != [s["id"] for s in expected]
                or any(fingerprint(a.get("config")) != fingerprint(b["config"])
                       or a.get("artifacts_path") != b["artifacts_path"]
                       or a.get("required") != b["required"]
                       for a, b in zip(result["stages"], expected))):
            raise ValueError("Saved stage settings differ from the frozen plan. Existing output has been preserved.")
        # Revalidate saved scientific evidence before it can appear in a new
        # packet. An integrity failure is a failed stage, never usable evidence.
        for stage in result["stages"]:
            if stage.get("status") == "completed" or stage.get("integrity_failure"):
                stage["verified"] = False
                try:
                    stage["result"] = verify_stage(stage, out / stage["artifacts_path"], request["plan"]["source"]["sha256"])
                    stage.update(status="completed", verified=True, reused=True, error=None)
                    stage.pop("integrity_failure", None)
                except (ValueError, OSError, KeyError) as exc:
                    stage.update(status="failed", integrity_failure=True, error=str(exc))
                    stage.pop("result", None)
        result["sensor_comparisons"] = []
        deadline = time.monotonic() + hours * 3600
        session = {"started_at": now(), "hours": hours, "resumed": bool(result["sessions"])}
        result["sessions"].append(session)
        result["status"] = "running"
        state.update(status="running", error=None, started_at=state.get("started_at") or now(), finished_at=None)

        def save(*, packet=False):
            if packet:
                try:
                    update_sensor_comparisons(result, out)
                    result["revision_packet"] = generate_revision_packet(result, out)
                    result.pop("packet_error", None)
                except Exception as exc:
                    result["packet_error"] = str(exc)
                    traceback.print_exc()
            write_json(directory / "result.json", result)
            write_json(out / "overnight_report.json", result)
            state.update(updated_at=now(), core_completed=sum(s["required"] and s["status"] == "completed" for s in result["stages"]),
                         core_total=sum(s["required"] for s in result["stages"]),
                         stages_completed=sum(s["status"] == "completed" for s in result["stages"]))
            write_json(directory / "status.json", state)

        def should_pause():
            return ((directory / "pause.requested").exists() or (directory / "cancel.requested").exists()
                    or time.monotonic() >= deadline)

        save(packet=True)
        try:
            for index, stage in enumerate(result["stages"]):
                folder = out / stage["artifacts_path"]
                if stage["status"] == "completed" and not stage.get("publication_error"):
                    continue
                if stage.get("integrity_failure"):
                    continue
                if should_pause():
                    raise PauseRequested("The requested pause or time budget was reached. Completed folds and reports are saved.")
                stage.update(status="running", verified=False, error=None, started_at=now())
                result.pop("error", None)
                state["progress"] = {"stage": stage["id"], "scenario_id": stage["id"], "message": stage["label"],
                                     "completed": index, "total": len(result["stages"])}
                save(packet=True)

                def progress(update):
                    # Engine emits features immediately before each new outer
                    # fold. Never abandon a completed fold because time elapsed.
                    if update.get("stage") == "features" and should_pause():
                        raise PauseRequested("Paused before the next outer fold; the previous completed folds can be reused.")
                    state["status"] = "pausing" if should_pause() else "running"
                    fraction = min(.99, max(0, float(update.get("completed", 0)) / max(1, float(update.get("total", 1)))))
                    state["progress"] = {**update, "scenario_id": stage["id"], "stage_label": stage["label"],
                                         "scenario_index": index + 1, "scenario_total": len(result["stages"]),
                                         "completed": index + fraction, "total": len(result["stages"]),
                                         "scenario_progress": update}
                    state["updated_at"] = now()
                    write_json(directory / "status.json", state)

                try:
                    recorded = read_json(folder / "analysis_result.json")
                    if recorded and (folder / "completion.json").is_file():
                        analysis = verify_stage(stage, folder, request["plan"]["source"]["sha256"])
                    else:
                        analysis = run_validation(path, stage["config"], folder, progress=progress,
                                                  resume=(folder / ".checkpoints").exists())
                        if (analysis.get("status") != "completed" or
                                analysis.get("summary", {}).get("input_sha256") != request["plan"]["source"]["sha256"]):
                            raise ValueError("The stage did not complete all requested folds and models.")
                        write_json(folder / "analysis_result.json", analysis)
                        write_json(folder / "completion.json", {"config_hash": fingerprint(stage["config"]),
                                                               "files": _stage_files(folder, analysis)})
                    # Reporting is independently retryable; never refit a
                    # completed analysis to repair a plot or a document.
                    stage["result"] = analysis
                    try:
                        enriched = publish_single(deepcopy(analysis), stage["config"], folder, request, request["metadata"])
                        stage["report_html"] = stage["artifacts_path"] + "/" + enriched["publication"]["report_html"]
                        stage["publication"] = enriched["publication"]
                        stage.pop("publication_error", None)
                    except Exception as exc:
                        stage["publication_error"] = str(exc)
                        traceback.print_exc()
                    stage.update(status="completed", verified=True, finished_at=now(), resume=analysis.get("resume"))
                except (PauseRequested, ValidationCancelled):
                    stage["status"] = "paused"
                    raise
                except Exception as exc:
                    stage.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=now())
                    traceback.print_exc()
                save(packet=True)
            result["status"] = "needs_attention" if any(s["status"] != "completed" or s.get("publication_error") for s in result["stages"]) else "completed"
            state["status"] = result["status"]
        except (PauseRequested, ValidationCancelled) as exc:
            result.update(status="paused", error=str(exc))
            state.update(status="paused", error=str(exc))
        except Exception as exc:
            result.update(status="needs_attention", error=str(exc))
            state.update(status="needs_attention", error=str(exc))
            traceback.print_exc()
        session["finished_at"] = now()
        state["finished_at"] = now()
        save(packet=True)
        if result.get("packet_error") and state["status"] == "completed":
            result["status"] = state["status"] = "needs_attention"
            save()
        return 0 if state["status"] == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the fixed manuscript-revision queue, saving every completed fold.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", type=Path, help="The combined study CSV (no feature/model options needed)")
    group.add_argument("--resume", type=Path, help="Existing overnight output directory")
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--hours", type=float, default=DEFAULT_HOURS, help="Soft elapsed-time budget; pause before the next fold (default: 12)")
    parser.add_argument("--plan-only", action="store_true", help="Check the primary design and show the frozen queue without fitting")
    parser.add_argument("--demo", action="store_true", help="Mark synthetic inputs and every result as demonstration data")
    args = parser.parse_args(argv)
    try:
        checked_hours(args.hours)
        if args.resume:
            if args.output or args.plan_only or args.demo:
                parser.error("Resume keeps the saved plan, data and output directory. Only --hours may change.")
            directory = args.resume.resolve()
            request = read_json(directory / "request.json")
            if not request or request.get("kind") != "overnight":
                parser.error("--resume must point to a saved overnight run.")
            verify_request(request)
            # Verify the lock before clearing a current worker's pause request.
            with run_lock(directory):
                (directory / "pause.requested").unlink(missing_ok=True)
                (directory / "cancel.requested").unlink(missing_ok=True)
        else:
            if not args.output:
                parser.error("--output is required for a new queue.")
            if not args.data.is_file():
                parser.error("The input CSV does not exist.")
            directory = args.output.resolve()
            if directory.exists() and any(directory.iterdir()):
                parser.error("That output directory contains files. Use --resume or a new directory.")
            plan = build_plan(args.data)
            if args.plan_only:
                print(json.dumps(plan, indent=2))
                return 0 if plan["ok"] else 2
            initialize_run(directory, args.data, {"demo": args.demo}, plan, hours=args.hours)
        code = execute(directory, hours=args.hours)
        state = read_json(directory / "status.json", {})
        print("Overnight status:", state.get("status"))
        print("Read first:", directory / "artifacts" / "revision" / "README_FIRST.md")
        if state.get("error"):
            print(state["error"], file=sys.stderr)
        return code
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
