"""Seal complete, interrupted CV exports without restarting numerical work.

This is deliberately independent of numerical resume. A version upgrade may
rebuild reports from an older run, but must never fit its remaining folds.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .overnight import fingerprint, run_lock
from .runtime import now, read_json, write_json
from .workbench import (_frozen_stage_design, _phase_inventory, _verify_analysis,
                        initial_controls, verify_phase, verify_request)


def recovery_candidates(directory, result):
    """Cheap UI hints only. Every file and checkpoint is checked on request."""
    candidates = []
    for stage in (result or {}).get("stages", []):
        record = stage["cv"]
        if record.get("integrity_failure") or (not record.get("publication_error") and
                record["status"] not in {"failed", "running", "interrupted", "paused"}):
            continue
        folder = Path(directory) / "artifacts" / record["artifacts_path"]
        if (folder / ".checkpoints/run.json").is_file() and (folder / "analysis_result.json").is_file():
            candidates.append(stage["id"])
    return candidates


def _check_saved_cv(folder, stage, plan, analysis):
    """Bind the export to its original software, resolved config and fold files."""
    import pandas as pd
    from .engine import _load_fold_checkpoint

    _verify_analysis(analysis, stage, plan, "cv")
    identity = read_json(folder / ".checkpoints/run.json", {})
    original = plan["analysis_identity"]
    software = identity["software"]
    resolved = read_json(folder / "config.json")
    # The importer fills unmapped columns from the CSV header.
    config = deepcopy(stage["config"])
    for key, value in resolved["columns"].items():
        if not config["columns"].get(key):
            config["columns"][key] = value
    payload = {key: value for key, value in identity.items() if key != "fingerprint"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if (hashlib.sha256(encoded.encode()).hexdigest() != identity["fingerprint"] or
            identity["fingerprint"] != analysis["resume"]["identity_fingerprint"] or
            identity["input_sha256"] != plan["source"]["sha256"] or
            identity["config"] != resolved or config != resolved or
            software["python"] != original["python"] or software["packages"] != original["packages"] or
            not software["files"] or any(original["source"].get(name) != sha for name, sha in software["files"].items())):
        raise ValueError("Saved CV checkpoints do not match the original numerical plan.")
    if (analysis["metrics"] != read_json(folder / "metrics_summary.json") or
            analysis["folds"] != read_json(folder / "split_summary.json") or
            set(analysis["metrics"]) != set(config["models"])):
        raise ValueError("The numerical report disagrees with its saved metrics or folds.")
    # Check CSV and model hashes without ever deserializing a model. Verify the
    # pooled target identities and decisions exactly. Probability formatting
    # can vary after concatenating resumed and newly computed folds.
    keys = ["model", "fold", "animal_id", "session_id", "raw_start_row", "raw_end_row",
            "window_start_ns", "window_end_ns", "label", "prediction"]
    predictions = {name: [] for name in config["models"]}
    for summary in analysis["folds"]:
        state = _load_fold_checkpoint(folder, identity, summary["fold"], config["models"], summary)
        if not state or state["summary"] != summary:
            raise ValueError(f"Missing or inconsistent fold {summary['fold']} checkpoint.")
        for name, table in state["predictions"].items():
            predictions[name].append(table[keys])
    expected = pd.concat([table for rows in predictions.values() for table in rows], ignore_index=True)
    recorded = pd.read_csv(folder / "predictions_oof.csv", usecols=keys, keep_default_na=False,
                           dtype={"animal_id": str, "session_id": str, "label": str, "prediction": str})
    if not expected.equals(recorded[keys]):
        raise ValueError("The pooled predictions differ from the verified fold predictions.")


def recover_completed_cv(directory, identifier):
    """Recover one fully exported phase, preserving other phases and all raw evidence."""
    from .workbench_reports import write_phase_report, write_workbench_report
    from .worker import publish_single

    directory = Path(directory).resolve()
    with run_lock(directory):
        status = read_json(directory / "status.json", {})
        if status.get("status") in {"queued", "running", "pausing", "cancelling"}:
            raise ValueError("Pause this queue and wait for the worker to stop before recovering reports.")
        request = read_json(directory / "request.json", {})
        result = read_json(directory / "result.json", {})
        if request.get("kind") != "workbench" or identifier not in recovery_candidates(directory, result):
            raise ValueError("Choose an unfinished CV stage with a complete numerical export.")
        plan = request["plan"]
        verify_request(directory, request, reports_only=True)
        if (result["plan_id"] != plan["plan_id"] or
                plan["plan_id"] != fingerprint({k: v for k, v in plan.items() if k != "plan_id"}) or
                [_frozen_stage_design(s) for s in result["stages"]] != [_frozen_stage_design(s) for s in plan["stages"]]):
            raise ValueError("The saved design differs from the frozen plan.")
        stage = next(s for s in result["stages"] if s["id"] == identifier)
        record = stage["cv"]
        out = directory / "artifacts"
        folder = (out / record["artifacts_path"]).resolve()
        if not folder.is_relative_to(out.resolve()):
            raise ValueError("Invalid CV output path.")
        with run_lock(folder):
            completion = folder / "completion.json"
            analysis = (verify_phase(stage, folder, plan, "cv") if completion.exists()
                        else read_json(folder / "analysis_result.json", {}))
            _check_saved_cv(folder, stage, plan, analysis)
            if not completion.exists():
                inventory = _phase_inventory(stage, folder, "cv", analysis)
                write_json(completion, {"phase": "cv", "config_hash": fingerprint(stage["config"]),
                                        "files": inventory, "recovered_at": now()})
            rendered = write_phase_report({**analysis, "experiment_label": stage["label"]}, stage["config"],
                                          folder, "cv", demo=request["demo"])
            record.update(status="completed", verified=True, result=analysis, completed_folds=len(analysis["folds"]),
                          recovery={"recovered_at": now(), "previous_error": record.pop("error", None), "new_fits": 0},
                          report_html=record["artifacts_path"] + "/" + rendered["report_html"])
            try:
                enriched = publish_single(deepcopy(analysis), stage["config"], folder, request, request["metadata"])
                record["publication_report_html"] = record["artifacts_path"] + "/" + enriched["publication"]["report_html"]
                record.pop("publication_error", None)
            except Exception as exc:
                # The numerical export remains valid if a publication figure fails.
                record["publication_error"] = str(exc)
        phases = [s[p] for s in result["stages"] for p in ("screening", "cv")]
        final = ("needs_attention" if any(p["status"] == "failed" or p.get("publication_error") for p in phases)
                 else "completed" if all(p["status"] in {"completed", "skipped", "screen_only"} for p in phases) else "paused")
        result.update(status=final, error=None, controls=read_json(directory / "controls.json", initial_controls(plan)))
        result["workbench_packet"] = write_workbench_report(result, out)
        result.pop("packet_error", None)
        status.update(status=final, error=None, updated_at=now(), cv_completed=sum(s["cv"]["status"] == "completed" for s in result["stages"]),
                      progress={"stage": final, "message": f"Recovered {stage['label']} from verified CV files. No refitting."})
        write_json(out / "workbench_result.json", result)
        write_json(directory / "result.json", result)
        write_json(directory / "status.json", status)
