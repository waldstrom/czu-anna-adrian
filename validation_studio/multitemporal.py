"""An independent, matched temporal-context sensitivity after an overnight run.

The original overnight plan and its scientific results are never rewritten.
Both child analyses are fitted afresh with the same current implementation.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import html
import json
from pathlib import Path
import shutil
import time
import traceback

from .runtime import digest, now, read_json, write_json
from .overnight import (DEFAULT_HOURS, PauseRequested, _stage_files, analysis_identity as overnight_identity,
                        automatic_threads, fingerprint, run_lock, verify_stage)

PROTOCOL_VERSION = "additional-temporal-context-v1"
KIND = "multitemporal"
STUDY_CLASSES = {"Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"}


def analysis_identity():
    identity = overnight_identity()
    identity["protocol"] = PROTOCOL_VERSION
    folder = Path(__file__).parent
    for name in ("multitemporal.py", "multitemporal_features.py", "__init__.py"):
        if not (folder / name).is_file():
            raise ValueError("The temporal-context installation is incomplete: " + name)
        identity["source"][name] = digest(folder / name)
    return identity


def _parent_record(directory):
    directory = Path(directory)
    request = read_json(directory / "request.json", {})
    if request.get("kind") != "overnight" or not request.get("plan", {}).get("plan_id"):
        raise ValueError("Select a saved overnight revision before adding the temporal-context test.")
    plan = request["plan"]
    source_hash = plan.get("source", {}).get("sha256")
    if not source_hash or request.get("dataset", {}).get("sha256") != source_hash:
        raise ValueError("The selected overnight run has inconsistent input provenance.")
    return request, {"run_id": directory.name, "plan_id": plan["plan_id"],
        "plan_sha256": fingerprint(plan), "input_sha256": source_hash,
        "stage_ids": [stage["id"] for stage in plan["stages"]],
        "analysis_identity": deepcopy(plan.get("analysis_identity")),
        "note": "Parent source versions are provenance, not a requirement to match the current child implementation."}


def build_plan(parent_directory):
    request, parent = _parent_record(parent_directory)
    config = deepcopy(request["config"])
    if config.get("timestamp_policy") != "uniform_within_second":
        raise ValueError("This additional test currently supports the study's reconstructed whole-second timestamps. The selected run uses a different time interpretation.")
    if config.get("expected_animals") != 7:
        raise ValueError("The fixed additional test requires the seven study animals.")
    recorded_classes = request["plan"].get("audit_summary", {}).get("modelled_classes")
    if set(recorded_classes or []) != STUDY_CLASSES:
        raise ValueError("The selected overnight audit must contain the seven study behaviors: Foraging, Resting, Running, Sleeping, Trotting, Vigilance and Walking. This fixed additional test does not merge or replace classes.")
    config["other_policy"] = "exclude"
    config["models"] = ["xgboost"]
    config["features"].update(window_seconds=1., stride_seconds=1., target_hz=config["sampling_hz"],
        feature_set="combined", include_magnetometer=True, include_vedba=True, include_pose=False,
        transition_policy="drop", smoothing_samples=5, smoothing_polyorder=2,
        static_window_seconds=2., multitemporal="off")
    config["validation"].update(strategy="leave_one_animal_out", n_splits=7, inner_splits=3,
                                block_seconds=15., gap_seconds=3., seed=42)
    config["tuning"].update(trials=20, metric="macro_f1", threads=automatic_threads())
    config["importance"]["enabled"] = False
    config["uncertainty"]["bootstrap_repeats"] = 1000
    config["deployment"]["fit_final"] = False
    stages = []
    for stage_id, label, mode in [("local-1s", "Local 1-second reference", "off"),
                                   ("context-1s", "1-second output with temporal context", "context_v1")]:
        stage_config = deepcopy(config)
        stage_config["features"]["multitemporal"] = mode
        stages.append({"id": stage_id, "label": label, "config": stage_config,
                       "status": "pending", "artifacts_path": "stages/" + stage_id})
    plan = {"kind": KIND, "protocol": PROTOCOL_VERSION, "parent": parent,
        "source": deepcopy(request["plan"]["source"]), "config": config, "stages": stages,
        "analysis_identity": analysis_identity(), "workload": {"stages": 2, "outer_folds": 7,
            "inner_folds": 3, "trials": 20, "model_fits": 854, "hours_per_session": DEFAULT_HOURS},
        "assumptions": [
            "This is an exploratory sensitivity motivated by already-viewed results, not independent confirmation or a replacement primary analysis.",
            "Seven behavior classes, seven held-out animals, three inner group folds and 20 macro-F1 tuning trials remain fixed. No neural network or automatic winner selection is introduced.",
            "Both stages are fitted afresh with identical current code, data, raw splits and seeds. The reference has 49 local features; the context stage has the same 49 plus 55 fixed summaries at 3, 10 and 30 seconds.",
            "Predictions retain 1-second output. Center eligibility is matched. Context is centered, offline, and clipped at continuous-signal and partition boundaries; context may span behavior changes without using their labels.",
            "Whole-second time reconstruction remains an assumption. Context duration and clipping are audited; these are not measured physical acquisition-rate experiments.",
            "Every result is retained, including deterioration. Paired differences are reported only for exactly matching held-out center windows, labels and raw folds.",
            "Bootstrap intervals resample seven animals' fixed predictions without refitting; they are conditional and do not establish population-wide transfer.",
            "The child waits until every stage of the selected overnight run has completed. Pauses, failures and unfinished reports keep it waiting. A 12-hour soft budget pauses before the next outer fold."]}
    plan["plan_id"] = fingerprint(plan)
    return plan


def initialize_run(directory, parent_directory, *, plan=None):
    directory = Path(directory)
    request, _ = _parent_record(parent_directory)
    plan = plan or build_plan(parent_directory)
    path = Path(request["dataset_path"]).resolve()
    if not path.is_file() or digest(path) != plan["source"]["sha256"]:
        raise ValueError("The selected overnight input CSV changed or is missing.")
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("The additional-test directory already contains files.")
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "artifacts"
    out.mkdir()
    child = {"kind": KIND, "parent_run_id": plan["parent"]["run_id"],
        "dataset_path": str(path), "dataset": deepcopy(request["dataset"]),
        "demo": bool(request.get("demo")), "config": plan["config"], "plan": plan,
        "metadata": deepcopy(request.get("metadata", {})), "hours": DEFAULT_HOURS}
    state = {"id": directory.name, "kind": KIND, "parent_run_id": child["parent_run_id"],
        "dataset_id": child["dataset"]["id"], "filename": child["dataset"]["filename"],
        "demo": child["demo"], "status": "waiting", "operation": KIND,
        "created_at": now(), "updated_at": now(), "plan_id": plan["plan_id"],
        "progress": {"stage": "waiting", "message": "Waiting for every stage of the selected overnight revision to finish.",
                     "completed": 0, "total": 2}}
    write_json(directory / "request.json", child)
    write_json(directory / "status.json", state)
    write_json(out / "multitemporal_plan.json", plan)
    write_json(out / "dataset_provenance.json", child["dataset"])
    write_json(out / "parent_lineage.json", plan["parent"])
    return state


def dependency_state(directory, request=None):
    directory = Path(directory)
    request = request or read_json(directory / "request.json", {})
    parent = request.get("plan", {}).get("parent", {})
    identifier = request.get("parent_run_id")
    if not isinstance(identifier, str) or len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier):
        return {"ready": False, "status": "blocked", "message": "The saved parent run identifier is invalid."}
    parent_directory = directory.parent / identifier
    try:
        parent_request, current = _parent_record(parent_directory)
        if any(current.get(key) != parent.get(key) for key in ("run_id", "plan_id", "plan_sha256", "input_sha256", "stage_ids")):
            raise ValueError("The selected parent plan or dataset identity changed. The additional test remains blocked.")
    except (OSError, ValueError, KeyError) as exc:
        return {"ready": False, "status": "blocked", "message": str(exc)}
    state = read_json(parent_directory / "status.json", {})
    result = read_json(parent_directory / "result.json", {})
    stages = result.get("stages", [])
    all_completed = all(s.get("status") == "completed" and not s.get("publication_error") for s in stages)
    # Only the recorded withdrawal of the old final 0.1-second output test may
    # satisfy a dependency without a completed evaluation. Generic skipped or
    # failed stages must continue to block the child.
    if any(s.get("status") == "withdrawn" for s in stages):
        from .overnight import valid_scope_amendment, RETIRED_STAGE_ID
        all_completed = (valid_scope_amendment(result, parent_request["plan"])
            and bool(result.get("revision_packet"))
            and bool(result.get("scope_amendment", {}).get("completed_at"))
            and all(s.get("status") == "completed" and s.get("verified") is True
                    and not s.get("publication_error") and bool(s.get("report_html"))
                    for s in stages if s.get("id") != RETIRED_STAGE_ID))
    complete = (state.get("status") == "completed" and result.get("status") == "completed"
        and result.get("plan_id") == parent["plan_id"]
        and [s.get("id") for s in stages] == parent["stage_ids"]
        and all_completed and not result.get("packet_error") and bool(parent["stage_ids"]))
    return {"ready": complete, "status": "queued" if complete else "waiting",
        "parent_status": state.get("status", "unavailable"),
        "message": ("The complete overnight revision is saved; waiting for the worker lane." if complete else
                    "Waiting for every requested overnight stage and its reports. Resume or finish the selected overnight run without its withdrawn 0.1-second test if needed.")}


def verify_request(directory, request=None, *, require_parent=False):
    directory = Path(directory)
    request = request or read_json(directory / "request.json", {})
    if request.get("kind") != KIND:
        raise ValueError("Select a saved additional temporal-context test.")
    plan = deepcopy(request["plan"])
    plan_id = plan.pop("plan_id", None)
    if fingerprint(plan) != plan_id or fingerprint(request.get("config")) != fingerprint(plan["config"]):
        raise ValueError("The saved additional-test plan changed; existing evidence was preserved.")
    if analysis_identity() != plan["analysis_identity"]:
        raise ValueError("Additional-test code or numerical software changed. Its verified checkpoints require the recorded environment; preserve these results and use a fresh comparison after an update.")
    path = Path(request["dataset_path"])
    if not path.is_file() or digest(path) != plan["source"]["sha256"]:
        raise ValueError("The input CSV changed or is missing. The additional test cannot use different data.")
    dependency = dependency_state(directory, request)
    if dependency["status"] == "blocked" or require_parent and not dependency["ready"]:
        raise ValueError(dependency["message"])
    return path


def _csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compare_stages(result, out):
    """Fail closed if even one held-out center, label or raw fold differs."""
    import pandas as pd
    from .metrics import paired_comparison
    stages = result["stages"]
    if not all(s.get("status") == "completed" and s.get("verified") for s in stages):
        return {"status": "pending", "reason": "Both verified stages must complete before the matched comparison."}
    tables = []
    signatures = []
    for stage in stages:
        table = pd.read_csv(Path(out) / stage["artifacts_path"] / "predictions_oof.csv",
            dtype={"animal_id": str, "session_id": str, "label": str, "prediction": str}, keep_default_na=False)
        table = table.loc[table["model"] == "xgboost"].copy()
        keys = ["fold", "animal_id", "session_id", "raw_start_row", "raw_end_row"]
        required = keys + ["label", "window_start_ns", "window_end_ns"]
        if not all(k in table for k in required) or table.empty or table.duplicated(keys).any():
            raise ValueError("Held-out predictions lack unique complete center-window identities.")
        tables.append(table.sort_values(keys).reset_index(drop=True))
        folds = stage["result"].get("folds", [])
        if not folds or any(not f.get("train_row_hash") or not f.get("test_row_hash") for f in folds):
            raise ValueError("Raw-fold fingerprints are missing; matching cannot be verified.")
        signatures.append([(f["fold"], f["train_row_hash"], f["test_row_hash"]) for f in folds])
    if signatures[0] != signatures[1] or not tables[0][required].equals(tables[1][required]):
        raise ValueError("Raw folds, center windows or labels differ. No paired temporal-context effect is reported.")
    comparison = paired_comparison(tables[1], tables[0], "Temporal-context XGBoost", "Local 1-second XGBoost",
        repeats=int(stages[0]["config"]["uncertainty"]["bootstrap_repeats"]),
        seed=int(stages[0]["config"]["validation"]["seed"]))
    return {"status": "completed", "matched_windows": len(tables[0]),
        "matched_animals": int(tables[0]["animal_id"].nunique()), "matched_output_seconds": len(tables[0]),
        "identity_columns": required, "raw_fold_fingerprints": signatures[0],
        "center_identity_sha256": fingerprint(tables[0][required].astype(str).to_dict("records")),
        "comparison": comparison}


def write_packet(result, out):
    out = Path(out)
    folder = out / "temporal_context"
    folder.mkdir(exist_ok=True)
    docs = Path(__file__).resolve().parent.parent / "docs"
    document_files = {}
    for source_name, target_name, key in (("multitemporal-features.md", "methods.md", "methods_md"),
            ("multitemporal-feature-definitions.csv", "feature_definitions.csv", "feature_definitions_csv")):
        source = docs / source_name
        if source.is_file():
            shutil.copyfile(source, folder / target_name)
            document_files[key] = "temporal_context/" + target_name
    overall, animals, classes = [], [], []
    for stage in result["stages"]:
        if stage.get("status") != "completed" or not stage.get("verified"):
            continue
        metrics = stage["result"].get("metrics", {}).get("xgboost", {})
        pooled = metrics.get("pooled", {})
        overall.append({"stage": stage["id"], "label": stage["label"], "model": "xgboost",
                        **{k: pooled.get(k) for k in ("n_windows", "accuracy", "macro_f1", "mcc", "kappa")}})
        animals.extend({"stage": stage["id"], **row} for row in metrics.get("per_animal", []))
        classes.extend({"stage": stage["id"], **row} for row in pooled.get("per_class", []))
    _csv(folder / "overall.csv", overall, ["stage", "label", "model", "n_windows", "accuracy", "macro_f1", "mcc", "kappa"])
    _csv(folder / "per_animal.csv", animals, ["stage", "animal_id", "n_windows", "accuracy", "macro_f1", "mcc", "kappa"])
    _csv(folder / "per_class.csv", classes, ["stage", "label", "support", "predicted_support", "true_positives", "precision", "recall", "f1"])
    coverage = []
    context_stage = next(s for s in result["stages"] if s["id"] == "context-1s")
    if context_stage.get("status") == "completed" and context_stage.get("verified"):
        import pandas as pd
        predictions = pd.read_csv(out / context_stage["artifacts_path"] / "predictions_oof.csv",
            dtype={"animal_id": str, "label": str}, keep_default_na=False)
        predictions = predictions.loc[predictions["model"] == "xgboost"]
        for (animal, label), group in predictions.groupby(["animal_id", "label"], sort=True):
            for width in (3, 10, 30):
                column = f"context_{width}s_seconds"
                if column not in group:
                    continue
                values = pd.to_numeric(group[column], errors="raise")
                coverage.append({"animal_id": animal, "label": label, "requested_context_seconds": width,
                    "n_windows": len(values), "mean_context_seconds": float(values.mean()),
                    "min_context_seconds": float(values.min()), "max_context_seconds": float(values.max()),
                    "clipped_windows": int((values < width-1e-8).sum()),
                    "clipped_fraction": float((values < width-1e-8).mean())})
    _csv(folder / "context_coverage.csv", coverage, ["animal_id", "label", "requested_context_seconds", "n_windows",
        "mean_context_seconds", "min_context_seconds", "max_context_seconds", "clipped_windows", "clipped_fraction"])
    try:
        matching = compare_stages(result, out)
    except (ValueError, KeyError, OSError) as exc:
        matching = {"status": "unavailable", "reason": str(exc)}
    result["matching"] = matching
    write_json(folder / "matching.json", {k: v for k, v in matching.items() if k != "comparison"})
    write_json(folder / "paired_comparison.json", matching.get("comparison") or {"status": matching["status"], "reason": matching.get("reason")})
    completed = all(s.get("status") == "completed" and s.get("verified") for s in result["stages"])
    note = (("Both analysis stages are complete and verified. " if completed else
             "Partial report: the following describes the frozen protocol, not a completed two-model comparison. ") +
            "Exploratory additional sensitivity motivated by viewed results. The protocol fits both models afresh with the same current code, retaining seven behavior classes and one-second output. "
            "The context model adds 55 fixed sensor summaries over centered 3-, 10- and 30-second intervals to 49 local features. "
            "Context is offline and clipped at recording and partition boundaries. The fixed tuning budget is 20 trials with three inner animal folds within seven outer animal folds. "
            "The original overnight primary result remains unchanged. This comparison does not establish a newly selected confirmatory winner.")
    paragraphs = ["# Additional temporal-context sensitivity", "", note, ""]
    for row in overall:
        if row["accuracy"] is not None and row["macro_f1"] is not None:
            paragraphs.append(f"{row['label']}: accuracy {100 * row['accuracy']:.2f}%; macro-F1 {row['macro_f1']:.4f}; {row['n_windows']} evaluated windows.")
    if matching["status"] == "completed":
        diff = matching["comparison"]["pooled_difference"]
        paragraphs += ["", f"Exact held-out matching verified for {matching['matched_windows']} windows from {matching['matched_animals']} animals. "
            f"Context minus local reference: accuracy {100 * diff['accuracy']:+.2f} percentage points; macro-F1 {diff['macro_f1']:+.4f}.",
            "Conditional animal-bootstrap intervals are provided in paired_comparison.json. They resample fixed predictions without model refitting; seven animals limit inference."]
    else:
        paragraphs += ["", "Matched comparison " + matching["status"] + ": " + matching.get("reason", "Waiting for both stages.")]
    (folder / "manuscript_draft.md").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    escaped = html.escape
    rows = "".join("<tr>" + "".join("<td>" + escaped(str(value)) + "</td>" for value in
        (r["label"], r["n_windows"], f"{100*r['accuracy']:.2f}%" if r["accuracy"] is not None else "Unavailable",
         f"{r['macro_f1']:.4f}" if r["macro_f1"] is not None else "Unavailable")) + "</tr>" for r in overall)
    stage_links = "".join(f'<li>{escaped(s["label"])}: {escaped(s["status"])}' +
        (f' · <a href="../{escaped(s["report_html"], quote=True)}">Full stage report</a>' if s.get("report_html") else "") +
        (" · " + escaped(s.get("error") or s.get("publication_error") or "") if s.get("error") or s.get("publication_error") else "") + "</li>" for s in result["stages"])
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Additional temporal-context test</title>'
        '<style>body{font:16px/1.6 system-ui;max-width:1000px;margin:40px auto;padding:0 24px;color:#183a36}h1{line-height:1.2}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ccc;text-align:left}.note{background:#edf4f1;padding:18px}a{color:#126b57}</style>'
        '<h1>Additional temporal-context test</h1>' + ('<p class="note"><strong>SYNTHETIC DEMONSTRATION — NOT STUDY EVIDENCE</strong></p>' if result.get("demo") else "") +
        '<p class="note">' + escaped(note) + '</p><p>Status: <strong>' + escaped(result["status"]) + '</strong></p>' +
        '<h2>Both results</h2><table><thead><tr><th>Analysis</th><th>Test windows</th><th>Accuracy</th><th>Macro-F1</th></tr></thead><tbody>' + rows + '</tbody></table>' +
        '<p>Macro-F1 gives equal weight to each behavior class. Inspect rare behaviors and each animal before interpreting an overall change.</p>' +
        '<h2>Matching and coverage</h2>' + ''.join('<p>' + escaped(p) + '</p>' for p in paragraphs[5:]) +
        '<h2>Completed evidence and diagnostics</h2><ul>' + stage_links + '</ul>' +
        '<p>Stage exports include feature specifications, context support and clipping diagnostics, split manifests, predictions, and software/data fingerprints.</p>' +
        '<p><a href="overall.csv">Overall CSV</a> · <a href="per_animal.csv">Per-animal CSV</a> · <a href="per_class.csv">Per-class CSV</a> · <a href="context_coverage.csv">Context coverage by animal and behavior</a> · <a href="matching.json">Matching audit</a> · <a href="paired_comparison.json">Paired effects and intervals</a> · <a href="manuscript_draft.md">Methods/results draft</a></p>' +
        ('<p><a href="methods.md">Detailed method specification</a> · <a href="feature_definitions.csv">Feature definitions</a></p>' if len(document_files)==2 else '') +
        '<h2>Scope</h2><ul>' + ''.join('<li>' + escaped(a) + '</li>' for a in result["assumptions"]) + '</ul></html>')
    (folder / "index.html").write_text(page, encoding="utf-8")
    return {"report_html": "temporal_context/index.html", "summary_csv": "temporal_context/overall.csv",
        "per_animal_csv": "temporal_context/per_animal.csv", "per_class_csv": "temporal_context/per_class.csv",
        "coverage_csv": "temporal_context/context_coverage.csv",
        "matching_json": "temporal_context/matching.json", "comparison_json": "temporal_context/paired_comparison.json",
        "manuscript_md": "temporal_context/manuscript_draft.md", **document_files}


def execute(directory):
    from .engine import run_validation, ValidationCancelled
    from .worker import publish_single
    directory = Path(directory).resolve()
    request = read_json(directory / "request.json", {})
    path = verify_request(directory, request, require_parent=True)
    with run_lock(directory):
        state = read_json(directory / "status.json", {})
        out = directory / "artifacts"
        result = read_json(directory / "result.json") or {"kind": KIND, "status": "running",
            "plan_id": request["plan"]["plan_id"], "parent_run_id": request["parent_run_id"],
            "source": request["plan"]["source"], "config": request["config"], "demo": request["demo"],
            "assumptions": request["plan"]["assumptions"], "stages": deepcopy(request["plan"]["stages"]), "sessions": []}
        expected = request["plan"]["stages"]
        if (result.get("plan_id") != request["plan"]["plan_id"] or
            [(s.get("id"), fingerprint(s.get("config")), s.get("artifacts_path")) for s in result["stages"]] !=
            [(s["id"], fingerprint(s["config"]), s["artifacts_path"]) for s in expected]):
            raise ValueError("Saved additional-test stages differ from the frozen plan.")
        for stage in result["stages"]:
            if stage.get("status") == "completed" or stage.get("integrity_failure"):
                try:
                    stage["result"] = verify_stage(stage, out / stage["artifacts_path"], request["plan"]["source"]["sha256"])
                    stage.update(status="completed", verified=True, reused=True, error=None)
                    stage.pop("integrity_failure", None)
                except (ValueError, KeyError, OSError) as exc:
                    stage.update(status="failed", verified=False, integrity_failure=True, error=str(exc))
                    stage.pop("result", None)
        deadline = time.monotonic() + DEFAULT_HOURS * 3600
        result["sessions"].append({"started_at": now(), "hours": DEFAULT_HOURS})
        result["status"] = "running"
        state.update(status="running", error=None, finished_at=None, started_at=state.get("started_at") or now())
        parent_dir = directory.parent / request["parent_run_id"]
        write_json(out / "parent_completion.json", {"parent": request["plan"]["parent"], "verified_at": now(),
            "result_sha256": digest(parent_dir / "result.json"), "status_sha256": digest(parent_dir / "status.json")})

        def save(packet=False):
            if packet:
                try:
                    result["temporal_packet"] = write_packet(result, out)
                    result.pop("packet_error", None)
                except Exception as exc:
                    result["packet_error"] = str(exc)
                    traceback.print_exc()
            write_json(directory / "result.json", result)
            write_json(out / "multitemporal_report.json", result)
            state.update(updated_at=now(), stages_completed=sum(s["status"] == "completed" for s in result["stages"]))
            write_json(directory / "status.json", state)

        def should_pause():
            return (directory / "pause.requested").exists() or time.monotonic() >= deadline

        def cancelled():
            return (directory / "cancel.requested").exists()

        save(packet=True)
        try:
            for index, stage in enumerate(result["stages"]):
                if stage.get("integrity_failure") or stage["status"] == "completed" and not stage.get("publication_error"):
                    continue
                if cancelled():
                    raise ValidationCancelled("Additional test stopped; saved folds remain available.")
                if should_pause():
                    raise PauseRequested("Additional test paused before its next fold; saved folds remain available.")
                folder = out / stage["artifacts_path"]
                stage.update(status="running", verified=False, error=None)
                state["progress"] = {"stage": stage["id"], "message": stage["label"], "completed": index, "total": 2}
                save(packet=True)

                def progress(update):
                    if update.get("stage") == "features" and should_pause():
                        raise PauseRequested("Paused before the next outer fold; completed folds were saved.")
                    fraction = min(.99, max(0, float(update.get("completed", 0)) / max(1, float(update.get("total", 1)))))
                    state.update(status="pausing" if should_pause() else "running", updated_at=now(),
                        progress={**update, "stage_label": stage["label"], "scenario_id": stage["id"],
                                  "completed": index + fraction, "total": 2})
                    write_json(directory / "status.json", state)

                try:
                    if (folder / "completion.json").is_file():
                        analysis = verify_stage(stage, folder, request["plan"]["source"]["sha256"])
                    else:
                        analysis = run_validation(path, stage["config"], folder, progress=progress,
                            cancelled=cancelled, resume=(folder / ".checkpoints").exists())
                        if analysis.get("status") != "completed" or analysis.get("summary", {}).get("input_sha256") != request["plan"]["source"]["sha256"]:
                            raise ValueError("The additional stage did not complete all requested folds.")
                        write_json(folder / "analysis_result.json", analysis)
                        write_json(folder / "completion.json", {"config_hash": fingerprint(stage["config"]), "files": _stage_files(folder, analysis)})
                    stage["result"] = analysis
                    try:
                        enriched = publish_single(deepcopy(analysis), stage["config"], folder, request, request["metadata"])
                        stage["report_html"] = stage["artifacts_path"] + "/" + enriched["publication"]["report_html"]
                        stage.pop("publication_error", None)
                    except Exception as exc:
                        stage["publication_error"] = str(exc)
                        traceback.print_exc()
                    stage.update(status="completed", verified=True, finished_at=now(), resume=analysis.get("resume"))
                except (PauseRequested, ValidationCancelled):
                    stage["status"] = "paused" if not cancelled() else "cancelled"
                    raise
                except Exception as exc:
                    stage.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    traceback.print_exc()
                save(packet=True)
            result["status"] = "completed" if all(s["status"] == "completed" and not s.get("publication_error") for s in result["stages"]) else "needs_attention"
            state["status"] = result["status"]
        except (PauseRequested, ValidationCancelled) as exc:
            result["status"] = state["status"] = "cancelled" if cancelled() else "paused"
            result["error"] = state["error"] = str(exc)
        except Exception as exc:
            result["status"] = state["status"] = "needs_attention"
            result["error"] = state["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        result["sessions"][-1]["finished_at"] = now()
        state["finished_at"] = now()
        save(packet=True)
        if state["status"] == "completed" and (result.get("packet_error") or result.get("matching", {}).get("status") != "completed"):
            result["status"] = state["status"] = "needs_attention"
            save(packet=True)
        return 0 if state["status"] == "completed" else 2
