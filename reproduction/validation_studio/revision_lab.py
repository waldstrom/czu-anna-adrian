"""Fixed next-step experiments on the continuous, precisely timed revision data.

The seven experiments are exploratory, keep held-out targets fixed, and never
select or overwrite the original manuscript's primary analysis.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import html
from pathlib import Path
import shutil
import time
import traceback
import uuid

from .runtime import digest, now, read_json, write_json
from .overnight import (DEFAULT_HOURS, PauseRequested, automatic_threads, fingerprint,
                        run_lock, verify_stage, _stage_files, analysis_identity as base_identity)

KIND = "revision_lab"
PROTOCOL = "continuous-context-revision-v1"
TRIALS = 24
STAGES = (
    ("local", "Local reference on the revised data", "off", "off", "off", False, "off", 49),
    ("context", "Full recording context", "context_v1", "off", "off", False, "off", 104),
    ("motion", "Context plus movement and posture", "context_v1", "motion_v1", "off", False, "off", 140),
    ("weighted", "Movement features with mild class weights", "context_v1", "motion_v1", "mild", False, "off", 140),
    ("rare-phase", "Rare behaviors at additional training offsets", "context_v1", "motion_v1", "mild", True, "off", 140),
    ("pooled", "Running and Trotting pooled", "context_v1", "motion_v1", "mild", True, "locomotion", 140),
    ("raw-motion", "Raw movement peaks: smoothing sensitivity", "context_v1", "motion_v1", "off", False, "off", 140),
)
COMPARISONS = (("context", "local"), ("motion", "context"), ("weighted", "motion"),
               ("rare-phase", "weighted"), ("pooled", "rare-phase"), ("raw-motion", "motion"))
STUDY_CLASSES = {"Foraging", "Resting", "Running", "Sleeping", "Trotting", "Vigilance", "Walking"}


def analysis_identity():
    value = base_identity()
    value["protocol"] = PROTOCOL
    folder = Path(__file__).parent
    for name in ("revision_lab.py", "revision_data.py", "multitemporal_features.py", "motion_features.py", "importance.py", "__init__.py"):
        if (folder / name).is_file():
            value["source"][name] = digest(folder / name)
    return value


def fixed_config(profile):
    from .engine import default_config, _merge
    config = _merge(default_config(), deepcopy(profile.get("config") or profile.get("suggested_config") or {}))
    if config.get("timestamp_policy") != "exact_elapsed" or config.get("unlabelled_policy") != "context_only":
        raise ValueError("Import the revised TXT recordings first. This test requires their precise timestamps and context-only unlabelled rows.")
    config.update(models=["xgboost"], other_policy="exclude", expected_animals=7,
                  label_pooling="off", training={"rare_phase_augmentation": False, "class_weight": "off"})
    config["features"].update(window_seconds=1., stride_seconds=1., feature_set="combined",
        include_magnetometer=True, include_vedba=True, include_pose=False,
        transition_policy="drop", multitemporal="off", motion="off", motion_source="filtered",
        smoothing_samples=5, smoothing_polyorder=2, static_window_seconds=2.)
    config["validation"].update(strategy="leave_one_animal_out", n_splits=7, inner_splits=3, seed=42)
    config["tuning"].update(trials=TRIALS, metric="macro_f1", threads=automatic_threads(), search_space="expanded")
    config["importance"].update(enabled=True, repeats=3, max_samples=5000, detail="multiscale")
    config["uncertainty"]["bootstrap_repeats"] = 1000
    config["deployment"]["fit_final"] = False
    return config


def build_plan(path, dataset, *, parent_run_id=None):
    from .engine import audit_dataset
    path = Path(path).resolve()
    config = fixed_config(dataset.get("profile", {}))
    audit = audit_dataset(str(path), config)
    if not audit.get("ok"):
        raise ValueError("The revised data audit needs attention: " + "; ".join(
            str(x.get("message", x)) if isinstance(x, dict) else str(x) for x in audit.get("errors", [])))
    if set(audit.get("summary", {}).get("modelled_classes", [])) != STUDY_CLASSES:
        raise ValueError("The revised data must contain the seven labelled study behaviors. OTHER/0 supplies context only.")
    sha = digest(path)
    if dataset.get("sha256") != sha:
        raise ValueError("The registered revision dataset changed. Import it again before preparing a new fixed run.")
    stages = []
    for identifier, label, context, motion, weights, dense, pooling, features in STAGES:
        supplied = deepcopy(config)
        supplied["features"].update(multitemporal=context, motion=motion,
                                    motion_source="raw" if identifier == "raw-motion" else "filtered")
        supplied["training"].update(class_weight=weights, rare_phase_augmentation=dense)
        supplied["label_pooling"] = pooling
        stages.append({"id": identifier, "label": label, "config": supplied, "status": "pending",
                       "features": features, "classes": 6 if pooling == "locomotion" else 7,
                       "artifacts_path": "stages/" + identifier})
    plan = {"kind": KIND, "protocol": PROTOCOL, "config": config, "stages": stages,
        "source": {"sha256": sha, "filename": dataset["filename"]},
        "parent_run_id": parent_run_id, "analysis_identity": analysis_identity(),
        "audit_summary": audit["summary"], "workload": {"stages": len(STAGES), "trials": TRIALS,
            "outer_folds": 7, "inner_folds": 3, "model_fits": len(STAGES) * 7 * (TRIALS * 3 + 1),
            "hours_per_session": DEFAULT_HOURS, "duration_guaranteed": False},
        "assumptions": [
            "Exploratory experiments motivated by already-viewed results. Every stage and deterioration is retained; no outer score selects a new primary analysis.",
            "All seven stages use the same revised source, seven outer animal holdouts, three inner animal folds, 24 expanded-search trials and one-second evaluation targets.",
            "Marked event integer codes are read from float-formatted values. OTHER (7) and unlabelled (0) become context-only rows; neither is a target class or predictor.",
            "Recorded millisecond timestamps are retained. Timestamp precision does not prove a uniform or higher acquisition rate. Cadence and spectral eligibility are audited.",
            "Context is centered and offline. It uses signal rows across label changes and unlabelled intervals within the same animal, recording, continuous segment and validation partition.",
            "Rare-class phase augmentation uses overlapping one-second training epochs at 0.25-second offsets only inside each training partition. Inner validation and outer test targets keep their one-second grid.",
            "Mild class weighting is estimated from original training targets only and capped. Phase augmentation preserves class weight mass so sample density does not silently multiply class weights.",
            "Running/Trotting pooling defines a six-class task. Its comparison maps the seven-class baseline into the same six labels on identical held-out targets; a higher six-class Macro F1 is not itself a model improvement.",
            "Permutation importance uses held-out animals, joint feature groups, signed effects and class support. Individual feature and group results are descriptive and correlated groups need not be additive.",
            "The final smoothing sensitivity preserves the 104 filtered local/context predictors and uses raw acceleration for the 36 motion predictors. It is matched against the 140-feature motion stage, without weighting or extra training offsets.",
            "The fixed order prioritizes reusable results. A 12-hour session pauses before the next outer fold; a fold already running may finish after the budget. No overnight completion time is promised."]}
    plan["plan_id"] = fingerprint(plan)
    return plan


def initialize_run(directory, path, dataset, plan, *, metadata=None):
    from .author_metadata import parse_metadata
    directory, path = Path(directory), Path(path).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Use a new next-test directory or resume the saved run.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "artifacts").mkdir()
    request = {"kind": KIND, "dataset_path": str(path), "dataset": deepcopy(dataset),
               "demo": bool(dataset.get("demo")), "config": plan["config"], "plan": plan,
               "hours": DEFAULT_HOURS, "metadata": metadata or parse_metadata(study=plan["config"].get("metadata", {}))}
    state = {"id": directory.name, "kind": KIND, "operation": KIND, "dataset_id": dataset["id"],
             "filename": dataset["filename"], "status": "queued", "demo": request["demo"],
             "created_at": now(), "updated_at": now(), "plan_id": plan["plan_id"],
             "progress": {"stage": "queued", "message": "Seven fixed next-step tests queued after the current worker.", "completed": 0, "total": len(STAGES)}}
    write_json(directory / "request.json", request)
    write_json(directory / "status.json", state)
    write_json(directory / "artifacts/next_tests_plan.json", plan)
    write_json(directory / "artifacts/dataset_provenance.json", dataset)
    return state


def verify_request(directory, request=None):
    directory = Path(directory)
    request = request or read_json(directory / "request.json", {})
    if request.get("kind") != KIND:
        raise ValueError("Select a saved continuous-context experiment queue.")
    plan = request["plan"]
    if fingerprint(plan) != fingerprint(read_json(directory / "artifacts/next_tests_plan.json")):
        raise ValueError("The frozen next-test plan changed; existing results are preserved.")
    if plan["analysis_identity"] != analysis_identity():
        raise ValueError("Numerical code or software changed. Preserve this run and prepare a new compatible next-test queue.")
    path = Path(request["dataset_path"])
    if not path.is_file() or digest(path) != plan["source"]["sha256"]:
        raise ValueError("The revised source CSV changed or is missing.")
    return path



def _verify_complete_analysis(analysis, expected_sha):
    """Require the complete seven-animal design, including on resumed evidence."""
    folds = analysis.get("folds", [])
    expected_animals = {f"DT{i}" for i in range(1, 8)}
    test_animals = [fold.get("test_animals", []) for fold in folds]
    if (analysis.get("status") != "completed"
            or analysis.get("summary", {}).get("input_sha256") != expected_sha
            or analysis.get("summary", {}).get("outer_folds") != 7
            or len(folds) != 7 or len({fold.get("fold") for fold in folds}) != 7
            or any(len(animals) != 1 for animals in test_animals)
            or {animal for animals in test_animals for animal in animals} != expected_animals
            or any(set(fold.get("train_animals", [])) != expected_animals - set(fold.get("test_animals", [])) for fold in folds)
            or any(not fold.get("train_row_hash") or not fold.get("test_row_hash") for fold in folds)):
        raise ValueError("The stage did not complete every requested outer fold with the seven distinct DT1–DT7 animal holdouts.")


def _csv(path, records, columns):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def compare_pair(current, baseline, out):
    import pandas as pd
    from .metrics import paired_comparison, evaluate
    tables, signatures = [], []
    pooled = current["config"].get("label_pooling") == "locomotion"
    keys = ["fold", "animal_id", "session_id", "raw_start_row", "raw_end_row"]
    required = keys + ["label", "window_start_ns", "window_end_ns"]
    for stage in (current, baseline):
        table = pd.read_csv(Path(out) / stage["artifacts_path"] / "predictions_oof.csv",
            dtype={"animal_id": str, "session_id": str, "label": str, "prediction": str}, keep_default_na=False)
        table = table.loc[table["model"] == "xgboost"].copy()
        if not all(key in table for key in required) or table.empty or table.duplicated(keys).any():
            raise ValueError("Unique held-out target identities are missing.")
        if pooled:
            for column in ("label", "prediction"):
                table[column] = table[column].replace({"Running": "Fast locomotion", "Trotting": "Fast locomotion"})
        tables.append(table.sort_values(keys).reset_index(drop=True))
        folds = stage["result"].get("folds", [])
        if not folds or any(not f.get("train_row_hash") or not f.get("test_row_hash") for f in folds):
            raise ValueError("Raw-fold fingerprints are missing.")
        signatures.append([(f["fold"], f["train_row_hash"], f["test_row_hash"]) for f in folds])
    if signatures[0] != signatures[1] or not tables[0][required].equals(tables[1][required]):
        raise ValueError("Held-out raw partitions, target windows or labels differ. No paired improvement is reported.")
    comparison = paired_comparison(tables[0], tables[1], current["label"], baseline["label"] + (" (mapped to six classes)" if pooled else ""),
        repeats=1000, seed=42)
    result = {"status": "completed", "stage_id": current["id"], "baseline_id": baseline["id"],
              "matched_windows": len(tables[0]), "label_space": "six pooled classes" if pooled else "seven original classes",
              "comparison": comparison}
    if pooled:
        labels = sorted(tables[1]["label"].unique())
        result["mapped_baseline_metrics"] = evaluate(tables[1]["label"], tables[1]["prediction"], None, labels)
        result["warning"] = "Both sides use six classes. Do not compare this Macro F1 directly with seven-class Macro F1."
    return result


def write_packet(result, out):
    out = Path(out)
    folder = out / "next_tests"
    folder.mkdir(exist_ok=True)
    stages = result["stages"]
    by_id = {stage["id"]: stage for stage in stages}
    overall, classes, animals = [], [], []
    for stage in stages:
        if stage.get("status") != "completed" or not stage.get("verified"):
            continue
        record = stage["result"].get("metrics", {}).get("xgboost", {})
        pooled = record.get("pooled", {})
        overall.append({"stage": stage["id"], "analysis": stage["label"], "class_count": stage["classes"],
                        "feature_count": stage["features"], **{k: pooled.get(k) for k in ("n_windows", "accuracy", "macro_f1", "mcc")}})
        classes.extend({"stage": stage["id"], **row} for row in pooled.get("per_class", []))
        animals.extend({"stage": stage["id"], **row} for row in record.get("per_animal", []))
    _csv(folder / "overall.csv", overall, ["stage", "analysis", "class_count", "feature_count", "n_windows", "accuracy", "macro_f1", "mcc"])
    _csv(folder / "per_class.csv", classes, ["stage", "label", "support", "predicted_support", "true_positives", "precision", "recall", "f1"])
    _csv(folder / "per_animal.csv", animals, ["stage", "animal_id", "n_windows", "accuracy", "macro_f1", "mcc"])
    cached = {row["stage_id"]: row for row in result.get("comparisons", [])}
    comparisons = []
    for current_id, baseline_id in COMPARISONS:
        current, baseline = by_id[current_id], by_id[baseline_id]
        row = {"stage_id": current_id, "baseline_id": baseline_id, "status": "pending"}
        if all(s.get("status") == "completed" and s.get("verified") for s in (current, baseline)):
            signature = fingerprint([digest(out / s["artifacts_path"] / "completion.json") for s in (current, baseline)])
            if cached.get(current_id, {}).get("evidence_signature") == signature:
                row = cached[current_id]
            else:
                try:
                    row = {**compare_pair(current, baseline, out), "evidence_signature": signature}
                except (ValueError, KeyError, OSError) as exc:
                    row.update(status="unavailable", reason=str(exc))
        comparisons.append(row)
    result["comparisons"] = comparisons
    write_json(folder / "paired_comparisons.json", comparisons)
    write_json(folder / "stage_status.json", [{k: s.get(k) for k in ("id", "label", "status", "features", "classes", "verified", "error", "publication_error", "report_html")} for s in stages])
    docs = Path(__file__).resolve().parent.parent / "docs"
    if (docs / "context-next-tests.md").is_file():
        shutil.copyfile(docs / "context-next-tests.md", folder / "methods.md")
    esc = lambda x: html.escape(str(x if x is not None else ""), quote=True)
    metric_rows = "".join("<tr>" + "".join("<td>" + esc(v) + "</td>" for v in
        (r["analysis"], r["class_count"], r["feature_count"], f"{r['n_windows']:,}" if r["n_windows"] is not None else "",
         f"{r['accuracy']:.1%}" if r["accuracy"] is not None else "", f"{r['macro_f1']:.3f}" if r["macro_f1"] is not None else "")) + "</tr>" for r in overall)
    links = "".join("<li><strong>" + esc(s["label"]) + "</strong>: " + esc(s["status"]) +
        (f' · <a href="../{esc(s["report_html"])}">Figures, importance and full report</a>' if s.get("report_html") and s.get("status") == "completed" and s.get("verified") else "") +
        (" · " + esc(s.get("error") or s.get("publication_error")) if s.get("error") or s.get("publication_error") else "") + "</li>" for s in stages)
    importance_links = []
    for stage in stages:
        if stage.get("status") != "completed" or not stage.get("verified"):
            continue
        for figure in stage.get("importance_figures", {}).get("figures", []):
            for extension in ("pdf", "svg"):
                name = figure.get("files", {}).get(extension)
                if name:
                    path = stage["artifacts_path"] + "/context_figures/" + Path(name).name
                    importance_links.append(f'<li>{esc(stage["label"])}: <a href="../{esc(path)}">{esc(figure.get("title", "Importance"))} ({extension.upper()})</a></li>')
    effects = []
    for row in comparisons:
        diff = row.get("comparison", {}).get("pooled_difference", {})
        effects.append(f"{row['stage_id']} versus {row['baseline_id']}: {row['status']}" +
            (f"; accuracy {diff['accuracy']:+.2%}, Macro F1 {diff['macro_f1']:+.4f}; {row['label_space']}." if diff else ". " + row.get("reason", "Waiting for both complete stages.")))
    note = "Fixed exploratory comparisons on revised continuous recordings. Seven-class and pooled six-class results describe different tasks. Paired effects require identical held-out targets and use the same label space."
    (folder / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Next revision experiments</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:40px auto;padding:0 24px;color:#183c3a}table{border-collapse:collapse;width:100%}th,td{padding:12px;text-align:left;border-bottom:1px solid #ccd9d5}.note{padding:18px;background:#edf5f2}a{color:#087564}</style><h1>Next revision experiments</h1>' +
        ('<p class="note"><strong>SYNTHETIC DEMONSTRATION; NOT STUDY EVIDENCE</strong></p>' if result.get("demo") else "") +
        f'<p class="note">{esc(note)}</p><p>Status: <strong>{esc(result["status"])}</strong></p><h2>All completed results</h2><table><thead><tr><th>Analysis</th><th>Classes</th><th>Features</th><th>Test seconds</th><th>Accuracy</th><th>Macro F1</th></tr></thead><tbody>{metric_rows}</tbody></table>' +
        '<h2>Measured importance figures</h2><ul>' + ''.join(importance_links) + '</ul><h2>Matched changes</h2><ul>' + ''.join('<li>' + esc(x) + '</li>' for x in effects) + '</ul><h2>Stage evidence</h2><ol>' + links + '</ol>' +
        '<p><a href="overall.csv">Exact overall values</a> · <a href="per_class.csv">Per-class results</a> · <a href="per_animal.csv">Per-animal results</a> · <a href="paired_comparisons.json">Matched differences and conditional intervals</a> · <a href="methods.md">Scientific specification</a></p><h2>Interpretation and limitations</h2><ul>' +
        ''.join('<li>' + esc(x) + '</li>' for x in result["assumptions"]) + '</ul></html>', encoding="utf-8")
    (folder / "manuscript_draft.md").write_text("# Exploratory continuous-context sensitivity\n\n" + note + "\n\nStatus: " + result["status"] + "\n\n" +
        "\n\n".join(effects) + "\n\nThe original primary analysis is retained. Conditional intervals resample fixed predictions by animal without retraining. Seven animals and exploratory reuse of previously inspected results limit inference.\n", encoding="utf-8")
    return {"report_html": "next_tests/index.html", "overall_csv": "next_tests/overall.csv", "per_class_csv": "next_tests/per_class.csv",
            "per_animal_csv": "next_tests/per_animal.csv", "comparisons_json": "next_tests/paired_comparisons.json", "manuscript_md": "next_tests/manuscript_draft.md"}


def execute(directory):
    from .engine import run_validation, ValidationCancelled
    from .worker import publish_single
    directory = Path(directory).resolve()
    request = read_json(directory / "request.json", {})
    path = verify_request(directory, request)
    with run_lock(directory):
        state, out = read_json(directory / "status.json", {}), directory / "artifacts"
        plan = request["plan"]
        result = read_json(directory / "result.json") or {"kind": KIND, "plan_id": plan["plan_id"], "status": "running",
            "source": plan["source"], "config": plan["config"], "demo": request["demo"], "assumptions": plan["assumptions"],
            "stages": deepcopy(plan["stages"]), "sessions": []}
        design = lambda rows: [(s.get("id"), fingerprint(s.get("config")), s.get("artifacts_path")) for s in rows]
        if result.get("plan_id") != plan["plan_id"] or design(result["stages"]) != design(plan["stages"]):
            raise ValueError("Saved experiment settings differ from the frozen plan.")
        for stage in result["stages"]:
            if stage.get("status") == "completed" or stage.get("integrity_failure"):
                try:
                    stage["result"] = verify_stage(stage, out / stage["artifacts_path"], plan["source"]["sha256"])
                    _verify_complete_analysis(stage["result"], plan["source"]["sha256"])
                    stage.update(verified=True, status="completed", reused=True, error=None)
                    stage.pop("integrity_failure", None)
                except (ValueError, KeyError, OSError) as exc:
                    stage.update(status="failed", verified=False, integrity_failure=True, error=str(exc))
                    for name in ("result", "report_html", "importance_figures"):
                        stage.pop(name, None)
        result["comparisons"] = []
        deadline = time.monotonic() + DEFAULT_HOURS * 3600
        result["sessions"].append({"started_at": now(), "hours": DEFAULT_HOURS})
        result.update(status="running", error=None)
        state.update(status="running", error=None, started_at=state.get("started_at") or now(), finished_at=None)

        def save(packet=False):
            if packet:
                try:
                    result["next_tests_packet"] = write_packet(result, out)
                    result.pop("packet_error", None)
                except Exception as exc:
                    result["packet_error"] = str(exc)
                    traceback.print_exc()
            write_json(directory / "result.json", result)
            write_json(out / "next_tests_report.json", result)
            state.update(updated_at=now(), stages_completed=sum(s["status"] == "completed" for s in result["stages"]), stages_total=len(result["stages"]))
            write_json(directory / "status.json", state)

        def paused():
            return (directory / "pause.requested").exists() or time.monotonic() >= deadline

        def cancelled():
            return (directory / "cancel.requested").exists()

        save(packet=True)
        try:
            for index, stage in enumerate(result["stages"]):
                if stage.get("integrity_failure") or stage["status"] == "completed" and not stage.get("publication_error"):
                    continue
                if cancelled():
                    raise ValidationCancelled("Next tests stopped. Verified completed folds remain available.")
                if paused():
                    raise PauseRequested("Next tests paused before the next fold. Resume the saved queue to continue.")
                folder = out / stage["artifacts_path"]
                stage.update(status="running", verified=False, error=None)
                state["progress"] = {"stage": stage["id"], "stage_label": stage["label"], "message": stage["label"], "completed": index, "total": len(STAGES)}
                save()

                def progress(update):
                    if update.get("stage") == "features" and paused():
                        raise PauseRequested("Paused before the next outer fold; completed folds were saved.")
                    fraction = min(.99, max(0, float(update.get("completed", 0)) / max(1, float(update.get("total", 1)))))
                    state.update(status="pausing" if paused() else "running", updated_at=now(), progress={**update,
                        "scenario_id": stage["id"], "stage_label": stage["label"], "scenario_index": index + 1,
                        "scenario_total": len(STAGES), "completed": index + fraction, "total": len(STAGES),
                        "message": f"Test {index + 1}/{len(STAGES)}: {stage['label']} · {update.get('message', '')}"})
                    write_json(directory / "status.json", state)

                try:
                    if (folder / "completion.json").is_file():
                        analysis = verify_stage(stage, folder, plan["source"]["sha256"])
                        _verify_complete_analysis(analysis, plan["source"]["sha256"])
                    else:
                        analysis = run_validation(path, stage["config"], folder, progress=progress, cancelled=cancelled, resume=(folder / ".checkpoints").exists())
                        _verify_complete_analysis(analysis, plan["source"]["sha256"])
                        write_json(folder / "analysis_result.json", analysis)
                        write_json(folder / "completion.json", {"config_hash": fingerprint(stage["config"]), "files": _stage_files(folder, analysis)})
                    stage["result"] = analysis
                    try:
                        enriched = publish_single(deepcopy(analysis), stage["config"], folder, request, request["metadata"])
                        stage["report_html"] = stage["artifacts_path"] + "/" + enriched["publication"]["report_html"]
                        from .context_figures import plot_importance_from_csv
                        if not (folder / "importance_raw.csv").is_file():
                            raise ValueError("Measured held-out importance export is missing.")
                        figure_record = plot_importance_from_csv(folder / "importance_raw.csv", folder / "context_figures")
                        if figure_record.get("status") != "generated":
                            raise ValueError("Measured multiscale importance figures need attention.")
                        stage["importance_figures"] = figure_record
                        stage.pop("publication_error", None)
                    except Exception as exc:
                        stage["publication_error"] = str(exc)
                        traceback.print_exc()
                    stage.update(status="completed", verified=True, finished_at=now())
                except (PauseRequested, ValidationCancelled):
                    stage["status"] = "cancelled" if cancelled() else "paused"
                    raise
                except Exception as exc:
                    stage.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    traceback.print_exc()
                save(packet=True)
            if cancelled():
                raise ValidationCancelled("Next tests stopped after saving the current stage evidence.")
            result["status"] = state["status"] = "completed" if all(s["status"] == "completed" and not s.get("publication_error") for s in result["stages"]) else "needs_attention"
        except (PauseRequested, ValidationCancelled) as exc:
            result["status"] = state["status"] = "cancelled" if cancelled() else "paused"
            result["error"] = state["error"] = str(exc)
        except Exception as exc:
            result["status"] = state["status"] = "needs_attention"
            result["error"] = state["error"] = str(exc)
            traceback.print_exc()
        result["sessions"][-1]["finished_at"] = state["finished_at"] = now()
        save(packet=True)
        if state["status"] == "completed" and (result.get("packet_error") or any(c["status"] != "completed" for c in result.get("comparisons", []))):
            result["status"] = state["status"] = "needs_attention"
            save(packet=True)
        return 0 if state["status"] == "completed" else 2
