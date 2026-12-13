"""Small, incremental manuscript packet for the frozen overnight revision plan.

This module never trains, chooses a winning scenario, or changes a manuscript.
Only completed evaluations with complete folds and passed processing-isolation
checks supply numerical results. Partial runs still produce a useful checklist.
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import quote

from .runtime import _replace_with_retry, now, read_json, write_json


DEMO = "SYNTHETIC DEMONSTRATION - NOT STUDY EVIDENCE"
METRICS = ("accuracy", "macro_f1", "mcc", "kappa", "auc_ovr_macro", "average_precision_macro")
MODEL_NAMES = {"xgboost": "XGBoost", "random_forest": "Random Forest"}
SCOPE = (
    "The primary analysis is the prespecified 1-second XGBoost model; no scenario is selected by its test score. "
    "Random Forest is the matched benchmark. Sensor, temporal-block and epoch-duration tasks are sensitivities. "
    "Their test-window support can differ, so cross-stage scores are descriptive, not automatically paired effects."
)
UNCERTAINTY = (
    "Pooled results weight each held-out window equally; equal-animal means weight each animal with an estimable "
    "metric equally. Macro F1 averages classes present in the relevant test set; AUC averages eligible one-vs-rest "
    "classes. Different support can change these denominators. Animal-cluster intervals, where recorded, condition "
    "on fixed out-of-fold predictions and do not include retraining uncertainty. Seven animals and overlapping "
    "training sets limit inference; no independent-window confidence interval or naive fold t-test is supplied."
)
AUTHOR_TASKS = [
    ("C17/C18", "Reconcile the historical 185 camera-hours and 30.4 labeled hours using annotation records. "
     "Document selection, day/night visibility, observer count/agreement and video/logger synchronization accuracy. "
     "Sensor rows and reconstructed duration do not establish those observation totals."),
    ("C16", "Use the already supplied identity definition: the DT suffix identifies the biological individual; "
     "the numeric prefix identifies reused logger hardware. Review the exported crosswalk and clarify the manuscript's 'recollared' wording."),
    ("C20/C27/C29/C58", "Confirm upstream sensor processing and actual acquisition timing from original records. "
     "Partition-local processing cannot undo unknown preprocessing. A 1-second feature epoch is not evidence of "
     "1-Hz acquisition or battery savings; the frozen overnight plan does not establish that claim."),
    ("C19", "State when Other was excluded historically. The revision plan excludes it from training and evaluation; "
     "the classifier is evaluated only on the retained core labels and does not validate unseen behavior assignments."),
    ("C1/C2/C25/C26", "State the sample size and captive-female scope; qualify transfer to wild deer, males, different "
     "collars and other species. Discuss heading dependence and possible posture features without claiming they were evaluated."),
    ("C38/C39/C40/C46", "Review generated tables/figures, the exact permutation scoring and normalization, and every "
     "replacement number. Retain undefined metrics and rare-class support; align importance prose with its figure."),
    ("C59/C67/C68", "Complete references and verify reviewer access to code, labeled data, models and a reproducible "
     "example. Create the versioned archive and DOI before claiming an archived release; the runner does not publish it."),
]


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _fmt(value, digits=3):
    number = _number(value)
    return "pending" if number is None else f"{number:.{digits}f}"


def _records(value):
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _atomic_text(path: Path, text: str):
    """Publish reports atomically, including bounded Windows lock retries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        _replace_with_retry(temporary, path)
    finally:
        original_error = sys.exc_info()[1]
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            if original_error is None:
                raise
            if hasattr(original_error, "add_note"):
                original_error.add_note(f"Could not remove temporary file {temporary}: {cleanup_error}")


def _csv(path, rows, columns, evidence):
    output = io.StringIO(newline="")
    fields = list(dict.fromkeys([*columns, "evidence_status"]))
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        record = {**row, "evidence_status": evidence}
        for key, value in record.items():
            if isinstance(value, float) and not math.isfinite(value):
                record[key] = None
            elif isinstance(value, (list, dict)):
                record[key] = json.dumps(value, ensure_ascii=False, allow_nan=False)
        writer.writerow(record)
    _atomic_text(path, output.getvalue())


def _inside(root, relative, *, file=False):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        return None
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        return None
    return candidate if not file or candidate.is_file() else None


def _verified(stage):
    run = _mapping(stage.get("result"))
    if stage.get("id") == "window-0p1s" and stage.get("status") == "withdrawn":
        return False, "Withdrawn from the current scope; saved history is retained and its numerical results are not used."
    if stage.get("status") != "completed" or run.get("status") != "completed":
        return False, "Evaluation is not completed; partial metrics are withheld."
    if stage.get("verified") is False:
        return False, "Recorded artifact verification did not pass."
    summary, config = _mapping(run.get("summary")), _mapping(stage.get("config"))
    expected = _number(summary.get("outer_folds"))
    folds = _records(run.get("folds"))
    identifiers = [str(fold.get("fold")) for fold in folds]
    if expected is None or expected < 1 or expected != len(folds) or len(set(identifiers)) != len(folds):
        return False, "Complete, uniquely identified outer-fold evidence is pending."
    validation = _mapping(config.get("validation"))
    strategy = validation.get("strategy", summary.get("strategy"))
    planned = config.get("expected_animals") if strategy == "leave_one_animal_out" else validation.get("n_splits")
    if _number(planned) is not None and expected != _number(planned):
        return False, "Completed fold count differs from the frozen plan."
    if _mapping(run.get("partition_isolation")).get("new_processing_checks_passed") is not True:
        return False, "Passed partition-isolation evidence is pending."
    models = _mapping(run.get("models") or run.get("metrics"))
    requested = config.get("models") if isinstance(config.get("models"), list) else list(models)
    if not requested or any(not _mapping(models.get(model)).get("pooled") for model in requested):
        return False, "Results for one or more planned models are pending."
    return True, "Complete evaluation with passed new-processing isolation checks; upstream provenance remains separate."


def _stage_rows(stages):
    rows = []
    for stage in stages:
        verified, reason = _verified(stage)
        run = _mapping(stage.get("result"))
        rows.append({"stage_id": stage.get("id", "unknown"), "label": stage.get("label", stage.get("id", "unknown")),
                     "priority": stage.get("priority"), "required": bool(stage.get("required")),
                     "status": stage.get("status", "pending"), "verified_complete": verified,
                     "completed_folds": len(_records(run.get("folds"))),
                     "reported_outer_folds": _mapping(run.get("summary")).get("outer_folds"),
                     "reason": reason, "error": stage.get("error", "")})
    return rows


def _metrics(stage):
    run = _mapping(stage.get("result"))
    return _mapping(run.get("models") or run.get("metrics"))


def _model_rows(stage):
    rows, animals, classes = [], [], []
    config = _mapping(stage.get("config"))
    for model, record in _metrics(stage).items():
        record = _mapping(record)
        pooled = _mapping(record.get("pooled"))
        per_animal = _records(record.get("per_animal"))
        common = {"stage_id": stage.get("id"), "model": model,
                  "strategy": _mapping(config.get("validation")).get("strategy"),
                  "window_seconds": _mapping(config.get("features")).get("window_seconds"),
                  "total_test_windows": pooled.get("n_windows"), "animals": len(per_animal)}
        pooled_row = {**common, "averaging": "pooled_out_of_fold", **{key: _number(pooled.get(key)) for key in METRICS}}
        for key, interval in _mapping(_mapping(record.get("bootstrap")).get("intervals")).items():
            if key in METRICS:
                pooled_row[f"{key}_conditional_lower"] = _number(_mapping(interval).get("lower"))
                pooled_row[f"{key}_conditional_upper"] = _number(_mapping(interval).get("upper"))
        rows.append(pooled_row)
        means = {**common, "averaging": "equal_weight_animals"}
        for key in METRICS:
            values = [_number(animal.get(key)) for animal in per_animal]
            values = [value for value in values if value is not None]
            means[key] = sum(values) / len(values) if values else None
            means[f"{key}_eligible_animals"] = len(values)
        rows.append(means)
        for animal in per_animal:
            animals.append({"stage_id": stage.get("id"), "model": model, "animal_id": str(animal.get("animal_id", "")),
                            "n_windows": animal.get("n_windows"), **{key: _number(animal.get(key)) for key in METRICS}})
        for item in _records(pooled.get("per_class")):
            classes.append({"stage_id": stage.get("id"), "model": model, **item})
    return rows, animals, classes


def _comparisons(stage):
    run = _mapping(stage.get("result"))
    comparisons = _records(run.get("comparisons") or run.get("paired_comparisons"))
    rows = []
    for comparison in comparisons:
        common = {"model_a": comparison.get("model_a"), "model_b": comparison.get("model_b"),
                  "direction": comparison.get("direction", "model_a minus model_b")}
        intervals = _mapping(comparison.get("conditional_bootstrap_intervals"))
        for metric, value in _mapping(comparison.get("pooled_difference")).items():
            interval = _mapping(intervals.get(metric))
            rows.append({**common, "averaging": "paired_pooled", "animal_id": "", "metric": metric,
                         "difference": _number(value), "conditional_lower": _number(interval.get("lower")),
                         "conditional_upper": _number(interval.get("upper")), "limitation": comparison.get("limitation")})
        individual = _records(comparison.get("per_animal"))
        for metric in METRICS:
            values = [_number(item.get(metric)) for item in individual]
            finite = [value for value in values if value is not None]
            if finite:
                rows.append({**common, "averaging": "paired_equal_weight_animals", "animal_id": "", "metric": metric,
                             "difference": sum(finite) / len(finite), "eligible_animals": len(finite)})
            for animal, value in zip(individual, values):
                if metric in animal:
                    rows.append({**common, "averaging": "paired_individual", "animal_id": str(animal.get("animal_id", "")),
                                 "metric": metric, "difference": value})
    return rows


def _sensor_comparisons(result, stages, primary_verified):
    """Decode only engine-verified sensor pairs; never construct score deltas."""
    allowed = ("no-magnetometer", "no-vedba", "axes-only")
    by_stage = {str(stage.get("id")): stage for stage in stages}
    recorded = {str(item.get("stage_id")): item for item in _records(result.get("sensor_comparisons"))}
    rows = []
    for stage_id in allowed:
        if stage_id not in by_stage and stage_id not in recorded:
            continue
        item = recorded.get(stage_id, {})
        common = {"stage_id": stage_id, "baseline_id": "primary"}
        candidate_complete, candidate_reason = _verified(by_stage.get(stage_id, {}))
        if primary_verified and candidate_complete and item.get("status") == "completed":
            decoded = _comparisons({"result": {"paired_comparisons": [_mapping(item.get("comparison"))]}})
            if decoded:
                rows.extend({**common, "status": "completed", **row} for row in decoded)
                continue
        if not primary_verified:
            reason = "Complete verified primary evaluation is pending."
        elif not candidate_complete:
            reason = candidate_reason
        else:
            reason = item.get("error") or "Verified matching held-out observations and paired differences are pending."
        rows.append({**common, "status": "unavailable" if item.get("status") == "unavailable" else "pending",
                     "direction": "candidate XGBoost minus primary XGBoost", "reason": reason})
    return rows


def _audit(primary, out):
    run = _mapping(primary.get("result"))
    audit = _mapping(run.get("audit"))
    if not audit:
        folder = _inside(out, primary.get("artifacts_path"))
        if folder:
            path = _inside(out, (folder.relative_to(out.resolve()) / "audit.json").as_posix(), file=True)
            audit = _mapping(read_json(path, {})) if path else {}
    expected_sha = _mapping(run.get("summary")).get("input_sha256")
    actual_sha = _mapping(audit.get("file_info")).get("sha256")
    if expected_sha and actual_sha and expected_sha != actual_sha:
        return {}
    return audit


def _stage_links(stage, out):
    """Link existing contained files, never URLs or arbitrary source paths."""
    prefix = stage.get("artifacts_path", "")
    if _inside(out, prefix) is None:
        return []
    candidates = [(f"{prefix}/publication/report.html", "Publication figures and tables"),
                  (f"{prefix}/publication/figure_atlas.pdf", "Figure atlas"),
                  (f"{prefix}/report.html", "Detailed validation report"),
                  (f"{prefix}/split_manifest.csv", "Split manifest"),
                  (f"{prefix}/partition_isolation.json", "Partition isolation"),
                  (f"{prefix}/timings.csv", "Recorded timings"),
                  (f"{prefix}/audit.json", "Input audit")]
    report = stage.get("report_html")
    if isinstance(report, str):
        candidates.extend([(report, "Stage report"), (f"{prefix}/{report}", "Stage report")])
    result, seen = [], set()
    for relative, label in candidates:
        path = _inside(out, relative, file=True)
        if path and path not in seen:
            seen.add(path)
            result.append({"path": path.relative_to(out.resolve()).as_posix(), "label": label})
    return result


def _methods(config, primary_verified):
    f, v, tuning = (_mapping(config.get(key)) for key in ("features", "validation", "tuning"))
    tense = "were" if primary_verified else "will be"
    status = "Recorded completed primary analysis" if primary_verified else "Planned methods; completion pending"
    paragraphs = [f"### {status}",
        f"The revision retained XGBoost as the prespecified primary classifier. Features {tense} computed in "
        f"{_fmt(f.get('window_seconds'))}-second epochs with {_fmt(f.get('stride_seconds'))}-second stride. "
        f"The declared nominal input rate is {_fmt(config.get('sampling_hz'))} Hz; the source-processing label is "
        f"`{config.get('input_stage', 'pending')}`. These declarations do not verify the acquisition rate or upstream preprocessing.",
        f"The recorded validation strategy is `{v.get('strategy', 'pending')}`. For each outer training partition, "
        f"{tuning.get('trials', 'pending')} hyperparameter trials per algorithm use {v.get('inner_splits', 'pending')} "
        f"grouped inner folds and the `{tuning.get('metric', 'pending')}` objective. Outer test scores do not select "
        "hyperparameters or the primary scenario. The matched Random Forest comparison uses the same outer observations. "
        "Model selection remains inside each outer training set.",
        f"New smoothing and feature construction {tense} restricted to their assigned continuous training or test runs. "
        f"The frozen smoothing setting is {f.get('smoothing_samples', 'pending')} samples and polynomial order "
        f"{f.get('smoothing_polyorder', 'pending')}. VeDBA is recomputed from acceleration relative to a local static "
        f"estimate with a {_fmt(f.get('static_window_seconds'))}-second window; inherited VeDBA columns are not reused. "
        f"The transition-window rule is `{f.get('transition_policy', 'pending')}`. Check the feature definitions and "
        "window-exclusion tables when describing the resulting sample counts."]
    if config.get("timestamp_policy") == "uniform_within_second":
        paragraphs.append("Whole-second timestamps are expanded under the previously authorized approximation: "
            "within each biological-animal/session/source-second bucket, row rank r among n retained records receives "
            "time t + r/n seconds in original within-bucket order. Repeated and overlapping records and labels remain. "
            "Source seconds stay within one partition; source-line and repetition audits document the reconstruction. "
            "These assigned times are not measured subsecond timestamps. Sample-index smoothing has variable physical "
            "support; duration estimates use reconstructed 1/n-second shares rather than assuming every row represents 0.1 second.")
    if config.get("animal_id_policy") == "logger_individual_suffix":
        paragraphs.append("Following the supplied study identity definition, the DT suffix defines the biological "
            "animal and the numeric prefix identifies reused logger hardware. The exported identity crosswalk records "
            "this mapping; animal IDs, logger IDs and annotation metadata are excluded from predictors.")
    if config.get("other_policy") == "exclude":
        paragraphs.append("Rows labeled Other are excluded from training and evaluation in this revision plan. "
            "Performance therefore describes the retained core labels, and does not validate a classifier that can "
            "recognize unrepresented behaviors. The historical exclusion stage requires author confirmation.")
    paragraphs.append(UNCERTAINTY)
    return "\n\n".join(paragraphs)


def _results_text(primary, verified, comparisons):
    if not verified:
        return "Primary numerical Results text is pending a complete verified evaluation. Partial folds and historical manuscript values are not substituted."
    lines = []
    rows, _, _ = _model_rows(primary)
    for model in _metrics(primary):
        pooled = next(row for row in rows if row["model"] == model and row["averaging"] == "pooled_out_of_fold")
        average = next(row for row in rows if row["model"] == model and row["averaging"] == "equal_weight_animals")
        lines.append(f"{MODEL_NAMES.get(model, model)} was evaluated on {pooled.get('total_test_windows', 'pending')} held-out "
            f"feature windows. Pooled accuracy was {_fmt(pooled.get('accuracy'))}, macro F1 {_fmt(pooled.get('macro_f1'))}, "
            f"MCC {_fmt(pooled.get('mcc'))}, kappa {_fmt(pooled.get('kappa'))}, and eligible-class macro one-vs-rest AUC "
            f"{_fmt(pooled.get('auc_ovr_macro'))}. The equal-animal mean accuracy was {_fmt(average.get('accuracy'))} "
            f"across {average.get('accuracy_eligible_animals', 0)} estimable animals. Per-class precision, recall, F1 "
            "and support are provided in the accompanying tables; blank cells indicate undefined or unavailable values.")
    for row in comparisons:
        if row.get("averaging") == "paired_pooled" and row.get("metric") == "accuracy":
            lines.append(f"For the recorded matched comparison ({row.get('model_a')} minus {row.get('model_b')}), "
                f"the pooled accuracy difference was {_fmt(row.get('difference'), 4)} on the 0-1 scale. "
                "This is a descriptive paired effect; no repeated-fold significance test is claimed. "
                "Per-animal differences and any conditional intervals are reported separately.")
    if not comparisons:
        lines.append("The matched classifier effect table is pending; unpaired subtraction is not substituted.")
    return "\n\n".join(lines)


def _evidence(stages, primary, comparisons, links, sensor_comparisons):
    good = {str(stage.get("id")) for stage in stages if _verified(stage)[0]}
    vedba_test = any(stage.get("id") == "no-vedba" for stage in stages)
    available = "Evidence available; author interpretation pending"
    pending = "Pending evidence or author facts"
    rows = [
        ("C20/C28/C30", "Independent validation, tuning and new smoothing", ["primary"], "primary", "Check isolation and split manifests; upstream processing remains unverified."),
        ("C52/C54/C65", "Matched RF comparison and dependence", ["primary"], "paired_classifier_differences.csv", "Equivalent declared tuning effort; recorded matched comparisons only."),
        ("C41/C25", "Magnetometer contribution", ["primary", "no-magnetometer"], "sensitivity_metrics.csv", "Full sensors versus no magnetometer; support differences prevent automatic pairing."),
        (("C24/C29", "VeDBA contribution and feature definitions", ["primary", "no-vedba"], "sensitivity_metrics.csv", "VeDBA removal is a sensitivity; describe its actual computation.")
         if vedba_test else
         ("C24/C29", "VeDBA derivation and feature definitions", ["primary"], "manuscript_changes.md",
          "Describe how the model derives VeDBA from acceleration within each partition. Its separate contribution was not tested.")),
        ("C28/C56/C57/C64", "Contiguous temporal validation", ["temporal-15s", "temporal-60s"], "sensitivity_metrics.csv", "Within-animal temporal tests do not establish unseen-animal or whole-bout independence."),
        ("C43/C44/C60", "Single-sample windows and moments", ["window-0p1s"], "sensitivity_metrics.csv", "Optional sensitivity; inspect sample counts and undefined moments, especially with reconstructed timing."),
        ("C42/C45/C63", "Epoch durations and computational cost", ["window-2s", "window-3s"], "sensitivity_metrics.csv", "Recorded elapsed timings only; no fabricated 100-fold speed claim."),
        ("C34/C46/C50/C51", "Complete metrics and rare-class support", ["primary"], "primary_per_class.csv", "Also inspect per-animal metrics and input coverage; unsupported metrics remain blank."),
        ("C38/C39/C40", "Permutation importance and figure interpretation", ["primary"], "primary", "Use available publication outputs; confirm importance exists and explain signed drops and normalization."),
    ]
    evidence = []
    for comments, topic, needed, artifact, note in rows:
        complete = all(stage in good for stage in needed)
        if comments == "C52/C54/C65":
            complete = complete and bool(comparisons)
        path = "revision/" + artifact if artifact != "primary" else "; ".join(item["path"] for item in links.get("primary", []))
        status = available if complete else pending
        if comments == "C43/C44/C60":
            short = next((stage for stage in stages if stage.get("id") == "window-0p1s"), None)
            if short is None or short.get("status") == "withdrawn":
                needed = []
                status = ("0.1-second output test withdrawn; author wording pending" if short else
                          "No 0.1-second output test in current scope; author wording pending")
                path = "revision/manuscript_changes.md"
                note = ("No 0.1-second numerical result is used in the current comparison. Address the reviewer "
                        "concerns by describing sample counts and moment definitions for retained epochs, and "
                        "removing unsupported short-epoch claims. Withdrawal does not establish that the "
                        "reviewer comments are resolved.")
        if comments == "C41/C25" or (comments == "C24/C29" and vedba_test):
            path += "; revision/paired_sensor_differences.csv"
            sensor_id = "no-magnetometer" if comments == "C41/C25" else "no-vedba"
            paired = any(row.get("stage_id") == sensor_id and row.get("status") == "completed" for row in sensor_comparisons)
            if complete and not paired:
                status = "Descriptive evidence available; verified pairing pending or unavailable"
            note += " Strictly matched sensor differences are reported only when the paired table marks them completed; otherwise no paired effect is claimed."
        evidence.append({"reviewer_comments": comments, "topic": topic, "required_stages": "; ".join(needed),
                         "status": status, "artifacts": path,
                         "response_guidance": note, "source": "Manuscript with reviewer comments(1).docx; Pliska_LT_review(1).txt"})
    for comments, task in AUTHOR_TASKS:
        evidence.append({"reviewer_comments": comments, "topic": "Author confirmation or wording", "required_stages": "",
                         "status": pending, "artifacts": "revision/manuscript_changes.md", "response_guidance": task,
                         "source": "Manuscript with reviewer comments(1).docx; Pliska_LT_review(1).txt"})
    return evidence


def _short_epoch_scope(stages):
    short = next((stage for stage in stages if stage.get("id") == "window-0p1s"), None)
    if short is None:
        return ("No 0.1-second output test is planned in the current scope. The primary output remains "
                "1 second. Describe sample counts and moment definitions for the retained epoch durations, "
                "and remove unsupported short-epoch claims; the reviewer wording still requires author review.")
    if short.get("status") == "withdrawn":
        return ("The 0.1-second output test was withdrawn from the current scope. Its original plan and saved "
                "history remain available, but it supplies no numerical result to the current comparison. "
                "Withdrawal does not resolve the reviewer concerns about sample counts and moment definitions; "
                "qualify the retained epochs and remove unsupported short-epoch claims.")
    return ("The recorded legacy plan includes a 0.1-second output test. Any completed result requires explicit "
            "sample-count and moment definitions and must not become the primary result because it has the "
            "highest score.")


def generate_revision_packet(result: dict, out: Path) -> dict:
    """Write an offline, partial-safe revision packet; return paths relative to out."""
    out = Path(out).resolve()
    folder = out / "revision"
    folder.mkdir(parents=True, exist_ok=True)
    stages = _records(result.get("stages"))
    primary = next((stage for stage in stages if stage.get("id") == "primary"), {})
    config = _mapping(primary.get("config") or result.get("config"))
    verified, primary_reason = _verified(primary)
    demo = bool(result.get("demo")) or any(bool(_mapping(stage.get("result")).get("demo")) for stage in stages)
    evidence_status = "synthetic demonstration" if demo else "Recorded run evidence; author review required"
    status_rows = _stage_rows(stages)
    primary_rows, animal_rows, class_rows = _model_rows(primary) if verified else ([], [], [])
    comparisons = _comparisons(primary) if verified else []
    sensor_comparisons = _sensor_comparisons(result, stages, verified)
    sensitivity_rows = []
    links = {}
    for stage in stages:
        links[str(stage.get("id"))] = _stage_links(stage, out)
        if stage.get("id") != "primary" and _verified(stage)[0]:
            values, _, _ = _model_rows(stage)
            sensitivity_rows.extend({**row, "comparison_scope": "descriptive; held-out support may differ; not a paired effect"} for row in values)
    audit = _audit(primary, out)
    count_rows = [{"field": key, "value": value, "source": "primary audit.json", "scope": "input audit, not completed evaluation"}
                  for key, value in _mapping(audit.get("summary")).items() if not isinstance(value, (dict, list))]
    coverage = _records(audit.get("coverage"))
    evidence = _evidence(stages, primary, comparisons, links, sensor_comparisons)
    metric_columns = ["stage_id", "model", "strategy", "window_seconds", "averaging", "total_test_windows", "animals", *METRICS]
    for key in METRICS:
        metric_columns.extend([f"{key}_eligible_animals", f"{key}_conditional_lower", f"{key}_conditional_upper"])
    tables = [
        ("stage_status.csv", "Stage completion and outstanding work", status_rows, ["stage_id", "label", "priority", "required", "status", "verified_complete", "completed_folds", "reported_outer_folds", "reason", "error"]),
        ("primary_metrics.csv", "Primary pooled and equal-animal metrics", primary_rows, metric_columns),
        ("primary_per_animal.csv", "Primary metrics for each animal", animal_rows, ["stage_id", "model", "animal_id", "n_windows", *METRICS]),
        ("primary_per_class.csv", "Primary class metrics and support", class_rows, ["stage_id", "model", "label", "support", "predicted_support", "true_positives", "precision", "recall", "f1", "auc_ovr", "average_precision", "animals", "bouts"]),
        ("paired_classifier_differences.csv", "Recorded paired RF comparison", comparisons, ["model_a", "model_b", "direction", "averaging", "animal_id", "metric", "difference", "eligible_animals", "conditional_lower", "conditional_upper", "limitation"]),
        ("paired_sensor_differences.csv", "Verified paired sensor comparisons and pending status", sensor_comparisons, ["stage_id", "baseline_id", "status", "reason", "model_a", "model_b", "direction", "averaging", "animal_id", "metric", "difference", "eligible_animals", "conditional_lower", "conditional_upper", "limitation"]),
        ("sensitivity_metrics.csv", "Prespecified sensitivity results", sensitivity_rows, [*metric_columns, "comparison_scope"]),
        ("source_counts.csv", "Audited input counts and duration basis", count_rows, ["field", "value", "source", "scope"]),
        ("input_animal_behavior_coverage.csv", "Audited animal by behavior coverage", coverage, ["animal_id", "label", "samples", "seconds", "bouts"]),
        ("reviewer_evidence.csv", "Reviewer comment to evidence index", evidence, ["reviewer_comments", "topic", "required_stages", "status", "artifacts", "response_guidance", "source"]),
    ]
    files = []
    for filename, label, rows, columns in tables:
        _csv(folder / filename, rows, columns, evidence_status)
        files.append({"path": "revision/" + filename, "label": label})
    banner = f"**{DEMO}**\n\n" if demo else ""
    pending_core = [row["label"] for row in status_rows if row["required"] and not row["verified_complete"]]
    progress = ("Required evaluations are complete; scientific and author review remain necessary." if not pending_core and stages else
                "Required work pending: " + "; ".join(str(value) for value in pending_core) if pending_core else "The evaluation plan is pending.")
    withdrawn_ids = [row["stage_id"] for row in status_rows
                     if row["stage_id"] == "window-0p1s" and row["status"] == "withdrawn"]
    if withdrawn_ids:
        active_rows = [row for row in status_rows if row["stage_id"] not in withdrawn_ids]
        progress += (f" Current scope: {len(active_rows)} active evaluations, "
                     f"{sum(row['verified_complete'] for row in active_rows)} with verified numerical results; "
                     "the withdrawn 0.1-second step remains in the status history and is not counted as completed.")
        if _inside(out, "scope_amendment.json", file=True):
            files.append({"path": "scope_amendment.json", "label": "Recorded withdrawal and original stage history"})
    short_epoch_scope = _short_epoch_scope(stages)
    sensitivities = ("no-magnetometer, no-VeDBA and temporal" if any(stage.get("id") == "no-vedba" for stage in stages)
                     else "no-magnetometer and temporal")
    checklist = "\n".join(f"- [ ] **{comments}:** {text}" for comments, text in AUTHOR_TASKS)
    manuscript = (f"# Minimal manuscript revision draft\n\n{banner}"
        f"Campaign state: **{result.get('status', 'pending')}**. {progress}\n\n"
        "This file is a proposed replacement/addition guide. It does not edit either supplied manuscript. "
        "Historical performance values are not targets and are never used to fill a missing result.\n\n"
        f"## Methods\n\n{_methods(config, verified)}\n\n"
        f"## Results\n\n{_results_text(primary, verified, comparisons)}\n\n"
        f"## Sensitivities and interpretation\n\n{SCOPE}\n\n"
        "The separate paired-sensor table reports candidate XGBoost minus primary XGBoost only for sensor "
        "comparisons with strictly verified identical held-out window identifiers and labels. Unavailable or "
        "pending pairs have no numerical effect estimate. Temporal and epoch-duration tasks are not paired here.\n\n"
        "The 15-second and 60-second temporal tasks test held-out periods within represented animals. "
        "They do not demonstrate that every behavioral bout is independent or replace the animal holdouts. "
        "Longer epochs can change window eligibility and label mixture; compare support alongside scores.\n\n"
        f"{short_epoch_scope}\n\n"
        "## Scope and limitations\n\n"
        "The evidence concerns the observed captive female red deer, retained core behaviors, available source "
        "signals, and declared timestamp approximation. Generalization to males, wild deployments, other sensor "
        "positions or other species remains untested. Partition isolation validates new processing, not undocumented "
        "upstream preparation. Remove claims of verified 1-Hz acquisition or logger battery savings unless supported "
        "by a separate raw-data experiment with confirmed timing.\n\n"
        "## Minimum edits to the existing paper\n\n"
        "1. Replace the random-split validation paragraph and unsupported rationale against animal holdouts.\n"
        "2. Replace headline performance, RF comparison, confusion matrices and per-class values from verified primary outputs.\n"
        f"3. Add the {sensitivities} sensitivities, preferably in the supplement.\n"
        "4. Distinguish acquisition rate from feature epoch; reconcile smoothing and feature definitions.\n"
        "5. Narrow transferability and Other-class claims, and complete observation provenance and release details.\n\n"
        f"## Author facts and final checks still required\n\n{checklist}\n")
    _atomic_text(folder / "manuscript_changes.md", manuscript)
    readme = (f"# Read this first\n\n{banner}{progress}\n\n{SCOPE}\n\n{short_epoch_scope}\n\n"
        "Open `index.html` for the offline report and links to existing publication figures and tables. "
        "Use `manuscript_changes.md` for focused draft replacement text and the author checklist. "
        "Use `reviewer_evidence.csv` to map outputs to reviewer comments.\n\n"
        "## What is safe to use\n\n"
        "Numerical tables include only stages marked completed with all recorded outer folds, all requested "
        "models and passed new-processing isolation checks. Failed, interrupted and incomplete stages remain "
        "in `stage_status.csv`; their provisional scores are withheld. A withdrawn step remains in the status "
        "history and supplies no numerical evidence to this packet. A completed packet is not an acceptance "
        "or publication decision. Blank table cells mean undefined, unavailable or pending, never zero.\n\n"
        f"Primary evidence: {primary_reason}\n\n{UNCERTAINTY}\n\n"
        "## Morning sequence\n\n"
        "1. Check required stages and any error text in the status table. Resume incomplete work using the same output folder.\n"
        "2. Review the primary XGBoost/RF table, per-animal support and rare-class results before the sensitivities.\n"
        "3. Copy only verified values and reviewed draft text into the manuscript and supplement.\n"
        "4. Complete the author facts, references and archive/access checklist before resubmission.\n\n"
        "Source counts are computed from the selected input when its audit is available. Reconstructed sensor "
        "duration is not measured video duration; the historical 185-hour/30.4-hour figures are never treated as "
        "fresh measured totals. The source data and original Word documents remain unchanged.\n")
    _atomic_text(folder / "README_FIRST.md", readme)
    files = [{"path": "revision/README_FIRST.md", "label": "Read this first"},
             {"path": "revision/manuscript_changes.md", "label": "Focused manuscript draft and author checklist"}, *files]
    esc = lambda value: html.escape(str(value if value is not None else ""), quote=True)
    def anchor(path, label):
        return f'<a href="{quote("../" + path, safe="/._-")}">{esc(label)}</a>'
    status_html = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in [row["label"], "core" if row["required"] else "optional",
        row["status"], "verified complete" if row["verified_complete"] else row["reason"], row["error"]]) + "</tr>" for row in status_rows)
    linked = "".join(f"<section><h3>{esc(stage.get('label', stage.get('id')))}"
        f"{' (withdrawn; historical artifacts)' if stage.get('id') in withdrawn_ids else ''}</h3><ul>" +
        "".join(f"<li>{anchor(item['path'], item['label'])}</li>" for item in links.get(str(stage.get("id")), [])) + "</ul></section>"
        for stage in stages if links.get(str(stage.get("id"))))
    metrics_html = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in [row["model"], row["averaging"],
        row.get("total_test_windows"), _fmt(row.get("accuracy")), _fmt(row.get("macro_f1")), _fmt(row.get("mcc"))]) + "</tr>" for row in primary_rows)
    title = "Overnight manuscript revision packet"
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1160px;margin:40px auto;padding:0 22px;color:#16343f;background:#f8fafb}}h1,h2,h3{{line-height:1.2}}a{{color:#075c79}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:10px;border:1px solid #d5e0e5;text-align:left;vertical-align:top}}th{{background:#e5eff2}}.notice{{padding:18px;background:#fff0cf;border-left:5px solid #ae6c00}}.scroll{{overflow-x:auto}}section{{margin:24px 0}}code{{background:#e8eef1;padding:2px 5px}}.muted{{color:#516974}}</style>
<h1>{title}</h1>{f'<p class="notice"><strong>{DEMO}</strong></p>' if demo else ''}
<p><strong>Campaign state: {esc(result.get('status', 'pending'))}</strong>. {esc(progress)}</p>
<p>{esc(SCOPE)}</p><p>{esc(short_epoch_scope)}</p><h2>Start here</h2><ul>{''.join(f"<li>{anchor(item['path'], item['label'])}</li>" for item in files[:2])}</ul>
<h2>Stage status</h2><div class="scroll"><table><thead><tr><th>Stage</th><th>Priority</th><th>State</th><th>Evidence</th><th>Issue</th></tr></thead><tbody>{status_html}</tbody></table></div>
<h2>Primary results</h2><p>{esc(primary_reason)}</p>{f'<div class="scroll"><table><thead><tr><th>Model</th><th>Averaging</th><th>Test windows</th><th>Accuracy</th><th>Macro F1</th><th>MCC</th></tr></thead><tbody>{metrics_html}</tbody></table></div>' if primary_rows else '<p>Primary numerical results are pending. No partial score is promoted to a completed result.</p>'}
<p class="muted">{esc(UNCERTAINTY)}</p><h2>Directly usable tables</h2><ul>{''.join(f"<li>{anchor(item['path'], item['label'])}</li>" for item in files[2:])}</ul>
<h2>Existing stage figures, reports and audit files</h2>{linked or '<p>Stage artifacts will appear here as they become available.</p>'}
<h2>Author facts still needed</h2><ul>{''.join(f'<li><strong>{esc(comment)}</strong>: {esc(text)}</li>' for comment,text in AUTHOR_TASKS)}</ul>
<p class="muted">Generated {esc(now())}. Comment IDs refer to the supplied reviewer-marked manuscript and Pliska_LT_review(1).txt. Original Word manuscripts are unchanged.</p></html>'''
    _atomic_text(folder / "index.html", page)
    manifest = {"kind": "overnight_revision_packet", "generated_at": now(), "demo": demo,
                "report_html": "revision/index.html", "manuscript": "revision/manuscript_changes.md",
                "read_me": "revision/README_FIRST.md", "reviewer_index": "revision/reviewer_evidence.csv",
                "primary_verified": verified, "pending_required_stages": [row["stage_id"] for row in status_rows if row["required"] and not row["verified_complete"]],
                "withdrawn_stages": withdrawn_ids,
                "files": [{"path": "revision/index.html", "label": "Offline revision report"}, *files], "stage_artifacts": links}
    write_json(folder / "manifest.json", manifest)
    return manifest
