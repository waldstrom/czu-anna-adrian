"""Connect completed computations to explicit, still-pending author decisions."""
from __future__ import annotations

import json
from pathlib import Path

from .runtime import digest, write_json
from .features import effective_sensor_flags


# A software implementation is not a journal-review decision. Each item keeps
# its human decision pending and states the remaining data or editorial work.
FOLLOW_UP = {
 1: ("Release action", "Confirm reviewer access; archive the exact code, data, labels, environment and chosen deployment package. Add the DOI only after it exists.", ["environment.json", "pipeline_manifest.json"]),
 2: ("Analysis available", "Review unseen-animal results and class support. Blocked-time validation answers a different question and does not replace animal holdouts.", ["split_summary.json", "predictions_oof.csv"]),
 3: ("Analysis available", "Check the inner-fold trial log and report the prespecified search spaces and trial budget.", ["tuning_trials.csv", "split_summary.json"]),
 4: ("Provenance check", "Inspect outer/inner raw-row and filter-support isolation. Confirm that the input was not smoothed across partitions before import. Earlier preprocessing cannot be undone.", ["audit.json", "feature_definitions.csv", "split_manifest.csv", "partition_isolation.json"]),
 5: ("Analysis available", "Describe the actual available statistics at each sampling rate. One-sample windows contain means only.", ["feature_definitions.csv", "feature_diagnostics.json"]),
 6: ("Additional comparison", "Run the prespecified temporal configurations on the same animals and split policy; do not select a winning configuration on outer scores and report those same scores as unbiased.", ["config.json", "split_summary.json"]),
 7: ("Provenance check", "Only raw-input subsampling precedes all new filtering. Real hardware, anti-alias behavior and battery savings remain untested.", ["config.json", "feature_definitions.csv"]),
 8: ("Analysis available", "Run both XGBoost and RF with the same inner-fold trial budget, then inspect paired effects and rare classes.", ["tuning_trials.csv", "paired_comparisons.json"]),
 9: ("Analysis available", "Replace the old repeated-split t-test argument. Describe animal-cluster intervals as conditional on fixed predictions from seven sampled animals; shared herd effects can add dependence.", ["paired_comparisons.json", "metrics_summary.json"]),
 10: ("Scientific interpretation", "Assess ecological relevance using class-specific errors and animal/bout support; a pooled score does not establish reliable escape-event detection.", ["metrics_per_class.csv", "metrics_per_animal.csv"]),
 11: ("Text decision", "Remove the generic XGBoost imbalance claim and interpret this matched comparison only.", ["paired_comparisons.json"]),
 12: ("Author input", "Supply selection and exclusion rules and distinct video-hours, focal-animal-hours, annotation-hours and retained-hours denominators.", ["audit.json"]),
 13: ("Analysis available", "Report animal, bout, duration and held-out window support for running and trotting, including missing classes.", ["audit.json", "metrics_per_class.csv", "metrics_folds.json"]),
 14: ("Text decision", "State seven captive females and verify whether the reported 30.4 h includes Other; replace the abstract scores with this final study-data evaluation.", ["audit.json", "metrics_summary.json"]),
 15: ("Text decision", "Limit generalization to the sampled animals and settings; do not infer validation on wild animals, males, other sensors or species.", ["report.json"]),
 16: ("Additional comparison", "Run the full reference and separate removals of magnetometer, derived VeDBA, and both; inspect magnitude-feature sensitivity separately. Heading confounding remains a hypothesis, not a demonstrated cause.", ["config.json", "metrics_per_class.csv"]),
 17: ("Author input", "State whether pitch/roll were included and describe the calibration, axis convention and collar orientation.", ["feature_definitions.csv", "config.json"]),
 18: ("Analysis available", "State keep/exclude policy for Other. Exclusion makes scores conditional on modeled behaviors and does not validate rejection of unknown behavior.", ["audit.json", "config.json"]),
 19: ("Analysis available", "Report source Hz, retained Hz, filter samples and support seconds, static acceleration window, feature duration and stride separately.", ["feature_definitions.csv"]),
 20: ("Author input", "Supply annotator numbers/training, agreement protocol, synchronization procedure and measured timing uncertainty.", ["config.json"]),
 21: ("Analysis available", "Use accuracy = correct predictions / all predictions. Replace the equation and regenerate reported values from the final confusion matrix.", ["metrics_summary.json"]),
 22: ("Analysis available", "Report class metrics, averaging rules, eligible AUC classes and per-animal variability; qualify conditional bootstrap intervals.", ["metrics_summary.json", "metrics_per_class.csv", "metrics_per_animal.csv"]),
 23: ("Optional analysis", "If requested, enable held-out sensor-family permutation importance; report signed recall drops and the positive-only normalization rule. It is not the historical SHAP statistic.", ["importance_raw.csv", "importance_normalised.csv"]),
 24: ("Figure/text decision", "Regenerate Figure 3 from the chosen documented importance method and make class-specific claims agree with the figure.", ["importance_raw.csv", "importance_normalised.csv"]),
 25: ("Measured comparison", "Compare prespecified configurations on the same hardware and workload; these single-run timings do not establish a 100-fold speedup or hardware requirement.", ["timings.csv", "environment.json"]),
 26: ("Text decision", "Replace the blanket >0.94 precision/recall claim with actual class-specific estimates from the completed evaluation.", ["metrics_per_class.csv"]),
 27: ("Text decision", "State the configurations actually evaluated, including 0.1 s if used, and avoid claiming every metric changes monotonically.", ["config.json"]),
 28: ("Text decision", "Define feature window duration and stride before the Results, independently of acquisition and export frequency.", ["feature_definitions.csv"]),
 29: ("Text decision", "Describe the specific multisensor red-deer contribution and acknowledge prior classifier comparisons, including XGBoost.", []),
 30: ("Text decision", "Describe HMMs as latent-state sequence models whose use of labels depends on the fitting procedure.", []),
 31: ("Editorial audit", "Verify every in-text citation and reference against the final manuscript and journal style; repair unresolved cross-references.", []),
 32: ("Author input", "Explain recollaring, replacements, collar placement and calibration changes for each individual.", ["config.json"]),
}


def _additional_review_outputs(result: dict, out: Path, *, demo: bool) -> list[str]:
    """Freeze the source audit without treating generated evidence as acceptance."""
    source = Path(__file__).parent / "additional_review_items.json"
    if not source.is_file():
        return []
    findings = json.loads(source.read_text(encoding="utf-8"))
    original = {item["id"]: item for item in result.get("reviewer_readiness", [])}
    checklist = []
    for item in findings.get("items", []):
        related = item.get("related_review_ids", [])
        evidence = sorted({name for key in related for name in original.get(key, {}).get("evidence", [])})
        checklist.append({"id": item["id"], "number": item["number"], "title": item["title"],
            "classification": item.get("classification"), "easy_summary": item.get("easy_summary"),
            "source": item.get("source", {}), "related_review_ids": related,
            "editIds": item.get("editIds", []), "pending_author_facts": item.get("pending_author_facts", []),
            "state": "Synthetic demonstration and pending author review" if demo else "Pending author review",
            "decision": "pending", "evidence": evidence,
            "remaining": item.get("implementation_note", "Review the proposed wording and actual evidence before accepting this request.")})
    write_json(out / "additional_review_findings.json", findings)
    write_json(out / "additional_review_readiness.json", {"demo": demo,
        "source_catalog_sha256": digest(source),
        "note": "22 additional Reviewer 1 comments are distinct from 32 editor comments and four author replies. Every editorial decision remains pending. The companion HTML preserves shared paragraph decisions separately.",
        "items": checklist})
    result["additional_reviewer_readiness"] = checklist
    result["additional_review_source_sha256"] = digest(source)
    return ["additional_review_findings.json", "additional_review_readiness.json"]


def add_review_outputs(result: dict, config: dict, out: Path, *, demo: bool) -> None:
    items = json.loads((Path(__file__).parent / "review_items.json").read_text(encoding="utf-8"))
    checklist = []
    reconstructed = config.get("timestamp_policy") == "uniform_within_second"
    for item in items:
        state, remaining, candidates = FOLLOW_UP[item["number"]]
        if reconstructed and item["number"] in {4, 5, 7, 19, 20, 28}:
            remaining += " This run uses disclosed t+rank/n assumed timestamps, variable exported rows per second and nominal row-thinning settings; it does not establish measured fixed-rate acquisition or fixed physical SG support."
            candidates = [*candidates, "timestamp_reconstruction_audit.json"]
        if item["number"] in {8, 9, 11} and len(config["models"]) < 2:
            state = "Additional comparison"
        if item["number"] in {23, 24} and not config["importance"]["enabled"]:
            state = "Optional analysis not run"
        evidence = [name for name in candidates if (out / name).exists()]
        if demo and state in {"Analysis available", "Measured comparison", "Optional analysis"}:
            state = "Synthetic demonstration only"
        checklist.append({**item, "state": state, "decision": "pending", "evidence": evidence, "remaining": remaining})
    write_json(out / "reviewer_readiness.json", {"demo": demo, "note": "No reviewer item is automatically accepted or closed. Review the evidence and decide in the manuscript decision interface.", "items": checklist})
    result["reviewer_readiness"] = checklist
    extra_outputs = _additional_review_outputs(result, out, demo=demo)
    f, v, t = config["features"], config["validation"], config["tuning"]
    flags = effective_sensor_flags(config)
    sensor_text = ("Magnetometer-derived features were included." if flags["include_magnetometer"] else "All magnetometer-derived predictors were excluded.")
    vedba_text = ("VeDBA was recomputed from dynamic acceleration after the configured row thinning and any enabled filtering." if flags["include_vedba"] else "VeDBA was neither computed nor included as a predictor.")
    smoothing_text = ("Savitzky–Golay filtering was disabled (configured length: one sample)." if f["smoothing_samples"] == 1 else
        f"Savitzky–Golay filtering used {f['smoothing_samples']} retained samples and polynomial order {f['smoothing_polyorder']} where a continuous processing segment contained sufficient samples.")
    static_text = (f"The separate centered static-acceleration estimate used {f['static_window_seconds']} s." if flags["include_vedba"] or f["include_pose"] else "No static-acceleration estimate was needed because both VeDBA and pose features were disabled.")
    temporal_text = (f"Temporal validation used label-independent fixed intervals of {v['block_seconds']} s within each continuous animal/session recording, with a separate {v['gap_seconds']} s training exclusion around held-out blocks. These intervals were not asserted to be observed independent behavioral bouts." if v["strategy"] == "blocked_time" else
        "LOOCV over individual animals held every eligible record from one animal outside both training and tuning in each outer fold. The configured temporal-block length was not applied to the animal holdout assignment." if v["strategy"] == "leave_one_animal_out" else
        "Complete animals were assigned to distinct training and test folds; the configured temporal-block length was not applied to this grouped animal assignment.")
    isolation_text = ("The saved partition-isolation record documents the checks performed by this run; it cannot certify processing that happened before import." if (out / "partition_isolation.json").exists() else
        "This run has no saved record of the newer partition-isolation checks. Report regeneration cannot retrospectively establish those checks or certify processing that happened before import.")
    summary = result["summary"]
    study = "SYNTHETIC DEMONSTRATION. These numbers are not manuscript results.\n\n" if demo else "DRAFT FOR AUTHOR REVIEW. Verify acquisition and annotation provenance before use.\n\n"
    raw = config["input_stage"] == "raw"
    intro = ("Input was declared to be raw sensor data. This declaration still requires acquisition-provenance confirmation." if raw else
             "Input was declared preprocessed. Earlier processing may have crossed validation boundaries; this evaluation does not establish fully raw, leakage-free preprocessing.")
    timing_text = ("Subsecond timestamps were explicitly assigned as t + rank/n within each biological-animal/true-session/source-second bucket, using the actual exported row count n and original within-bucket CSV order. Source backsteps were then sorted chronologically. Repeated and overlapping records and their existing labels were retained, with exact source lines disclosed in `timestamp_reconstruction_audit.json` and its CSV files. These are assumed times, not recovered subsecond measurements or verified fixed-rate acquisition. Entire source seconds stay in one train/test/inner-validation/embargo partition."
                   if reconstructed else "")
    frequency_text = (f"The nominal acquisition/target settings were {config['sampling_hz']}/{f['target_hz']} Hz and specify an optional row-thinning ratio, not a measured retained frequency. Feature windows use reconstructed elapsed time and variable actual sample counts. Any enabled sample-index Savitzky–Golay filtering has variable physical duration; any centered static estimate uses the reconstructed clock."
                      if reconstructed else f"The configured acquisition frequency was {config['sampling_hz']} Hz; retained samples were processed at {f['target_hz']} Hz.")
    strategy = {"leave_one_animal_out": "leave-one-animal-out cross-validation", "stratified_group": "stratified group cross-validation with complete animals held out", "blocked_time": "blocked-time cross-validation with whole recording blocks held out"}[v["strategy"]]
    context_text = ("This exploratory context_v1 representation retained the 49 local features and added 55 sensor-context features over centered 3-, 10- and 30-second neighborhoods, giving 104 candidate columns. Only the new context summaries were duration weighted; the existing local statistics, static estimator and sample-index filtering retained their definitions. Context included earlier and later sensor observations, so this is offline classification rather than real-time one-second latency. Within data retained by the unchanged Other policy, neighboring behavior labels and annotation bouts did not define context. Continuous recording and partition boundaries clipped context; coverage and full filter support were audit metadata, not predictors. The one-second interval denotes the target and output resolution, not the full predictor-support duration."
                    if f.get("multitemporal", "off") == "context_v1" else "")
    window_role = "Target windows" if context_text else "Feature windows"
    text = f"""# Run-specific Methods and Results draft

{study}## Input and validation

{intro} The imported table contained {summary.get('row_count')} rows from {summary.get('animal_count')} distinct animal identifiers. Animal identity, timestamps, recording identifiers and behavior labels were excluded from the predictor matrix. The input file is identified by SHA256 `{summary.get('input_sha256')}`.

{timing_text}

Performance was evaluated using {strategy}, with {summary.get('outer_folds')} outer folds. Original sensor rows were partitioned before new signal filtering and feature calculation. New processing was confined to continuous segments within each animal, recording session and validation partition. Hyperparameters were selected exclusively inside the outer training partitions using grouped inner validation and {t['trials']} trials per selected algorithm, optimizing {t['metric']}. Outer-test outcomes were not used by this algorithm to choose hyperparameters.

{temporal_text} {isolation_text}

## Feature construction

{frequency_text} {window_role} spanned {f['window_seconds']} s with a stride of {f['stride_seconds']} s. {smoothing_text} {static_text} {vedba_text} The supplied VeDBA column was not used. {sensor_text} Feature set: {f['feature_set']}; sensor-frame pitch/roll enabled: {f['include_pose']}. Candidate feature formulas and minimum actual sample counts for their statistics are in `feature_definitions.csv`; actual per-window availability and training-column selection remain separate.

{context_text}

Other-label policy was `{config['other_policy']}` and transition-window policy was `{f['transition_policy']}`. Undefined higher moments were missing; columns entirely undefined in training were removed and remaining missing features used training-only median imputation. Report these rules and all exclusions together with the final animal/class/bout support.

## Results to verify

"""
    for name, record in result["models"].items():
        pooled = record["pooled"]
        text += f"- {name}: {pooled['n_windows']} held-out windows; accuracy {pooled['accuracy']:.6f}; macro F1 {pooled['macro_f1']:.6f}. Per-class estimates and the complete confusion matrix are in `metrics_summary.json`.\n"
    text += """
Macro F1 averages classes present in the evaluated data. One-versus-rest ROC AUC and average precision require both positives and negatives and their eligible class counts are reported. Undefined metrics remain missing. Accuracy is the sum of the confusion-matrix diagonal divided by its total. Interval estimates resample entire animals' fixed held-out predictions and are conditional on the fitted models; they do not include model-refitting uncertainty. The observed animals provide limited independent replication; report their actual number and shared herd/site conditions. No naive repeated-fold significance test was performed.

## Required author completion

Supply the video/annotation selection denominators, inclusion/exclusion flow, annotators and agreement, synchronization uncertainty, sensor units/calibration, recollaring details and site/sex/deployment scope. Inspect rare-class errors and per-animal support before writing ecological conclusions. Compare the prespecified temporal and sensor-feature configurations separately without selecting them on outer test performance. Report measured runtimes with their workload and hardware. Archive the final release and insert its real DOI only after deposit.

The interactive manuscript review contains exact original passages and proposed revisions. Its accept/reject decisions are human editorial decisions and do not certify that missing analyses or author confirmations have been completed.
"""
    (out / "methods_results_draft.md").write_text(text, encoding="utf-8")
    for name in ("reviewer_readiness.json", "methods_results_draft.md", *extra_outputs):
        path = out / name
        result["artifacts"].append({"filename": name, "label": name, "size_bytes": path.stat().st_size, "sha256": digest(path)})
