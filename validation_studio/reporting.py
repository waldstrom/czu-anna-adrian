"""Connect completed computations to explicit, still-pending author decisions."""
from __future__ import annotations

import json
from pathlib import Path

from .runtime import digest, write_json


# A software implementation is not a journal-review decision. Each item keeps
# its human decision pending and states the remaining data or editorial work.
FOLLOW_UP = {
 1: ("Release action", "Confirm reviewer access; archive the exact code, data, labels, environment and chosen deployment package. Add the DOI only after it exists.", ["environment.json", "pipeline_manifest.json"]),
 2: ("Analysis available", "Review unseen-animal results and class support. Blocked-time validation answers a different question and does not replace animal holdouts.", ["split_summary.json", "predictions_oof.csv"]),
 3: ("Analysis available", "Check the inner-fold trial log and report the prespecified search spaces and trial budget.", ["tuning_trials.csv", "split_summary.json"]),
 4: ("Provenance check", "Confirm that the input was not smoothed across partitions before import. Earlier preprocessing cannot be undone.", ["audit.json", "feature_definitions.csv", "split_manifest.csv"]),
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
 16: ("Additional comparison", "Run matched combined, acceleration-only and magnitude-feature analyses. Heading confounding remains a hypothesis, not a demonstrated cause.", ["config.json", "metrics_per_class.csv"]),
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


def add_review_outputs(result: dict, config: dict, out: Path, *, demo: bool) -> None:
    items = json.loads((Path(__file__).parent / "review_items.json").read_text(encoding="utf-8"))
    checklist = []
    for item in items:
        state, remaining, candidates = FOLLOW_UP[item["number"]]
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
    f, v, t = config["features"], config["validation"], config["tuning"]
    summary = result["summary"]
    study = "SYNTHETIC DEMONSTRATION. These numbers are not manuscript results.\n\n" if demo else "DRAFT FOR AUTHOR REVIEW. Verify acquisition and annotation provenance before use.\n\n"
    raw = config["input_stage"] == "raw"
    intro = ("Input was declared to be raw sensor data. This declaration still requires acquisition-provenance confirmation." if raw else
             "Input was declared preprocessed. Earlier processing may have crossed validation boundaries; this evaluation does not establish fully raw, leakage-free preprocessing.")
    strategy = {"leave_one_animal_out": "leave-one-animal-out cross-validation", "stratified_group": "stratified group cross-validation with complete animals held out", "blocked_time": "blocked-time cross-validation with whole recording blocks held out"}[v["strategy"]]
    text = f"""# Run-specific Methods and Results draft

{study}## Input and validation

{intro} The imported table contained {summary.get('row_count')} rows from {summary.get('animal_count')} distinct animal identifiers. Animal identity, timestamps, recording identifiers and behavior labels were excluded from the predictor matrix. The input file is identified by SHA256 `{summary.get('input_sha256')}`.

Performance was evaluated using {strategy}, with {summary.get('outer_folds')} outer folds. Original sensor rows were partitioned before new signal filtering and feature calculation. New processing was confined to continuous segments within each animal, recording session and validation partition. Hyperparameters were selected exclusively inside the outer training partitions using grouped inner validation and {t['trials']} trials per selected algorithm, optimizing {t['metric']}. Outer-test outcomes were not used by this algorithm to choose hyperparameters.

## Feature construction

The configured acquisition frequency was {config['sampling_hz']} Hz; retained samples were processed at {f['target_hz']} Hz. Feature windows spanned {f['window_seconds']} s with a stride of {f['stride_seconds']} s. Savitzky–Golay filtering used {f['smoothing_samples']} retained samples and polynomial order {f['smoothing_polyorder']} (a length of one disables filtering). The separate centered static-acceleration estimate used {f['static_window_seconds']} s. VeDBA was recomputed after subsampling and filtering; the supplied VeDBA column was not used. Feature set: {f['feature_set']}; sensor-frame pitch/roll enabled: {f['include_pose']}. All formulas and the statistics actually available at this window size are in `feature_definitions.csv`.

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
    for name in ("reviewer_readiness.json", "methods_results_draft.md"):
        path = out / name
        result["artifacts"].append({"filename": name, "label": name, "size_bytes": path.stat().st_size, "sha256": digest(path)})
