"""Run-bound manuscript decisions with exact source passages and measured facts.

This module does not fit models, infer missing author facts, or accept a review
comment. It reads a completed frozen analysis, verifies the recorded artifacts,
and prepares editable Methods/Results wording alongside all 54 review records.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
from urllib.parse import quote, urlsplit

from .features import effective_sensor_flags
from .publication_metadata import author_facts_and_stages
from .runtime import digest, read_json


PACKAGE = Path(__file__).resolve().parent
DEMO = "SYNTHETIC DEMONSTRATION — NOT STUDY EVIDENCE"
UNCERTAINTY = (
    "These animal-cluster intervals are conditional on fixed out-of-fold predictions "
    "and the observed animals. They omit model-refitting uncertainty, do not remove "
    "shared-herd/site dependence, and are not multiplicity-adjusted inference."
)


class ManuscriptReviewError(ValueError):
    """Incomplete, inconsistent or stale evidence cannot produce a study draft."""


class _EmbeddedReview(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.active = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "review-data":
            self.active = True

    def handle_data(self, data):
        if self.active:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.active = False


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _publication_semantics(value):
    """Ignore report clock metadata, while retaining captions and file hashes."""
    volatile = {"generated_at", "generated_utc", "created_at", "created_utc",
                "publication_generated_at", "rendering_seconds", "publication_seconds"}
    if isinstance(value, dict):
        return {key: _publication_semantics(item) for key, item in value.items() if key not in volatile}
    if isinstance(value, list):
        return [_publication_semantics(item) for item in value]
    return value


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _fmt(value, places=4, *, percent=False):
    value = _number(value)
    if value is None:
        return "not estimable / not recorded"
    if percent:
        return f"{100 * value:.2f}%"
    return f"{value:.{places}f}"


def _count(value):
    value = _number(value)
    return f"{int(value):,}" if value is not None and value.is_integer() else "not recorded"


def _label(model):
    return {"xgboost": "XGBoost", "random_forest": "Random Forest"}.get(model, str(model))


def _interval(interval, *, percent=False):
    if not isinstance(interval, dict):
        return "no conditional interval recorded"
    low, high = _number(interval.get("lower")), _number(interval.get("upper"))
    if low is None or high is None:
        return "no conditional interval recorded"
    level = _number(interval.get("level", interval.get("interval_level", .95)))
    heading = f"{100 * level:g}% " if level is not None else ""
    return heading + "conditional interval " + _fmt(low, percent=percent) + "–" + _fmt(high, percent=percent)


def _safe_path(root, relative, *, required=False):
    root = Path(root).resolve()
    path = (root / str(relative)).resolve()
    if not path.is_relative_to(root):
        raise ManuscriptReviewError("An analysis artifact path escapes its saved run.")
    if required and not path.is_file():
        raise ManuscriptReviewError("Required analysis artifact is missing: " + str(relative))
    return path


def _csv(root, filename):
    path = _safe_path(root, filename)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        # csv keeps literal identifiers such as 001 and NA, unlike inferred CSV dtypes.
        return list(csv.DictReader(stream))


def _truth(value):
    return value is True or isinstance(value, str) and value.lower() == "true"


def _sum_complete(rows, field):
    values = [_number(row.get(field)) for row in rows]
    return sum(values) if values and all(v is not None for v in values) else None


def _catalogs():
    original_path = PACKAGE / "static" / "revision-review.html"
    parser = _EmbeddedReview()
    parser.feed(original_path.read_text(encoding="utf-8"))
    original = json.loads("".join(parser.parts))
    additional_path = PACKAGE / "additional_review_items.json"
    additional = read_json(additional_path)
    if len(original.get("comments", [])) != 32 or len(additional.get("items", [])) != 22:
        raise ManuscriptReviewError("The complete 32 + 22 comment catalogs are required.")
    return original, additional, {"original_review_data_sha256": _canonical_hash(original),
        "additional_review_data_sha256": digest(additional_path),
        "original_manuscript_sha256": original.get("manuscriptSha256")}


def _publication_links(publication, out, run_id):
    """Only link files that exist and still match their publication fingerprints."""
    checksums = {item.get("path"): item.get("sha256") for item in publication.get("files", [])}
    links = []
    for group, kind in [("figures", "figure"), ("tables", "table")]:
        for item in publication.get(group, []):
            files = item.get("files") or item.get("formats") or {}
            order = ["html", "csv", "md", "tex"] if kind == "table" else ["png", "svg", "pdf"]
            chosen = next((files[key] for key in order if files.get(key)), None)
            available = bool(chosen and item.get("status") == "generated")
            checksum = None
            if available:
                path = _safe_path(out, chosen)
                available = path.is_file()
                if available:
                    checksum = digest(path)
                    expected = checksums.get(chosen)
                    if expected and checksum != expected:
                        raise ManuscriptReviewError("A publication artifact changed: " + chosen + ". Regenerate and verify the report before drafting.")
            encoded = quote(str(chosen), safe="/") if chosen else None
            is_viewable = chosen and Path(chosen).suffix.lower() in {".html", ".png", ".svg", ".pdf", ".jpg", ".jpeg", ".txt"}
            url = (f"/api/runs/{quote(run_id, safe='')}/{'view' if is_viewable else 'files'}/{encoded}") if available else None
            source_run = item.get("source_run")
            scenario_id = Path(source_run).name if source_run else None
            qualifier = " [saved scenario: " + scenario_id + "]" if scenario_id else ""
            links.append({"id": item["id"], "title": item.get("title", item["id"]) + qualifier,
                "label": item["id"] + " · " + item.get("title", "") + qualifier,
                "kind": kind, "status": "generated" if available else "pending",
                "filename": chosen, "path": chosen, "url": url,
                "download_url": f"/api/runs/{quote(run_id, safe='')}/files/{encoded}" if available else None,
                "sha256": checksum, "scenario_id": scenario_id, "source_run": source_run,
                "reviewer_ids": item.get("reviewer_ids", []), "reason": item.get("reason"),
                "caption": item.get("caption", ""), "formats": files})
    return links


def _artifact_link(run_id, out, relative, title=None, scenario_id=None):
    path = _safe_path(out, relative)
    available = path.is_file()
    url = f"/api/runs/{quote(run_id, safe='')}/files/{quote(str(relative), safe='/')}" if available else None
    return {"id": str(relative), "title": title or path.name, "label": title or path.name,
        "kind": "artifact", "status": "generated" if available else "pending", "filename": str(relative),
        "path": str(relative), "url": url, "download_url": url, "scenario_id": scenario_id,
        "sha256": digest(path) if available else None, "reviewer_ids": []}


def _model_metrics(record):
    output = []
    for model, value in record.get("metrics", record.get("models", {})).items():
        pooled = value.get("pooled", {})
        intervals = value.get("bootstrap", {}).get("intervals", {})
        output.append({"model": model, **{key: pooled.get(key) for key in
            ["n_windows", "accuracy", "macro_f1", "mcc", "kappa", "auc_ovr_macro", "average_precision_macro", "auc_eligible_classes"]},
            "accuracy_interval": intervals.get("accuracy"),
            "macro_f1_interval": intervals.get("macro_f1"),
            "per_class": pooled.get("per_class", []), "per_animal": value.get("per_animal", []),
            "confusion_matrix": pooled.get("confusion_matrix", {}),
            "averaging": pooled.get("averaging"), "bootstrap": value.get("bootstrap", {})})
    return output


def _result_sentences(record, *, include_classes=False):
    sentences = []
    for model in _model_metrics(record):
        sentences.append(
            f"{_label(model['model'])} was evaluated on {_count(model.get('n_windows'))} retained held-out windows. "
            f"Accuracy was {_fmt(model.get('accuracy'), percent=True)} "
            f"({_interval(model.get('accuracy_interval'), percent=True)}), macro F1 {_fmt(model.get('macro_f1'))} "
            f"({_interval(model.get('macro_f1_interval'))}), MCC {_fmt(model.get('mcc'))}, "
            f"Cohen’s kappa {_fmt(model.get('kappa'))}, macro one-versus-rest AUC {_fmt(model.get('auc_ovr_macro'))}, "
            f"and macro average precision {_fmt(model.get('average_precision_macro'))}. "
            f"The AUC average included {_count(model.get('auc_eligible_classes'))} eligible classes."
        )
        if include_classes:
            for row in model["per_class"]:
                sentences.append(f"{_label(model['model'])}, {row['label']}: support {_count(row.get('support'))} windows "
                    f"from {_count(row.get('animals'))} animals and {_count(row.get('bouts'))} annotation label runs; "
                    f"precision {_fmt(row.get('precision'))}, recall {_fmt(row.get('recall'))}, F1 {_fmt(row.get('f1'))}, "
                    f"AUC {_fmt(row.get('auc_ovr'))}, average precision {_fmt(row.get('average_precision'))}.")
    return " ".join(sentences)


def _pending_facts(metadata, audit, config):
    facts, stages = author_facts_and_stages(metadata, audit, config)
    result = []
    for fact in facts:
        if str(fact.get("status", "")).startswith("pending"):
            result.append({"id": "author:" + str(fact["field"]), "field": fact["field"],
                "status": "pending_author_fact", "detail": fact.get("detail") or "Not supplied in the selected run's author records.",
                "value": fact.get("value"), "source": "author_metadata/metadata.json"})
    for field, detail in [
        ("raw_acquisition_provenance", "Confirm the actual acquisition/export/filtering history. Imported preprocessed signals may already mix information across evaluation boundaries."),
        ("native_sample_rate_and_time_order", "Confirm native acquisition frequency and sample timing/order from recording provenance. Column names and a configured frequency do not establish a verified subsecond time series."),
        ("animal_identity_and_deployment", "Confirm that animal_id identifies the biological individual across logger reuse, replacement and sessions; a logger prefix is not proof of animal identity."),
        ("archive_and_reviewer_access", "Verify reviewer access and a versioned archive of the exact code, labels, data and trained package; a supplied URL or DOI is not an access check."),
    ]:
        result.append({"id": "author:" + field, "field": field, "status": "pending_author_verification", "detail": detail})
    return result, facts, stages


def _sections(primary, selected, analysis, out, metadata, demo):
    """Construct every quantitative sentence from selected saved measurements."""
    record, config, folder = primary["result"], primary["config"], primary["folder"]
    summary, f, v = record.get("summary", {}), config["features"], config["validation"]
    audit = read_json(folder / "audit.json", {})
    if audit.get("ok") is False or audit.get("errors"):
        raise ManuscriptReviewError("The selected saved dataset audit contains blocking errors; no completed study draft can be populated from it.")
    flags = effective_sensor_flags(config)
    models = _model_metrics(record)
    definitions = _csv(folder, "feature_definitions.csv")
    trials = _csv(folder, "tuning_trials.csv")
    timings = _csv(folder, "timings.csv")
    isolation = read_json(folder / "partition_isolation.json", {})
    pending, author_facts, stages = _pending_facts(metadata, audit, config)
    text = {}
    study = {**(config.get("metadata") or {}), **(metadata.get("study") or {})}
    sampling_confirmed = study.get("sampling_hz_confirmed") is True
    raw_confirmed = study.get("raw_column_provenance_confirmed") is True
    uniform_second = config.get("timestamp_policy") == "uniform_within_second"
    reconstructed = summary.get("timestamp_reconstructed", audit.get("summary", {}).get("timestamp_reconstructed")) is True
    rate_qualification = ("The supplied author metadata confirms that rate; the manuscript still requires its acquisition record."
                          if sampling_confirmed else "This rate is declared in the configuration and is not confirmed by the supplied author metadata.")
    identity = audit.get("identity", {})
    if identity.get("policy", config.get("animal_id_policy", "literal")) == "logger_individual_suffix":
        identity_text = " Grouped validation used the DT individual suffix of each source ID. Logger prefixes and original IDs were retained as hardware/provenance metadata, and hardware changes separated processing sessions. The identity crosswalk does not independently verify the biological assignment."
    else:
        identity_text = " Grouped validation used the literal animal identifiers; their correspondence to biological individuals requires deployment records."
    animal_ids = [str(row["animal_id"]) for row in audit.get("animals", [])]
    text["input"] = (
        f"The selected input contained {_count(summary.get('row_count'))} sensor rows from "
        f"{_count(summary.get('animal_count'))} distinct animal identifiers. Dividing the imported row count by the configured "
        f"{config['sampling_hz']:g} Hz gives a nominal sample-count duration of {_fmt(summary.get('labelled_hours'), 3)} h; "
        f"after the configured label exclusion, the corresponding nominal duration was {_fmt(summary.get('modelling_hours'), 3)} h before feature-window exclusions. "
        + rate_qualification + " These are rate-dependent sensor-sample durations, not verified elapsed recording or camera-observation hours; "
        "they do not reconstruct available camera-hours, focal-animal observation-hours or missing annotation history. "
        "Animal identifiers, logger metadata, session identifiers, timestamps and behavior labels were excluded from the predictor matrix." + identity_text
    )
    if uniform_second:
        text["input"] = (f"The selected input contained {_count(summary.get('row_count'))} sensor rows from {_count(summary.get('animal_count'))} distinct animal identifiers. "
            f"Assigning each row 1/n of its original animal/session/second gives {_fmt(summary.get('labelled_hours'),3)} h of reconstructed sensor duration; "
            f"{_fmt(summary.get('modelling_hours'),3)} h remained after the configured label exclusion and before feature-window exclusions. "
            f"The separate row-count total at the nominal {config['sampling_hz']:g} Hz was {_fmt(summary.get('nominal_sample_hours'),3)} h. "
            "Neither duration is independently measured observation time or equivalent camera/focal-animal hours. " + rate_qualification
            + " Animal, logger, session, timestamp and behavior metadata were excluded from predictors." + identity_text
            + " User-authorized subsecond timestamps were assigned as t + rank/n within each original animal/session/whole-second bucket, using its actual exported row count and original within-bucket CSV order. "
            "Old source backsteps were sorted chronologically after this assignment. Repeated/overlapping records and their labels were retained and their exact source lines disclosed in the timestamp audit. "
            "This reconstructs an assumed timeline; it does not recover measured subsecond times, prove a fixed native sampling rate or resolve conflicting annotations. Entire source seconds remain atomic across training, testing, inner validation and embargo partitions.")
    elif reconstructed:
        text["input"] += (" Subsecond timestamps were explicitly reconstructed from complete whole-second buckets using the declared native sample count and original row order. "
            "This assumes equally spaced, complete and correctly ordered native samples; it is not an independent measurement of subsecond timing accuracy.")
    strategy = v["strategy"]
    if strategy == "leave_one_animal_out":
        strategy_text = f"Leave-one-animal-out validation used {_count(summary.get('outer_folds'))} outer folds, holding all eligible records of one animal outside training and hyperparameter selection in each fold."
    elif strategy == "stratified_group":
        strategy_text = f"Stratified group validation used {_count(summary.get('outer_folds'))} outer folds with complete animals assigned to training or testing."
    else:
        strategy_text = (
            f"Blocked-time validation used {_count(summary.get('outer_folds'))} outer folds with fixed "
            f"{v['block_seconds']:g}-s intervals anchored within each continuous animal/session segment and a separate "
            f"{v['gap_seconds']:g}-s training embargo around held-out intervals. "
            "These are annotation-independent time groups, not verified biological bouts. The same animals can occur in training and testing; this estimates transfer to held-out periods within represented animals, not unseen-animal performance."
        )
    inner_counts = [len(fold.get("inner_folds", [])) for fold in record.get("folds", []) if fold.get("inner_folds")]
    inner_text = (f"Actual saved inner-fold counts ranged from {min(inner_counts)} to {max(inner_counts)} per outer fold."
                  if inner_counts else "The configured inner-fold count was " + str(v["inner_splits"]) + "; this saved result does not contain inner-fold summaries.")
    text["validation"] = strategy_text + " " + inner_text + " Outer scores were not used by the recorded pipeline to select model hyperparameters. Selecting a configuration after seeing these scores would still require independent confirmation."
    text["prediction_resolution"] = (f"The retained predictions summarize {f['window_seconds']:g}-s feature windows spaced at "
        f"{f['stride_seconds']:g}-s intervals. Repeating a window prediction at a finer output interval does not create independently evaluated subwindow behavior estimates.")
    context_text = ("The exploratory context_v1 representation retained the 49 local features and added 55 duration-weighted sensor-context features over centered 3-, 10- and 30-second neighborhoods (104 candidate columns). The local statistics, static estimator and sample-index filtering remained unchanged. Earlier and later sensor observations supplied offline context; the one-second target does not describe the full predictor-support duration or real-time latency. Within the input retained by the unchanged Other policy, neighboring labels and annotation bouts did not define context. Recording and partition boundaries clipped context, and available duration and full processing support remained audit metadata rather than predictors."
                    if f.get("multitemporal", "off") == "context_v1" else "")
    if context_text:
        text["prediction_resolution"] = ("Behavioral targets and outputs remained one second apart. Predictors also used centered 3-, 10- and 30-second sensor contexts, plus the contributing filter support. This is offline classification, not real-time one-second latency. Neighboring outputs share context and are not independent observations.")
    if isolation.get("outer"):
        outer_checks = isolation["outer"]
        passed = all(row.get("raw_split", {}).get("passed") and row.get("training_features", {}).get("passed")
                     and row.get("test_features", {}).get("passed") for row in outer_checks)
        inner_checks = [inner for row in outer_checks for inner in row.get("inner", [])]
        passed = passed and all(inner.get("within_outer_training") and inner.get("raw_split", {}).get("passed")
            and inner.get("training_features", {}).get("passed") and inner.get("validation_features", {}).get("passed")
            for inner in inner_checks)
        operations = (["Savitzky–Golay smoothing"] if f["smoothing_samples"] > 1 else [])
        if flags["include_vedba"] or f.get("include_pose"):
            operations.append("centered static-acceleration estimation")
        operations.append("feature calculation")
        text["isolation"] = (
            f"The saved isolation record contains {len(outer_checks)} outer and {len(inner_checks)} nested inner partition checks; "
            + ("their recorded raw-row/group and processing-support checks passed. " if passed else "not all checks are recorded as passed, so a complete isolation claim is not supported. ")
            + "Enabled new operations (" + ", ".join(operations) + ") were confined to the assigned continuous partition runs. These checks cannot certify or undo processing that occurred before import."
        )
    else:
        text["isolation"] = "This saved run has no executed partition-isolation record. The configured partition-local design must not be presented as a retrospectively verified support check; upstream processing remains unverified."
    raw_text = "raw, according to the supplied declaration" if config["input_stage"] == "raw" else "previously processed"
    sensor_text = ("Magnetometer predictors were included." if flags["include_magnetometer"] else "Magnetometer predictors were excluded.")
    vedba_text = ("VeDBA was recomputed after retained-rate filtering as the Euclidean norm of acceleration minus its centered local static estimate; the supplied legacy VeDBA column was ignored."
                  if flags["include_vedba"] else "VeDBA was neither computed nor included, and the supplied legacy VeDBA column was ignored.")
    static_text = (f"Static acceleration used a centered {f['static_window_seconds']:g}-s local mean."
                   if flags["include_vedba"] or f.get("include_pose") else "No static-acceleration estimate was required because VeDBA and pose features were disabled.")
    smoothing_text = (f"Savitzky–Golay filtering used {f['smoothing_samples']} retained samples, polynomial order {f['smoothing_polyorder']} and nominal N/f support {f['smoothing_samples']/f['target_hz']:g} s."
                      if f["smoothing_samples"] > 1 else "Additional Savitzky–Golay smoothing was disabled.")
    if uniform_second and f["smoothing_samples"] > 1:
        smoothing_text = (f"Savitzky–Golay filtering used {f['smoothing_samples']} retained sample indices and polynomial order {f['smoothing_polyorder']}. "
            "Its physical duration varies with reconstructed within-second row density; the nominal N/f value is not measured fixed-time support.")
    window_count_text = ("with variable actual retained sample counts recorded per window" if uniform_second else
                         f"containing {round(f['window_seconds']*f['target_hz'])} retained samples")
    rate_text = (f"The nominal native/target settings were {config['sampling_hz']:g}/{f['target_hz']:g} Hz and specify a row-thinning ratio of {config['sampling_hz']/f['target_hz']:g}; they do not establish actual native or retained frequency. "
                 if uniform_second else f"The specified native sampling rate was {config['sampling_hz']:g} Hz and the retained rate was {f['target_hz']:g} Hz. ")
    pose_text = ("Sensor-frame pitch and roll were included; anatomical interpretation requires verified collar-axis calibration."
                 if f.get("include_pose") else "Pitch and roll were not included.")
    stats = list(dict.fromkeys(row.get("formula") for row in definitions if row.get("formula")))
    definitions_text = (str(len(definitions)) + " candidate feature definitions in the saved feature table"
                        if definitions else "an unavailable candidate feature-definition count; no usable saved feature table was found")
    text["processing"] = (
        f"Input was declared {raw_text}. " + rate_text +
        f"Feature windows were {f['window_seconds']:g} s, {window_count_text}, with stride {f['stride_seconds']:g} s. "
        + smoothing_text + " " + static_text + " " + sensor_text + " " + vedba_text + " " + pose_text +
        f" The {f['feature_set']} representation has {definitions_text}. "
        "Columns entirely undefined in a training partition were removed; remaining missing features used that partition's training medians. "
        + ("Window boundaries and centered static means used reconstructed elapsed time, anchored to the segment's original whole-second start. Actual singleton windows populate means only; 2–3 samples allow mean/std/min/max and median/skewness/kurtosis require at least 4 samples. Missing statistics remain unavailable for training-only handling." if uniform_second else
           "One-sample windows contained means only; higher moments and duplicate summaries were not fabricated." if round(f["window_seconds"]*f["target_hz"]) == 1
           else "The exact available statistics, formulas, units and support are recorded in the feature-definition table.")
    )
    if f["target_hz"] < config["sampling_hz"]:
        text["processing"] += " Point subsampling occurred before newly applied filtering; no high-rate anti-alias filter or physical sensor/firmware response was reconstructed."
    if config["input_stage"] == "preprocessed":
        text["processing"] += " Prior processing cannot be reversed, so these findings do not establish a fully raw acquisition experiment or leakage-free upstream provenance."
    elif not raw_confirmed:
        text["processing"] += " Raw-column provenance was not confirmed in the supplied author metadata; column names and the raw setting do not establish that the imported signals are unfiltered."
    text["processing"] += " " + rate_qualification
    if context_text:
        text["processing"] += " " + context_text
    text["vedba"] = vedba_text + " " + static_text + " This describes the recorded revised pipeline; it does not establish which definition produced the historical exported VeDBA."
    text["features"] = (f"The saved artifacts contain {definitions_text} for "
        f"{f['window_seconds']:g}-s windows at the {'nominal row-thinning setting' if uniform_second else 'retained rate'} of {f['target_hz']:g} Hz. "
        f"Effective feature-family flags were magnetometry={flags['include_magnetometer']}, derived VeDBA={flags['include_vedba']}, sensor-frame pose={bool(f.get('include_pose'))}. "
        "Candidate definitions and training-selected columns are distinct; any entirely missing training columns were removed within that partition. "
        + ("Recorded statistics: " + "; ".join(stats) + "." if stats else "The source artifact does not provide a usable statistics list."))
    if context_text:
        text["features"] += " " + context_text
    trial_lines = []
    evaluation_trials = [row for row in trials if row.get("phase", "evaluation") == "evaluation"]
    for model in config["models"]:
        own = [row for row in evaluation_trials if row.get("model") == model]
        per_fold = defaultdict(int)
        for row in own:
            per_fold[str(row.get("outer_fold"))] += 1
        if per_fold:
            trial_lines.append(f"{_label(model)} has {len(own)} recorded evaluation trials, with {min(per_fold.values())}–{max(per_fold.values())} trials per recorded outer fold.")
        else:
            trial_lines.append(f"{_label(model)} was configured for {config['tuning']['trials']} trials per outer fold, but a usable trial history was not found.")
    text["tuning"] = ("Hyperparameter selection used grouped inner validation within each outer-training partition, optimizing "
        + str(config["tuning"]["metric"]) + ". " + " ".join(trial_lines)
        + " Inner objective values are selection scores, not independent outer-test performance. Final all-data fits, if present, are a separate deployment step and do not receive an independent test score from the fitting data.")
    text["metrics"] = (
        "Accuracy was the number of correct predictions divided by all retained held-out predictions. "
        "Class precision, recall, F1, one-versus-rest AUC and average precision were reported with observed support. "
        "Macro F1 averaged classes observed in the evaluated test set; AUC and average precision averaged classes with both positive and negative examples. "
        "MCC and Cohen’s kappa were also recorded. Undefined rates remain unavailable rather than zero. "
        "Pooled window metrics weight animals by their retained-window counts. " + UNCERTAINTY
    )
    text["results"] = _result_sentences(record) + " " + UNCERTAINTY
    text["classes"] = _result_sentences(record, include_classes=True) + " Annotation label runs are not verified independent biological events; absence of a class yields undefined class rates."
    rare_rows = []
    for model in models:
        for row in model["per_class"]:
            if str(row.get("label", "")).casefold() in {"running", "trotting", "sleeping"}:
                rare_rows.append(f"{_label(model['model'])}, {row['label']}: {_count(row.get('support'))} test windows, "
                    f"{_count(row.get('animals'))} contributing animals, precision {_fmt(row.get('precision'))}, "
                    f"recall {_fmt(row.get('recall'))} and F1 {_fmt(row.get('f1'))}.")
    text["rare"] = (" ".join(rare_rows) if rare_rows else "No running, trotting or sleeping class is present in the selected run's recorded class table.")
    text["rare"] += " These retained-window estimates do not alone establish event-level escape or short-bout detection. Class scarcity, transition exclusions, temporal support and annotation uncertainty must be considered separately; they do not identify a causal explanation for errors."
    per_animal_lines = []
    for model in models:
        values = [_number(row.get("accuracy")) for row in model["per_animal"]]
        values = [v for v in values if v is not None]
        if values:
            per_animal_lines.append(f"{_label(model['model'])} observed per-animal accuracy ranged from {_fmt(min(values), percent=True)} to {_fmt(max(values), percent=True)} across {len(values)} recorded animal estimates.")
    text["scope"] = " ".join(per_animal_lines) + " The sampled animal IDs do not establish independent sites or herds, and do not validate transfer to wild deployments, other sexes, collar placements, sensors or species. Animal identity across reused logger identifiers must be checked against deployment records."
    observed_classes = list(dict.fromkeys(str(row["label"]) for model in models for row in model["per_class"]
                                         if _number(row.get("support")) is not None and _number(row.get("support")) > 0))
    other_observed = any(value.casefold() == "other" for value in observed_classes)
    other_scope = ("Other had observed retained test support; that label does not itself establish a validated rejection mechanism for unseen behaviors."
                   if other_observed else "No Other class had observed retained test support, so the configured keep policy must not be reported as evidence that Other was evaluated.")
    text["other"] = (f"The revised run used Other policy '{config['other_policy']}' and transition-window policy '{f['transition_policy']}'. "
        f"The audit recorded {_count(summary.get('excluded_other_rows'))} Other rows excluded before feature extraction. "
        + ("Performance is conditional on the modeled non-Other label set; no unknown-behavior rejection ability was validated." if config["other_policy"] == "exclude"
           else other_scope)
        + " Classes with observed retained test support were: " + (", ".join(observed_classes) or "not recorded") + "."
        + " Transition-window exclusions and majority-label ties can reduce evaluated time. The exact retained class set and support are recorded with the metrics.")
    model_differences = []
    for comparison in record.get("paired_comparisons", []):
        for metric, effect in comparison.get("pooled_difference", {}).items():
            interval = comparison.get("conditional_bootstrap_intervals", {}).get(metric)
            if metric == "accuracy":
                value = _number(effect)
                amount = f"{100*value:.3f} percentage points" if value is not None else "not estimable"
                bounds = ""
                if interval and _number(interval.get("lower")) is not None and _number(interval.get("upper")) is not None:
                    bounds = f"; conditional interval {100*float(interval['lower']):.3f} to {100*float(interval['upper']):.3f} percentage points"
            else:
                amount, bounds = _fmt(effect), "; " + _interval(interval)
            model_differences.append(f"{_label(comparison['model_a'])} minus {_label(comparison['model_b'])}: {metric} difference {amount}{bounds}.")
    text["model_comparison"] = (" ".join(model_differences) + " The same held-out observations and animal resamples were used for each recorded paired comparison. No independent-fold t-test or p-value is inferred. " + UNCERTAINTY
        if model_differences else "A matched XGBoost/Random Forest comparison is not available in this selected run. A single-model score cannot establish superiority over an algorithm that was not evaluated on matching observations.")
    timing_lines, timing_summary = [], []
    for model in config["models"]:
        own = [row for row in timings if row.get("model") == model and str(row.get("fold")) != "final"]
        values = {key: _sum_complete(own, key) for key in ["tuning_seconds", "fit_seconds", "inference_seconds", "train_windows", "test_windows"]}
        timing_summary.append({"model": model, "folds": len(own), **values})
        timing_lines.append(f"{_label(model)} across {len(own)} recorded evaluation folds: "
            f"{_fmt(values['tuning_seconds'], 3)} s inner tuning, {_fmt(values['fit_seconds'], 3)} s outer refitting, "
            f"and {_fmt(values['inference_seconds'], 3)} s held-out inference; "
            f"{_count(values['test_windows'])} test-window evaluations and {_count(values['train_windows'])} training-window appearances across folds.")
    text["timing"] = " ".join(timing_lines) + " Training-window appearances across folds are not unique observations. Shared preprocessing is recorded separately and is not summed over duplicate model rows; optional final deployment fitting is excluded from these evaluation totals. These single-host measurements do not establish a general speedup, minimum hardware requirement or battery saving."
    importance = _csv(folder, "importance_normalised.csv")
    text["importance"] = (
        f"The recorded held-out sensor-family permutation analysis contains {len(importance)} fold/class/family summary rows. "
        "Importance is the signed drop in class recall after joint family permutation. Negative effects are retained in the signed table; the normalized display clips negative means to zero and divides by the positive within-fold/class total, leaving all-zero totals undefined. "
        "Displayed fold averages are descriptive and do not establish causal sensor contributions or reconstruct historical SHAP values."
        if importance else "No completed sensor-family permutation results are available for this selected configuration. Figure 3 contributions must not be inferred from accuracy or transferred from the historical figure; the interpretation remains pending a documented analysis."
    )
    scenario_lines, temporal_lines, sensor_lines, common_lines = [], [], [], []
    selected_ids = {item["id"] for item in selected}
    reconstructed_comparisons = any(item["result"].get("summary", {}).get("timestamp_reconstructed") is True for item in selected)
    for item in selected:
        if item["id"] == primary["id"]:
            continue
        sf = item["config"]["features"]
        sflags = effective_sensor_flags(item["config"])
        rate_description = (f"nominal target setting {sf['target_hz']:g} Hz (a row-thinning ratio, not verified retained frequency)"
                            if item["config"].get("timestamp_policy") == "uniform_within_second" else f"{sf['target_hz']:g} Hz retained input")
        line = (f"Scenario {item['id']} ({item['label']}) used {sf['window_seconds']:g}-s windows, {sf['stride_seconds']:g}-s stride, "
                f"{rate_description}, magnetometry={sflags['include_magnetometer']} and VeDBA={sflags['include_vedba']}. "
                + _result_sentences(item["result"]))
        scenario_lines.append(line)
        if "sensor_ablation" in item.get("groups", []):
            sensor_lines.append(line)
        if item["config"]["validation"]["strategy"] == "blocked_time":
            temporal_lines.append(line)
    effects = _csv(out, "paired_effects.csv") if analysis.get("kind") == "campaign" else []
    support = _csv(out, "support_comparisons.csv") if analysis.get("kind") == "campaign" else []
    support_map = {(r.get("comparison_id"), r.get("model")): r for r in support}
    used_effects = []
    for effect in effects:
        if effect.get("scenario_id") not in selected_ids or effect.get("baseline_id") not in selected_ids:
            continue
        scope = support_map.get((effect.get("comparison_id"), effect.get("model")), {})
        if not (_truth(scope.get("paired_eligible")) and _truth(scope.get("same_test_groups"))):
            continue
        estimate = _number(effect.get("estimate"))
        if estimate is None:
            continue
        metric = effect.get("metric")
        scale = 100 if metric == "accuracy" else 1
        unit = " percentage points" if metric == "accuracy" else ""
        interval = ""
        low, high = _number(effect.get("lower")), _number(effect.get("upper"))
        if low is not None and high is not None:
            interval = f", conditional 95% interval {low*scale:.4f} to {high*scale:.4f}{unit}"
        else:
            interval = ", no defined conditional interval recorded"
        shared_units = ("shared annotated input sample positions on the reconstructed time grid" if reconstructed_comparisons
                        else "shared original annotated input sample times")
        line = (f"On this pair's {_count(scope.get('common_samples'))} {shared_units} "
                f"({_fmt(scope.get('common_seconds'), 3)} s), {_label(effect['model'])} "
                f"{effect['scenario_id']} minus {effect['baseline_id']} had {metric} difference "
                f"{estimate*scale:.4f}{unit}{interval}.")
        common_lines.append(line)
        used_effects.append({**effect, "support": scope})
        if effect.get("family") == "sensor_ablation":
            sensor_lines.append(line)
    native_caveat = " Native-window metrics can involve different retained times, class distributions and target labels; they are not automatically paired effects on a common denominator."
    common_caveat = (" Pairwise common-time effects project non-overlapping held-out window predictions onto original annotated sample times. "
        "Each pair has its own intersection and baseline estimate; these baselines are not collapsed. Matching times do not imply equal filtering support. " + UNCERTAINTY)
    if reconstructed_comparisons:
        common_caveat = common_caveat.replace("original annotated sample times", "annotated input sample positions on an assumed equal-spacing time grid")
        common_caveat += " Reconstructed subsecond times retain the declared native-order assumption and were not independently measured."
    if any(item["config"].get("timestamp_policy") == "uniform_within_second" for item in selected):
        common_caveat += " Common-time scores use each source row's 1/n share of its original second; raw record counts are reported separately. Denser exported seconds therefore do not receive extra duration weight solely because they contain more records."
    text["sensitivity"] = (" ".join(scenario_lines) if scenario_lines else "No additional completed scenario is selected for this manuscript draft.") + native_caveat
    text["common_support"] = (" ".join(common_lines) if common_lines else "No eligible matched-group common-time effect is available for the selected scenario pair(s).") + common_caveat
    text["sensor_ablation"] = (" ".join(sensor_lines) if sensor_lines else "The selected evidence does not contain a completed reference/removal comparison for magnetometry and derived VeDBA.") + native_caveat + common_caveat + " Removing VeDBA tests a derived acceleration feature family; it does not remove an independent physical sensor."
    text["temporal"] = (" ".join(temporal_lines) if temporal_lines else
        text["validation"] if strategy == "blocked_time" else f"No completed blocked-time scenario is selected. The configured {v['block_seconds']:g}-s grouping interval is a prospective choice, not evidence of a completed temporal experiment.")
    text["temporal"] += " New-animal and new-period validation answer different questions. A nonsignificant historical McNemar result is not proof of independence, temporal stability or equivalence."
    text["low_rate"] = (
        f"The selected primary run retained {f['target_hz']:g} Hz from input specified at {config['sampling_hz']:g} Hz, "
        f"using {f['window_seconds']:g}-s feature windows and {f['stride_seconds']:g}-s stride. "
        + ("The input was declared raw, but native acquisition provenance still needs author verification." if config["input_stage"] == "raw" else
           "The input was declared preprocessed; this is not evidence of a raw low-acquisition-rate experiment.")
        + " Sampling rate, feature duration and prediction stride are different quantities. Point decimation does not reproduce firmware response or measure device battery savings."
    )
    if uniform_second:
        text["low_rate"] = (f"This selected run used nominal native/target settings {config['sampling_hz']:g}/{f['target_hz']:g} Hz, "
            f"{f['window_seconds']:g}-s reconstructed-time feature windows and {f['stride_seconds']:g}-s stride. "
            "Target Hz specifies an optional row-thinning ratio on the retained source records. Variable exported rows per source second and assumed timestamps do not reproduce a measured fixed acquisition rate, physical sensor response or battery saving.")
    text["conclusion"] = ("The selected evaluation characterizes the recorded training procedure on retained annotated observations under its stated validation target. "
        + _result_sentences(record) + " " + text["scope"] + " Neither a favorable pooled score nor selecting a scenario after evaluation establishes a universally optimal deployment configuration.")
    duration_label = "reconstructed sensor-seconds from 1/n source-second shares" if uniform_second else "nominal sensor-seconds at the configured rate"
    coverage_lines = [f"{row['animal_id']}: {_count(row.get('rows'))} imported samples, {_fmt(row.get('seconds'), 2)} {duration_label} and {_count(row.get('sessions'))} continuous recording segments."
                      for row in audit.get("animals", [])]
    text["coverage"] = " ".join(coverage_lines) + " Per-class annotation-run counts and retained-window support are reported separately. These counts do not verify independent biological bouts or reconstruct video selection and observer agreement."
    text["caption"] = ("Confusion-matrix rows are true classes and columns are predicted classes. Row-normalized percentages describe recall by true class and are not precision. "
        f"The selected scenario ({primary['id']}) has its exact count matrix in its linked metrics_summary.json and separate class precision, recall, F1, AUC/AP and support in metrics_per_class.csv. "
        "Empty true classes have undefined row percentages. Any saved atlas figure labeled with a different scenario remains that scenario's result and must not be relabeled as this selected configuration. "
        + _result_sentences(record))
    text["class_caption"] = (f"Class-specific precision, recall and F1 for the selected scenario ({primary['id']}) are recorded in its linked metrics_per_class.csv, "
        "alongside retained test support. Undefined class rates remain unavailable. Use a plot generated for this exact scenario; an atlas figure labeled with another scenario is not a substitute. "
        + _result_sentences(record, include_classes=True))
    text["equation"] = "Overall multiclass accuracy = number of correctly classified observations / total evaluated observations = sum of the confusion-matrix diagonal / sum of all cells. " + _result_sentences(record)
    text["supplement"] = (text["features"] + " The supplied historical Table S2 still requires reconciliation of the five-sample versus 20-point smoothing descriptions and its VeDBA derivation. The new run artifacts document this revised computation, not the original data-export history.")
    if demo:
        text = {key: DEMO + ". " + value for key, value in text.items()}
    return {"text": text, "audit": audit, "models": models, "pending": pending, "author_facts": author_facts,
        "coverage_stages": stages, "timing_summary": timing_summary, "common_effects": used_effects,
        "feature_definitions": definitions, "animal_ids": animal_ids, "identity": identity,
        "provenance": {"sampling_hz_confirmed_by_author": sampling_confirmed,
            "raw_column_provenance_confirmed_by_author": raw_confirmed,
            "timestamp_reconstructed": reconstructed,
            "duration_basis": ("reconstructed 1/n share per source second; not measured elapsed or video hours" if uniform_second else
                               "sample count divided by configured sampling frequency; not verified elapsed or video hours")}}


_EDIT_SECTIONS = {
    "E01": ["input", "validation"], "E02": ["results"], "E03": ["conclusion"],
    "E07": ["input"], "E08": ["processing", "isolation"], "E09": ["tuning"],
    "E10": ["validation", "prediction_resolution", "isolation"], "E11": ["metrics"], "E12": ["equation"],
    "E14": ["metrics"], "E15": ["importance"], "E16": ["importance"],
    "E17": ["sensitivity", "common_support"], "E18": ["results"], "E19": ["classes"],
    "E20": ["class_caption"], "E21": ["model_comparison"], "E22": ["results", "scope"],
    "E23": ["other"], "E24": ["low_rate"], "E25": ["sensitivity", "timing"],
    "E26": ["validation", "scope"], "E27": ["model_comparison", "timing"],
    "E28": ["rare"], "E29": ["scope"], "E30": ["features", "sensor_ablation"],
    "E31": ["conclusion"], "E33": ["coverage"], "E34": ["results", "timing"], "E35": ["supplement"],
    "AD03": ["processing", "isolation"], "AD04": ["vedba"], "AD05": ["features"],
    "AD06": ["validation", "prediction_resolution", "tuning"], "AD07": ["metrics", "results"], "AD08": ["importance"],
    "AD09": ["sensor_ablation"], "AD10": ["results"], "AD11": ["caption"],
    "AD12": ["tuning", "model_comparison"], "AD13": ["temporal"], "AD14": ["temporal"],
    "AD15": ["rare", "sensitivity"], "AD16": ["timing"], "AD17": ["validation", "scope"],
    "AD19": ["equation"], "AD20": ["supplement"], "AD21": ["other"], "AD22": ["temporal"],
}


def _normal_text(value):
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def _is_replacement(edit):
    operation = str(edit.get("operation", "replace")).lower()
    return not (operation in {"insert_new_methods_paragraph", "insert_explanatory_paragraph", "insert"}
                or not edit.get("before") or not edit.get("source_locators"))


def _overlapping_text(first, second):
    a, b = _normal_text(first), _normal_text(second)
    if min(len(a), len(b)) < 25:
        return a == b and bool(a)
    if a in b or b in a:
        return True
    # Source versions can change citations and split/merge paragraphs. Matching
    # whole word spans detects a shared substantial passage without interpreting
    # merely similar subjects as overlapping replacements. Word sequences also
    # avoid a quadratic character comparison across every pair of long drafts.
    aw, bw = re.findall(r"\w+|[^\w\s]", a), re.findall(r"\w+|[^\w\s]", b)
    matcher = SequenceMatcher(None, aw, bw, autojunk=False)
    blocks = matcher.get_matching_blocks()
    longest_chars = max((len(" ".join(aw[m.a:m.a+m.size])) for m in blocks), default=0)
    coverage = sum(m.size for m in blocks) / min(len(aw), len(bw))
    return (longest_chars >= 250 or
            longest_chars >= 100 and longest_chars >= .55 * min(len(a), len(b)) or
            min(len(a), len(b)) >= 100 and coverage >= .86)


def _conflicts(edits):
    """Mark proven textual overlaps; context-only insertions remain compatible."""
    for item in edits:
        item["conflicts_with"] = []
        item["alternative_group"] = None
    for index, first in enumerate(edits):
        if not _is_replacement(first):
            continue
        for second in edits[index+1:]:
            if _is_replacement(second) and _overlapping_text(first["before"], second["before"]):
                first["conflicts_with"].append(second["id"])
                second["conflicts_with"].append(first["id"])
    # A group is only assigned to complete cliques, not merely transitive overlap.
    seen = set()
    for item in edits:
        members = sorted([item["id"]] + item["conflicts_with"])
        if len(members) < 2 or tuple(members) in seen:
            continue
        records = [e for e in edits if e["id"] in members]
        if all(set(members)-{e["id"]} <= set(e["conflicts_with"]) for e in records):
            group = "ALT-" + hashlib.sha256("|".join(members).encode()).hexdigest()[:10]
            for record in records:
                record["alternative_group"] = group
            seen.add(tuple(members))


def _edit_records(original, additional, sections, links, primary, demo):
    comment_links = defaultdict(list)
    for comment in original["comments"] + additional["items"]:
        for edit in comment.get("editIds", []):
            comment_links[edit].append(comment["id"])
    records = []
    for group, catalog in [("editor", original["edits"]), ("reviewer1", additional["proposed_edits"])]:
        for source in catalog:
            identifier = source["id"]
            keys = _EDIT_SECTIONS.get(identifier, [])
            related = source.get("commentIds", []) if group == "editor" else source.get("related_review_ids", [])
            evidence = [row for row in links if set(related) & set(row.get("reviewer_ids", []))]
            if keys:
                filenames = {"config.json"}
                if set(keys) & {"input", "coverage", "scope", "other"}:
                    filenames |= {"audit.json", "identity_crosswalk.json", "timestamp_reconstruction_audit.json",
                                  "timestamp_row_audit.csv", "repeated_sensor_rows.csv", "overlapping_source_blocks.csv"}
                if set(keys) & {"validation", "isolation", "prediction_resolution"}:
                    filenames |= {"split_summary.json", "partition_isolation.json"}
                if set(keys) & {"processing", "features", "vedba", "supplement"}:
                    filenames |= {"feature_definitions.csv", "partition_isolation.json"}
                if "tuning" in keys:
                    filenames.add("tuning_trials.csv")
                if set(keys) & {"metrics", "results", "classes", "class_caption", "caption", "rare", "scope", "conclusion", "equation", "model_comparison"}:
                    filenames |= {"metrics_summary.json", "metrics_per_class.csv", "metrics_per_animal.csv"}
                if "timing" in keys:
                    filenames.add("timings.csv")
                if "importance" in keys:
                    filenames |= {"importance_normalised.csv", "importance_raw.csv"}
                if set(keys) & {"sensitivity", "common_support", "sensor_ablation", "temporal"}:
                    filenames |= {"scenario_metrics.csv", "scenario_class_metrics.csv", "paired_effects.csv", "support_comparisons.csv"}
                candidates = [row for row in links if row["kind"] == "artifact"
                              and Path(row["path"]).name in filenames
                              and row.get("scenario_id") in {None, primary["id"]}]
                evidence += [row for row in candidates if row["id"] not in {e["id"] for e in evidence}]
            locators = source.get("source_locators") or [{"document_code": "PROOFREAD", "paragraph_id": pid,
                "document_sha256": original.get("manuscriptSha256")} for pid in source.get("sourceIds", [])]
            remaining = list(source.get("todo", [])) + list(source.get("prerequisites", []))
            if source.get("prerequisite"):
                remaining.append(source["prerequisite"])
            # Original promises remain visible as source prerequisites, while the
            # live author-fact list separately records what the run cannot prove.
            unresolved = [row["detail"] for row in sections["pending"]] if keys else []
            if keys:
                unresolved += ["Verify manuscript placement and reconcile this run's cohort, label and timing scope with the historical study."]
            else:
                unresolved += remaining
            content_status = ("synthetic_demo_only" if demo else "run_derived_with_author_verification") if keys else "editorial_or_author_input_pending"
            records.append({"id": identifier, "title": source["title"],
                "section": source.get("section", source.get("suggested_section", "Author placement required")),
                "operation": source.get("operation", "replace" if source.get("sourceIds") else "insert"),
                "before": source["before"], "source_draft": source["after"],
                "after": "\n\n".join(sections["text"][key] for key in keys) if keys else source["after"],
                "reason": source.get("reason", source.get("rationale", source.get("summary", ""))),
                "comment_ids": comment_links[identifier], "commentIds": comment_links[identifier],
                "related_review_ids": related, "source_locators": locators,
                "evidence_links": evidence, "unresolved_author_facts": list(dict.fromkeys(unresolved)),
                "source_prerequisites": list(dict.fromkeys(remaining)), "content_status": content_status,
                "run_sections": keys, "scenario_id": primary["id"], "default_decision": "pending",
                "requires_author_review": True, "review_comment_resolved": False})
    by_id = {item["id"]: item for item in records}
    paragraphs = []
    plan = [
        ("RP01", "Input and observed coverage", "Methods — data", ["input"], "E07"),
        ("RP02", "Independent validation and model selection", "Methods — validation", ["validation", "isolation", "tuning"], "E10"),
        ("RP03", "Signal processing and feature construction", "Methods — preprocessing", ["processing", "features"], "E08"),
        ("RP04", "Metrics and uncertainty", "Methods — evaluation", ["metrics"], "E11"),
        ("RP05", "Primary held-out performance", "Results — primary evaluation", ["results", "scope"], "E18"),
        ("RP06", "Behavior-specific performance", "Results — class support", ["classes", "rare"], "E19"),
        ("RP07", "Matched classifier comparison", "Results — algorithm comparison", ["model_comparison"], "E21"),
        ("RP08", "Sensor-family sensitivity", "Methods/Results — sensor comparison", ["sensor_ablation"], "AD09"),
        ("RP09", "Temporal and configuration sensitivity", "Methods/Results — temporal sensitivity", ["sensitivity", "common_support", "temporal"], "AD13"),
        ("RP10", "Measured computational workload", "Results — runtime", ["timing"], "AD16"),
    ]
    for identifier, title, section, keys, target in plan:
        source = by_id[target]
        after = "\n\n".join(sections["text"][key] for key in keys)
        paragraphs.append({**deepcopy(source), "id": identifier, "title": title, "section": section,
            "after": after, "text": after, "source_draft": source["source_draft"], "run_sections": keys,
            "operation": "replace" if _is_replacement(source) else "insert", "alternative_to": target,
            "reason": "A coherent run-derived draft for the same source location; use it as an alternative to the linked individual review edit, then complete author verification.",
            "comment_ids": source["comment_ids"], "commentIds": source["comment_ids"]})
    _conflicts(records + paragraphs)
    # An optional inserted assembly paragraph and the individual insertion at
    # the same proposed location are explicit alternatives, even without old text.
    for paragraph in paragraphs:
        target = by_id[paragraph["alternative_to"]]
        if paragraph["id"] not in target["conflicts_with"]:
            target["conflicts_with"].append(paragraph["id"])
        if target["id"] not in paragraph["conflicts_with"]:
            paragraph["conflicts_with"].append(target["id"])
    return records, paragraphs


def build_manuscript_review(run_dir, *, scenario_ids=None, primary_scenario_id=None,
                            expected_source_fingerprint=None, _publication_finalizing=False):
    """Read and verify a completed run; return a review without changing files.

    Selection changes the editorial view only. It never re-estimates a score,
    changes the original prespecified campaign baseline, or selects a winner.
    """
    from .worker import verify_analysis_inputs
    directory = Path(run_dir).resolve()
    state = read_json(directory / "status.json", {})
    # The worker assembles the initial review after verified publication, while
    # its overall job remains running until every deliverable is written. This
    # private gate is never accepted from API input. Public reads stay completed-
    # only, so a browser cannot mistake partially written output for a finished
    # report. Frozen analysis and publication checks below still apply.
    finalizing = (_publication_finalizing and state.get("status") == "running"
                  and state.get("progress", {}).get("stage") == "manuscript")
    if state.get("status") != "completed" and not finalizing:
        raise ManuscriptReviewError("Select a completed run. Running, failed, cancelled and incomplete jobs cannot populate a manuscript review.")
    analysis_file = directory / "analysis_result.json"
    analysis = read_json(analysis_file)
    result = read_json(directory / "result.json")
    request = read_json(directory / "request.json", {})
    if not analysis or analysis.get("status") != "completed" or not result or result.get("status") != "completed":
        raise ManuscriptReviewError("A completed frozen analysis and completed publication result are required.")
    out = directory / "artifacts"
    integrity = verify_analysis_inputs(analysis, out)
    run_id = str(state.get("id") or directory.name)
    campaign = analysis.get("kind") == "campaign"
    raw_scenarios = analysis.get("scenarios", []) if campaign else [
        {"id": "single", "label": "Completed single configuration", "status": "completed",
         "config": read_json(out / "config.json", request.get("config", {})), "result": analysis, "artifacts_path": "", "groups": []}]
    available = []
    for source in raw_scenarios:
        if source.get("status") != "completed" or not source.get("result") or source["result"].get("status") != "completed":
            continue
        folder = _safe_path(out, source.get("artifacts_path", ""))
        config = read_json(folder / "config.json", source.get("config"))
        if not isinstance(config, dict):
            raise ManuscriptReviewError("A selected scenario has no saved configuration.")
        if not source["result"].get("metrics", source["result"].get("models")):
            raise ManuscriptReviewError("A completed scenario has no recorded model metrics; it cannot populate a study Results paragraph.")
        available.append({**source, "config": config, "folder": folder})
    if not available:
        raise ManuscriptReviewError("The saved analysis has no completed selectable scenario.")
    known = {source["id"]: source for source in available}
    baseline = analysis.get("baseline_id", "single")
    if scenario_ids is None:
        scenario_ids = list(known)
    if not isinstance(scenario_ids, (list, tuple)) or not scenario_ids or any(not isinstance(v, str) for v in scenario_ids):
        raise ManuscriptReviewError("scenario_ids must be a nonempty list of completed scenario identifiers.")
    scenario_ids = list(dict.fromkeys(scenario_ids))
    unknown = sorted(set(scenario_ids)-set(known))
    if unknown:
        raise ManuscriptReviewError("Unavailable or incomplete selected scenarios: " + ", ".join(unknown))
    primary_scenario_id = primary_scenario_id or (baseline if baseline in scenario_ids else scenario_ids[0])
    if primary_scenario_id not in scenario_ids:
        raise ManuscriptReviewError("The primary scenario must be included in the selected completed scenarios.")
    # Stable ordering is independent of URL query ordering.
    scenario_ids = [source["id"] for source in available if source["id"] in scenario_ids]
    selected = [known[identifier] for identifier in scenario_ids]
    primary = known[primary_scenario_id]
    demo = bool(state.get("demo") or request.get("demo") or analysis.get("demo") or result.get("demo"))
    publication = result.get("publication") or {}
    links = _publication_links(publication, out, run_id)
    if campaign and primary_scenario_id != baseline:
        # The adopted primary atlas belongs to the prespecified baseline, not an
        # arbitrary newly selected manuscript scenario. Cross-scenario tables
        # remain applicable; baseline-only figures stay explicitly labeled.
        for link in links:
            if link.get("scenario_id"):
                link["scope_note"] = ("This adopted figure/table belongs to saved scenario " + link["scenario_id"]
                    + "; it is not regenerated for selected manuscript primary " + primary_scenario_id + ".")
    metadata_path = out / "author_metadata" / "metadata.json"
    metadata = read_json(metadata_path, {})
    if not metadata:
        metadata = request.get("metadata") or {"study": primary["config"].get("metadata", {})}
    original, additional, catalog_hashes = _catalogs()
    analysis_sha = digest(analysis_file)
    dataset_sha = (analysis.get("summary", {}).get("input_sha256") or
                   analysis.get("dataset", {}).get("sha256") or request.get("dataset", {}).get("sha256"))
    request_sha = request.get("dataset", {}).get("sha256")
    if request_sha and dataset_sha and request_sha != dataset_sha:
        raise ManuscriptReviewError("The run request and frozen analysis refer to different input datasets.")
    evidence_sha = {}
    consumed = ["config.json", "audit.json", "feature_definitions.csv", "tuning_trials.csv", "timings.csv",
                "partition_isolation.json", "identity_crosswalk.json", "importance_normalised.csv", "timestamp_reconstruction_audit.json"]
    for item in selected:
        scenario_sha = item["result"].get("summary", {}).get("input_sha256")
        if scenario_sha and dataset_sha and scenario_sha != dataset_sha:
            raise ManuscriptReviewError("Selected scenarios refer to different input datasets.")
        for filename in consumed:
            path = item["folder"] / filename
            evidence_sha[path.relative_to(out).as_posix()] = digest(path) if path.is_file() else None
    for filename in ["paired_effects.csv", "support_comparisons.csv"]:
        path = out / filename
        evidence_sha[filename] = digest(path) if path.is_file() else None
    selection = {"scenario_ids": scenario_ids, "primary_scenario_id": primary_scenario_id}
    source_context = {"run_id": run_id, "analysis_sha256": analysis_sha, "dataset_sha256": dataset_sha,
        "dataset_filename": request.get("dataset", {}).get("filename", state.get("filename")),
        "analysis_completed_at": state.get("analysis_completed_at"),
        "prespecified_baseline_id": baseline, "artifact_integrity": integrity,
        "publication_sha256": _canonical_hash(_publication_semantics(publication)), "metadata_sha256": _canonical_hash(metadata),
        "reported_evidence_sha256": evidence_sha,
        "selected_config_sha256": {item["id"]: _canonical_hash(item["config"]) for item in selected},
        **catalog_hashes}
    sections = _sections(primary, selected, analysis, out, metadata, demo)
    prefix = primary.get("artifacts_path", "")
    for filename in ["config.json", "audit.json", "identity_crosswalk.json", "split_summary.json", "partition_isolation.json", "feature_definitions.csv",
                     "metrics_summary.json", "metrics_per_class.csv", "metrics_per_animal.csv", "tuning_trials.csv", "timings.csv",
                     "importance_normalised.csv", "importance_raw.csv", "timestamp_reconstruction_audit.json",
                     "timestamp_row_audit.csv", "repeated_sensor_rows.csv", "overlapping_source_blocks.csv"]:
        relative = (Path(prefix) / filename).as_posix()
        links.append(_artifact_link(run_id, out, relative, scenario_id=primary["id"]))
    if campaign:
        for filename in ["scenario_metrics.csv", "scenario_class_metrics.csv", "paired_effects.csv", "support_comparisons.csv"]:
            links.append(_artifact_link(run_id, out, filename))
    edits, paragraphs = _edit_records(original, additional, sections, links, primary, demo)
    by_edit = {edit["id"]: edit for edit in edits}
    comments = []
    for group, records in [("editor", original["comments"]), ("reviewer1", additional["items"])]:
        for source in records:
            identifiers = source.get("editIds", [])
            related = [source["id"]] if group == "editor" else source.get("related_review_ids", [])
            comments.append({"id": source["id"], "number": source.get("number"), "group": group,
                "title": source["title"], "reviewer_text": source.get("reviewerText", source.get("comment_text", "")),
                "easy_summary": source.get("recommendation", source.get("easy_summary", "")),
                "assessment": source.get("assessment"), "classification": source.get("category", source.get("classification")),
                "editIds": identifiers, "source": source.get("source"), "anchor_text": source.get("anchor_text"),
                "related_review_ids": related, "evidence_links": [link for link in links if set(related) & set(link.get("reviewer_ids", []))],
                "pending_author_facts": source.get("pending_author_facts", []),
                "decision": "pending", "resolved": False,
                "run_derived_edits": [identifier for identifier in identifiers if by_edit.get(identifier, {}).get("run_sections")]})
    summary = primary["result"].get("summary", {})
    limitations = list(primary["result"].get("limitations", [])) + [
        "All 54 comments remain author decisions. Generated text and linked figures do not automatically resolve reviewer concerns.",
        "Editorial selection of a completed scenario does not change the original prespecified baseline or produce new independent validation.",
        "Native-window and pair-specific common-time comparisons have different observational support and must not be conflated.",
        "Before passages are exact source-version records. Overlapping replacements require one choice or a deliberately merged paragraph.",
        "Run-derived text describes this saved computation, not unverified historical preprocessing, acquisition, video annotation or animal identity.",
        UNCERTAINTY,
    ]
    if primary_scenario_id != baseline:
        limitations.append("The selected manuscript primary differs from the saved campaign baseline. Treat the selected score as a scenario estimate unless its prespecified status is independently documented; baseline-only figures are labeled as such.")
    if demo:
        limitations.insert(0, DEMO + ": no generated score in this review is a manuscript study result.")
    # A source can be unchanged while a corrected generator alters wording or
    # overlap rules. Such drafts must receive a new decision namespace too.
    source_context["draft_semantics_sha256"] = _canonical_hash({"edits": edits, "run_paragraphs": paragraphs,
        "comments": comments, "pending_author_facts": sections["pending"], "limitations": limitations})
    fingerprint = _canonical_hash({"schema_version": 1, "source_context": source_context, "selection": selection, "demo": demo})
    if expected_source_fingerprint and expected_source_fingerprint != fingerprint:
        raise ManuscriptReviewError("The manuscript source fingerprint is stale. Reload this completed run and selection before applying decisions.")
    return {"schema_version": 1, "kind": "run_bound_manuscript_review", "status": "ready",
        "run_id": run_id, "demo": demo, "source_fingerprint": fingerprint,
        "generated_at": datetime.now(timezone.utc).isoformat(), "source_context": source_context, "selection": selection,
        "summary": {**{key: summary.get(key) for key in ["animal_count", "row_count", "labelled_hours", "modelling_hours", "outer_folds"]},
            "validation_strategy": primary["config"]["validation"]["strategy"], "primary_scenario_id": primary["id"],
            "primary_label": primary["label"], "dataset_filename": source_context["dataset_filename"],
            "comment_count": len(comments), "editor_comment_count": 32, "additional_comment_count": 22,
            "author_reply_count": len(additional.get("author_replies", [])), "edit_count": len(edits)+len(paragraphs),
            "selected_scenario_count": len(selected), "model_metrics": sections["models"],
            "duration_basis": sections["provenance"]["duration_basis"]},
        "scenario_options": [{"id": item["id"], "label": item.get("label", item["id"]), "status": item.get("status"),
            "models": list(item["result"].get("metrics", item["result"].get("models", {}))), "config": item["config"],
            "groups": item.get("groups", []), "is_prespecified_baseline": item["id"] == baseline} for item in available],
        "comments": comments, "edits": edits, "run_paragraphs": paragraphs,
        "figures": [row for row in links if row["kind"] == "figure"],
        "tables": [row for row in links if row["kind"] == "table"], "evidence_links": links,
        "pending_author_facts": sections["pending"], "author_facts": sections["author_facts"],
        "coverage_stages": sections["coverage_stages"], "timing_summary": sections["timing_summary"],
        "common_support_effects": sections["common_effects"], "animal_ids": sections["animal_ids"],
        "identity": sections["identity"], "input_provenance": sections["provenance"],
        "author_replies": additional.get("author_replies", []), "source_findings": additional.get("supplement_findings", []),
        "limitations": limitations, "decision_policy": {"default": "pending", "editorial_only": True,
            "same_source_fingerprint_required": True, "conflicting_accepted_replacements": "blocked; merge deliberately into one chosen edit"}}


def _decision_records(review, decisions):
    if not isinstance(decisions, dict):
        raise ManuscriptReviewError("Decision state must be an object keyed by shared edit ID.")
    edits = review.get("edits", []) + review.get("run_paragraphs", [])
    known = {edit["id"]: edit for edit in edits}
    if set(decisions)-set(known):
        raise ManuscriptReviewError("Decision state contains unknown shared edit IDs.")
    output = []
    for edit in edits:
        state = decisions.get(edit["id"], {})
        if not isinstance(state, dict):
            raise ManuscriptReviewError("Invalid decision for " + edit["id"])
        status = state.get("status", "pending")
        text = state.get("text", state.get("after", edit["after"]))
        notes = state.get("notes", "")
        if status not in {"pending", "accepted", "rejected"} or not isinstance(text, str) or not isinstance(notes, str):
            raise ManuscriptReviewError("Invalid decision for " + edit["id"])
        if status == "accepted" and not text.strip():
            raise ManuscriptReviewError("Accepted wording cannot be empty: " + edit["id"])
        output.append({**edit, "decision": status, "decision_text": text, "notes": notes,
                       "custom": text != edit["after"]})
    accepted = {record["id"] for record in output if record["decision"] == "accepted"}
    for record in output:
        conflict = accepted & set(record.get("conflicts_with", [])) if record["id"] in accepted else set()
        if conflict:
            raise ManuscriptReviewError("Accepted replacements overlap: " + record["id"] + " and " + ", ".join(sorted(conflict)) + ". Keep one accepted paragraph and merge the wording deliberately.")
    return output


def render_markdown(review, decisions):
    records = _decision_records(review, decisions)
    lines = ["# Run-bound manuscript revision", "",
        "> " + (DEMO if review.get("demo") else "AUTHOR REVIEW DRAFT — acceptance concerns wording, not reviewer resolution."),
        "", "Run: " + review["run_id"], "Source fingerprint: " + review["source_fingerprint"],
        "Primary scenario: " + review["selection"]["primary_scenario_id"], ""]
    for heading, group in [
        ("Accepted wording", [row for row in records if row["decision"] == "accepted"]),
        ("Edited drafts still pending", [row for row in records if row["decision"] == "pending" and row["custom"]]),
    ]:
        lines.extend(["## " + heading, ""])
        if not group:
            lines.extend(["None.", ""])
        for row in group:
            lines.extend(["### " + row["id"] + " — " + row["title"], "", "Section: " + row["section"],
                "", "Operation: " + row.get("operation", "author integration"), "", row["decision_text"], ""])
            if row["notes"]:
                lines.extend(["Author notes: " + row["notes"], ""])
            if row.get("unresolved_author_facts"):
                lines.extend(["Author verification remains:", ""] + ["- " + value for value in row["unresolved_author_facts"]] + [""])
            evidence = [link for link in row.get("evidence_links", []) if link.get("url")]
            if evidence:
                lines.extend(["Evidence:", ""] + ["- [" + link["label"] + "](" + link["url"] + ")"
                    + (" — " + link["scope_note"] if link.get("scope_note") else "") for link in evidence] + [""])
    lines.extend(["## Complete decision log", ""])
    lines.extend("- " + row["id"] + " — " + row["decision"] + (" (custom wording)" if row["custom"] else "") + ": " + row["title"] for row in records)
    lines.extend(["", "## Complete before / after review", ""])
    for row in records:
        lines.extend(["### " + row["id"] + " — " + row["title"], "", "Decision: " + row["decision"], "",
            "**Exact source / before**", "", row["before"], "", "**Current draft / after**", "", row["decision_text"], ""])
        if row["notes"]:
            lines.extend(["Author notes: " + row["notes"], ""])
    lines.extend(["", "## All reviewer comments", ""])
    for comment in review.get("comments", []):
        lines.extend(["### " + comment["id"] + " — " + comment["title"], "", comment["reviewer_text"], "",
                      "Linked drafts: " + ", ".join(comment["editIds"]), ""])
    lines.extend(["## Remaining author facts", ""] + ["- " + item["field"] + ": " + item["detail"] for item in review.get("pending_author_facts", [])])
    lines.extend(["", "## Scope and limitations", ""] + ["- " + value for value in review.get("limitations", [])])
    return "\n".join(lines) + "\n"


def render_html(review, decisions, base_url="", *, artifact_prefix=None):
    """Escaped review snapshot, with Studio or bundled sibling artifact links.

    ``artifact_prefix='../'`` is for artifacts/manuscript/review.html within an
    extracted run archive. It does not accept arbitrary filesystem locations.
    """
    records = _decision_records(review, decisions)
    if base_url and urlsplit(base_url).scheme not in {"http", "https"}:
        raise ManuscriptReviewError("The artifact base URL must be an HTTP(S) Studio address.")
    if artifact_prefix not in {None, "../", "./"} or base_url and artifact_prefix:
        raise ManuscriptReviewError("Use the fixed ../ or ./ artifact prefix for a bundled review, or an HTTP(S) Studio URL.")
    def artifact_url(link):
        if artifact_prefix:
            relative = str(link.get("path", ""))
            path = Path(relative)
            if not relative or path.is_absolute() or ".." in path.parts or "\\" in relative:
                raise ManuscriptReviewError("A bundled artifact link must remain within the saved artifact tree.")
            return artifact_prefix + quote(relative, safe="/")
        return base_url.rstrip("/") + link["url"]
    esc = lambda value: html.escape(str(value), quote=True)
    body = [f"<header><p class='eyebrow'>Red Deer · Manuscript revision</p><h1>Run-bound manuscript review</h1><p>{esc(DEMO if review.get('demo') else 'Author review draft — editorial decisions do not complete validation or reviewer acceptance.')}</p>",
        f"<p>Run <strong>{esc(review['run_id'])}</strong> · primary scenario {esc(review['selection']['primary_scenario_id'])}</p><p class='fingerprint'>{esc(review['source_fingerprint'])}</p></header>",
        "<nav><a href='#wording'>Wording decisions</a><a href='#comments'>All 54 comments</a><a href='#facts'>Pending author facts</a></nav><h2 id='wording'>Before / after decisions</h2>"]
    for row in records:
        body.append(f"<article><div class='heading'><h3>{esc(row['id'])} · {esc(row['title'])}</h3><span class='badge {esc(row['decision'])}'>{esc(row['decision'])}</span></div><p>{esc(row['section'])} · {esc(row.get('operation','author integration'))}</p><p>{esc(row['reason'])}</p>")
        body.append("<div class='pair'><section><h4>Exact source / before</h4><div class='text'>" + esc(row["before"]) + "</div></section><section><h4>Current draft / after</h4><div class='text'>" + esc(row["decision_text"]) + "</div></section></div>")
        locators = [" · ".join(str(value) for value in [loc.get("document_code"), loc.get("paragraph_id"), loc.get("word_para_id"), loc.get("xml_path")] if value)
                    for loc in row.get("source_locators", [])]
        if locators:
            body.append("<p class='small'><strong>Source locations:</strong> " + esc("; ".join(locators)) + "</p>")
        if row["notes"]:
            body.append("<p><strong>Decision notes:</strong> " + esc(row["notes"]) + "</p>")
        if row.get("unresolved_author_facts"):
            body.append("<details><summary>Author verification still needed</summary><ul>" + "".join("<li>"+esc(value)+"</li>" for value in row["unresolved_author_facts"]) + "</ul></details>")
        evidence = [link for link in row.get("evidence_links", []) if link.get("url")]
        if evidence:
            body.append("<p class='links'>" + " ".join("<a href='" + esc(artifact_url(link)) + "'>" + esc(link["label"]) + "</a>" for link in evidence) + "</p>")
            scope_notes = list(dict.fromkeys(link["scope_note"] for link in evidence if link.get("scope_note")))
            if scope_notes:
                body.append("<p class='small'>" + esc(" ".join(scope_notes)) + "</p>")
        body.append("</article>")
    body.append("<h2 id='comments'>All 54 editor and reviewer comments</h2>")
    for item in review.get("comments", []):
        body.append("<details class='comment'><summary>"+esc(item["id"]+" · "+item["title"])+"</summary><p class='text'>"+esc(item["reviewer_text"])+"</p><p>"+esc(item["easy_summary"])+"</p><p>Shared drafts: "+esc(", ".join(item["editIds"]))+"</p></details>")
    body.append("<h2 id='facts'>Pending author facts</h2><ul>" + "".join("<li><strong>"+esc(item["field"])+":</strong> "+esc(item["detail"])+"</li>" for item in review.get("pending_author_facts", [])) + "</ul>")
    body.append("<h2>Scope and limitations</h2><ul>"+"".join("<li>"+esc(value)+"</li>" for value in review.get("limitations", []))+"</ul>")
    link_note = ("Keep the extracted run's artifact folders together to open the relative figure and table links."
                 if artifact_prefix else "Linked figures and tables remain in the completed Studio run; an active Studio server is needed to open those links.")
    body.append("<p class='small'>This snapshot includes source wording and editorial decisions. " + link_note + " No manuscript file is changed automatically.</p>")
    css = "body{margin:0;background:#f3f5ec;color:#234538;font:15px/1.7 system-ui,Arial,sans-serif}main{max-width:1320px;margin:auto;padding:40px 28px}h1{font:42px/1.15 Georgia,serif}h2{margin-top:36px}h3,h4{margin:0}.eyebrow{text-transform:uppercase;letter-spacing:.13em;font-size:11px}.fingerprint{font-size:11px;overflow-wrap:anywhere}header{border-top:6px solid #316c4c;padding-top:22px}nav{display:flex;gap:22px;flex-wrap:wrap}a{color:#276a49}article{border:1px solid #d5dfcb;border-radius:15px;background:#fffef8;padding:23px;margin:22px 0}.heading{display:flex;justify-content:space-between;gap:20px}.badge{padding:4px 10px;border-radius:7px;font-size:11px;background:#fff1cf}.accepted{background:#e3f0df}.rejected{background:#ffeae2}.pair{display:grid;grid-template-columns:1fr 1fr;gap:22px;margin:22px 0}.pair section{padding:18px;background:#f1f5e9;border-radius:10px;min-width:0}.pair section:first-child{background:#f4f1e7}.text{white-space:pre-wrap;overflow-wrap:anywhere;margin-top:10px}.links{display:flex;flex-wrap:wrap;gap:12px;font-size:11px}.comment{background:#fffef8;padding:16px;margin:12px 0;border-radius:10px}summary{cursor:pointer;font-weight:600}.small{font-size:12px;color:#61755d}@media(max-width:750px){.pair{grid-template-columns:1fr}main{padding:25px 17px}.heading{flex-direction:column}h1{font-size:33px}}@media print{body{background:white}article{break-inside:avoid}.pair{grid-template-columns:1fr 1fr}}"
    return "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Run-bound manuscript review</title><style>"+css+"</style></head><body><main>"+"".join(body)+"</main></body></html>"
