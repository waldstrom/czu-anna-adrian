"""Conservative duration accounting for documentary annotation metadata.

Recording summaries alone contribute duration totals. Repeated camera summaries
are keyed by video; focal-animal summaries by video and animal. A partial or
conflicting inventory supplies a known subtotal, never an asserted study total.
"""
from __future__ import annotations

from collections import defaultdict
import math

from .publication_support import number


def duration_summary(records, field, unit, *, filter_video_unit=False):
    """Return a deduplicated total/subtotal with a machine-readable audit."""
    recordings = [r for r in records if r.get("record_type") == "recording_summary"]
    selected = [r for r in recordings if not filter_video_unit or r.get("video_duration_unit") == unit]
    groups = defaultdict(list)
    issues = []
    for index, row in enumerate(selected):
        video = str(row.get("video_id") or "").strip()
        animal = str(row.get("animal_id") or "")
        if not video or (unit == "focal_animal_hours" and not animal.strip()):
            issues.append("A recording summary lacks a video_id" + (" or animal_id" if unit == "focal_animal_hours" else "") + ".")
            continue
        key = (video,) if unit == "camera_hours" else (video, animal)
        groups[key].append(row.get(field))
    known = []
    for key, values in groups.items():
        finite = [number(v) for v in values if math.isfinite(number(v)) and number(v) >= 0]
        if not finite:
            issues.append(f"{field} is missing for recording key {key!r}.")
        elif max(finite) - min(finite) > 1e-9:
            issues.append(f"Conflicting {field} values for recording key {key!r}; excluded from the subtotal.")
        else:
            known.append(finite[0])
    if filter_video_unit:
        unqualified = [r for r in recordings if r.get("video_duration_unit") not in {"camera_hours", "focal_animal_hours"}]
        if unqualified:
            issues.append("Some recording summaries have an unknown video-duration denominator.")
    if not selected:
        issues.append("No recording summaries with this duration denominator were supplied.")
    total = sum(known) if known and not issues else None
    return {
        "hours": total, "known_subtotal_hours": sum(known) if known else None,
        "denominator": unit, "status": "complete supplied recording inventory / author verification" if total is not None else "pending complete author records",
        "source": "deduplicated recording_summary rows", "recording_keys": len(groups),
        "complete_keys": len(known), "detail": " ".join(dict.fromkeys(issues)) or "Repeated matching recording summaries counted once. Completeness of the supplied inventory still requires author verification.",
    }


def _distinct(records, field):
    return list(dict.fromkeys(str(r[field]) for r in records if r.get(field) not in [None, ""]))


def author_facts_and_stages(metadata, audit, config):
    study = metadata.get("study", config.get("metadata", {})) or {}
    records = metadata.get("annotations") or []
    if not isinstance(records, list):
        records = []
    normalized = dict(study)
    aliases = {
        "video_duration_unit": "video_hours_unit", "labelled_hours": "annotated_hours",
        "selection_rules": "selection_rule", "time_sync_method": "synchronization_method",
        "night_annotation": "night_visibility_method",
    }
    for canonical, old in aliases.items():
        if normalized.get(canonical) in [None, ""] and normalized.get(old) not in [None, ""]:
            normalized[canonical] = normalized[old]
    for canonical, field in {"selection_rules": "selection_rule", "annotators": "annotator_id",
                             "time_sync_method": "synchronization_method", "night_annotation": "night_visibility_method",
                             "annotator_training": "annotator_training", "exclusion_reason": "exclusion_reason"}.items():
        if normalized.get(canonical) in [None, ""]:
            values = _distinct(records, field)
            normalized[canonical] = "; ".join(values) if values else None
    if normalized.get("time_sync_error") in [None, ""]:
        values = _distinct(records, "residual_sync_error_ms")
        if not values and normalized.get("residual_sync_error_ms") not in [None, ""]:
            values = [str(normalized["residual_sync_error_ms"])]
        normalized["time_sync_error"] = "; ".join(v + " ms" for v in values) if values else None
    if normalized.get("inter_rater_reliability") in [None, ""]:
        values = [str(r.get("agreement_metric")) + " = " + str(r.get("agreement_value"))
                  for r in records if r.get("record_type") == "agreement_assessment"
                  and r.get("agreement_metric") not in [None, ""] and r.get("agreement_value") is not None]
        normalized["inter_rater_reliability"] = "; ".join(dict.fromkeys(values)) or None
    required = ["video_hours", "video_duration_unit", "labelled_hours", "labelled_hours_includes_other",
                "selection_rules", "exclusion_reason", "annotators", "annotator_training",
                "inter_rater_reliability", "time_sync_method", "time_sync_error", "night_annotation",
                "collar_mounting", "annotation_protocol"]
    facts = [{"field": key, "value": normalized.get(key), "status": "provided / author verification" if normalized.get(key) not in [None, ""] else "pending author input"}
             for key in dict.fromkeys(required + list(study))]
    stages = []

    def supplied(stage, key, denominator):
        value = number(normalized.get(key))
        if not math.isfinite(value) or value < 0:
            return False
        qualified = denominator in {"camera_hours", "focal_animal_hours"}
        stages.append({"stage": stage, "hours": value if qualified else None,
            "known_subtotal_hours": value, "denominator": denominator or "pending duration denominator",
            "status": "provided study total / author verification" if qualified else "pending duration denominator",
            "source": "study metadata: " + key,
            "detail": "Author-provided total; inventory completeness is not independently established." if qualified else "A number was supplied without a supported duration denominator; it is not treated as a qualified total."})
        return True

    if not supplied("Available video", "video_hours", normalized.get("video_duration_unit")):
        units = [u for u in ["camera_hours", "focal_animal_hours"]
                 if any(r.get("record_type") == "recording_summary" and r.get("video_duration_unit") == u for r in records)]
        for unit in units or ["camera_hours"]:
            stages.append({"stage": "Available video", **duration_summary(records, "video_duration_hours", unit, filter_video_unit=True)})
    for label, key in [("Visible focal animals", "focal_animal_visible_hours"), ("Eligible observations", "eligible_hours")]:
        if not supplied(label, key, "focal_animal_hours"):
            stages.append({"stage": label, **duration_summary(records, key, "focal_animal_hours")})
    if not supplied("Annotated observations", "labelled_hours", "focal_animal_hours"):
        stages.append({"stage": "Annotated observations", **duration_summary(records, "annotated_hours", "focal_animal_hours")})
    stages[-1]["detail"] += " Includes Other: " + str(normalized.get("labelled_hours_includes_other") or "unknown") + "."
    summary = audit.get("summary", {})
    for label, key, unit in [("Imported sensor labels", "labelled_hours", "labeled sensor-hours"),
                             ("Retained label set", "modelling_hours", "sensor-hours before window exclusions")]:
        value = number(summary.get(key))
        stages.append({"stage": label, "hours": value if math.isfinite(value) else None,
            "known_subtotal_hours": None, "denominator": unit,
            "status": "computed sensor coverage" if math.isfinite(value) else "pending coverage audit",
            "source": "audit.json", "detail": "Computed sensor-sample duration; this is not an equivalent video-time denominator."})
    for stage in stages:
        if stage["source"].startswith("deduplicated"):
            facts.append({"field": stage["stage"] + " / " + stage["denominator"],
                          "value": stage["hours"], "status": stage["status"],
                          "known_subtotal_hours": stage["known_subtotal_hours"], "detail": stage["detail"]})
    return facts, stages
