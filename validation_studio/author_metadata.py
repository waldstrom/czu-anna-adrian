"""Validate documentary study records without inventing missing observations."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path

from .runtime import now, write_json

TEMPLATE_ROOT = Path(__file__).resolve().parent.parent / "templates"
MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 10000
RECORD_TYPES = {
    "recording": "recording_summary", "recording_summary": "recording_summary",
    "video": "recording_summary", "behavior": "behavior_summary", "behaviour": "behavior_summary",
    "behavior_summary": "behavior_summary", "behaviour_summary": "behavior_summary",
    "agreement": "agreement_assessment", "agreement_assessment": "agreement_assessment",
}


def template(name: str) -> Path:
    if name not in {"animal_metadata.csv", "annotation_metadata.csv"}:
        raise ValueError("Unknown metadata template")
    return TEMPLATE_ROOT / name


def parse_metadata(animal_csv="", annotation_csv="", *, study=None, known_animals=None) -> dict:
    errors, warnings = [], []
    raw_texts = {"animal_csv": animal_csv, "annotation_csv": annotation_csv}
    parsed = {"animals": [], "annotations": []}
    sources = []
    for key, output, filename in [("animal_csv", "animals", "animal_metadata.csv"),
                                  ("annotation_csv", "annotations", "annotation_metadata.csv")]:
        value = raw_texts[key]
        if not isinstance(value, str):
            errors.append({"field": key, "message": f"{key} must contain CSV text."})
            continue
        if not value.strip():
            continue
        if len(value.encode("utf-8")) > MAX_BYTES:
            errors.append({"field": key, "message": f"{filename} exceeds the 2 MB metadata limit."})
            continue
        try:
            dialect = csv.Sniffer().sniff(value[:65536], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(io.StringIO(value.lstrip("\ufeff")), dialect=dialect)
        headers = [str(h).strip() for h in reader.fieldnames or []]
        if len(headers) != len(set(headers)) or not headers:
            errors.append({"field": key, "message": f"{filename} needs a unique header row."})
            continue
        reader.fieldnames = headers
        required = ["animal_id"] if output == "animals" else ["record_type"]
        if any(h not in headers for h in required):
            errors.append({"field": key, "message": f"{filename} must include: {', '.join(required)}."})
            continue
        expected = next(csv.reader(io.StringIO(template(filename).read_text(encoding="utf-8"))))
        extra = sorted(set(headers) - set(expected))
        if extra:
            warnings.append({"field": key, "message": f"Additional columns are preserved as author records: {', '.join(extra)}."})
        try:
            for number, row in enumerate(reader, 2):
                if number > MAX_ROWS + 1:
                    errors.append({"field": key, "message": f"{filename} exceeds {MAX_ROWS} metadata rows."})
                    break
                if None in row:
                    errors.append({"field": key, "row": number, "message": "This metadata row contains more values than headers; check CSV quoting."})
                    continue
                if not any(str(v or "").strip() for v in row.values()):
                    continue
                clean = {field: (row.get(field) or "") for field in dict.fromkeys(expected + headers)}
                # Identity retains its exact text, including 001 and NA.
                animal = clean.get("animal_id", "")
                if output == "animals" and not animal.strip():
                    errors.append({"field": key, "row": number, "message": "Every animal metadata row needs an animal_id."})
                if known_animals is not None and animal and animal not in known_animals:
                    warnings.append({"field": key, "row": number, "message": f"Animal {animal!r} is not present in the current sensor dataset; its author record remains separate."})
                if output == "annotations":
                    kind = str(clean["record_type"]).strip().lower().replace(" ", "_")
                    if kind not in RECORD_TYPES:
                        errors.append({"field": key, "row": number, "message": "record_type must be recording_summary, behavior_summary or agreement_assessment."})
                    else:
                        clean["record_type"] = RECORD_TYPES[kind]
                numeric = [field for field in clean if field.endswith(("_hours", "_hz", "_ms")) or field in {"bout_count", "agreement_value"}]
                for field in numeric:
                    text = str(clean[field]).strip()
                    if text.lower() in {"", "unknown", "na", "n/a", "not assessed", "not recorded"}:
                        clean[field] = None
                        continue
                    try:
                        value_number = float(text)
                        if not math.isfinite(value_number) or (value_number < 0 and field != "agreement_value"):
                            raise ValueError()
                        if field == "bout_count" and not value_number.is_integer():
                            raise ValueError()
                        clean[field] = int(value_number) if field == "bout_count" else value_number
                    except ValueError:
                        errors.append({"field": key, "row": number, "column": field, "message": f"{field} requires a finite {'whole ' if field == 'bout_count' else ''}number (or a blank for unknown)."})
                        clean[field] = None
                if output == "annotations":
                    unit = str(clean["video_duration_unit"]).strip().lower().replace("-", "_").replace(" ", "_")
                    unit = {"camera": "camera_hours", "focal": "focal_animal_hours", "animal_hours": "focal_animal_hours"}.get(unit, unit)
                    clean["video_duration_unit"] = unit
                    if clean["video_duration_hours"] is not None and unit not in {"camera_hours", "focal_animal_hours"}:
                        warnings.append({"field": key, "row": number, "message": "Video hours have no supported denominator. Use camera_hours or focal_animal_hours; these hours cannot be combined into a selection flow until their unit is defined."})
                    if clean["record_type"] == "recording_summary" and not str(clean["video_id"]).strip():
                        warnings.append({"field": key, "row": number, "message": "A video_id is needed to deduplicate camera-hour totals across animals. This record remains documentary only."})
                    if clean["record_type"] == "behavior_summary" and not str(clean["behavior"]).strip():
                        warnings.append({"field": key, "row": number, "message": "A behavior-summary row has no behavior label."})
                    if clean["record_type"] == "agreement_assessment" and clean["agreement_value"] is not None and not str(clean["agreement_metric"]).strip():
                        warnings.append({"field": key, "row": number, "message": "An agreement value needs a named metric and its scale."})
                    for earlier, later in [("eligible_hours", "annotated_hours"), ("annotated_hours", "sensor_matched_hours")]:
                        if clean[earlier] is not None and clean[later] is not None and clean[later] > clean[earlier]:
                            warnings.append({"field": key, "row": number, "message": f"{later} exceeds {earlier}; verify that both use the same scope and denominator."})
                parsed[output].append(clean)
        except csv.Error as exc:
            errors.append({"field": key, "message": f"Could not parse {filename}: {exc}"})
        sources.append({"filename": filename, "sha256": hashlib.sha256(raw_texts[key].encode("utf-8")).hexdigest(), "rows": len(parsed[output])})
    if not parsed["animals"]:
        warnings.append({"field": "animal_csv", "message": "Animal/deployment metadata have not been supplied. The corresponding report table will remain pending."})
    if not parsed["annotations"]:
        warnings.append({"field": "annotation_csv", "message": "Annotation-selection and agreement records have not been supplied. Sensor coverage cannot reconstruct missing video history."})
    if study is not None and not isinstance(study, dict):
        errors.append({"field": "study", "message": "Study metadata must be an object."})
    return {"schema_version": 1, "study": study if isinstance(study, dict) else {}, **parsed,
            "animal_csv": animal_csv if isinstance(animal_csv, str) else "", "annotation_csv": annotation_csv if isinstance(annotation_csv, str) else "",
            "source_files": sources, "updated_at": now(),
            "validation": {"ok": not errors, "errors": errors, "warnings": warnings,
                           "animal_rows": len(parsed["animals"]), "annotation_rows": len(parsed["annotations"])}}


def freeze_metadata(metadata: dict, output: Path) -> dict:
    """Persist exact author inputs and return a normalized publication payload."""
    directory = output / "author_metadata"
    directory.mkdir(parents=True, exist_ok=True)
    for key, name in [("animal_csv", "animal_metadata.csv"), ("annotation_csv", "annotation_metadata.csv")]:
        (directory / name).write_text(metadata.get(key) or template(name).read_text(encoding="utf-8"), encoding="utf-8")
    payload = {k: v for k, v in metadata.items() if k not in {"animal_csv", "annotation_csv"}}
    payload["source_files"] = [{**source, "path": "author_metadata/" + source["filename"]} for source in payload.get("source_files", [])]
    write_json(directory / "metadata.json", payload)
    illustration = Path(__file__).parent / "assets" / "collar_orientation_source.jpg"
    if illustration.exists():
        import shutil
        target = directory / illustration.name
        shutil.copyfile(illustration, target)
        payload["collar_image_path"] = str(target)
        payload["collar_image_source"] = "Original Fig. 1 supplied in Manuscript_XGBoost_model_proofread.docx; original orientation labels retained. Verify applicability to each deployment."
    return payload
