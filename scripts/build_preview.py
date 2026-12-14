"""Regenerate the landing page from local study assets. No web resources."""
from pathlib import Path
import json
import tempfile

from validation_studio.field_api import SAMPLE
from validation_studio.field_engine import run_field
from validation_studio.field_jobs import trace
from validation_studio.recordings import load_recording
from validation_studio.runtime import digest

if __name__ == "__main__":
    frame, audit = load_recording(SAMPLE, paper_codes=True)
    frame["session"] = "1/" + frame.session.astype(str)
    with tempfile.TemporaryDirectory() as path:
        result = run_field(frame, Path(path), model_dir="motion-6", device="cpu")
    keep = ("windows", "classes", "counts", "bouts", "bout_count", "threshold")
    data = {"model": "motion-6", "audit": {**audit, "sha256": digest(SAMPLE), "name": SAMPLE.name},
            "trace": trace(frame), "result": {key: result[key] for key in keep}}
    (SAMPLE.parent.parent / "preview.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(audit, result["counts"], result["bout_count"], data["trace"]["seconds"], result["bouts"][:1])
