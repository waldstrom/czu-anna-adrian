"""Run analysis and publication in a disposable, cancellable process."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import time
import traceback

from .author_metadata import freeze_metadata, parse_metadata
from .runtime import digest, now, read_json, write_json, visible_artifact


def source_fingerprint() -> dict:
    project = Path(__file__).resolve().parent.parent
    extensions = {".py", ".json", ".html", ".js", ".css", ".jpg", ".png", ".md"}
    files = [p for p in (project / "validation_studio").rglob("*") if p.is_file() and p.suffix in extensions]
    files += [project / "requirements-studio.txt"]
    record = {"recorded_at": now(), "files": {p.relative_to(project).as_posix(): digest(p) for p in sorted(files)},
              "git_commit": None, "working_tree_modified": None}
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, timeout=5)
        if revision.returncode == 0:
            record["git_commit"] = revision.stdout.strip()
            modified = subprocess.run(["git", "status", "--porcelain"], cwd=project, capture_output=True, text=True, timeout=5)
            record["working_tree_modified"] = bool(modified.stdout.strip()) if modified.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return record


def artifact_index(out: Path) -> list:
    excluded = {"report.json", "studio_result.json"}
    return [{"filename": path.relative_to(out).as_posix(), "label": path.name,
             "size_bytes": path.stat().st_size, "sha256": digest(path)}
            for path in sorted(out.rglob("*")) if visible_artifact(path, out) and
            not (path.parent == out and path.name in excluded) and not path.name.startswith(".pending-")]


def verify_analysis_inputs(result: dict, out: Path) -> dict:
    """Reject changed analysis evidence before mixing it into a new report.

    Author records and rendered documents are intentionally replaceable. Model
    inputs, predictions, measured summaries and comparison tables are frozen.
    """
    mutable_names = {"report.json", "studio_result.json", "campaign_report.json",
                     "reviewer_readiness.json", "methods_results_draft.md",
                     "additional_review_readiness.json", "additional_review_findings.json",
                     "publication_software_manifest.json", "report_regeneration.json"}
    mutable_dirs = {"author_metadata", "publication", "campaign_publication", "manuscript"}
    expected = {}
    def collect(record, prefix=Path()):
        for item in record.get("artifacts", []):
            name = item.get("filename")
            checksum = item.get("sha256")
            if name and checksum:
                relative = prefix / name
                if (relative.name not in mutable_names and not mutable_dirs.intersection(relative.parts)
                        and not any(part.startswith(".") for part in relative.parts)):
                    expected[relative.as_posix()] = checksum
        for scenario in record.get("scenarios", []):
            if scenario.get("result"):
                collect(scenario["result"], prefix / scenario["artifacts_path"])
    collect(result)
    if not expected:
        raise ValueError("The saved analysis has no source-artifact checksums; run a new analysis before producing a verified report.")
    changed = []
    for name, checksum in expected.items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or not path.is_file() or digest(path) != checksum:
            changed.append(name)
    if changed:
        raise ValueError("Saved analysis artifacts changed or are missing: " + ", ".join(changed[:12]) +
                         ". Restore the original files or run a new analysis; report generation was stopped.")
    return {"status": "verified", "checked_files": len(expected)}


def _ensure_excerpt(out: Path, config: dict, request: dict) -> None:
    """Older completed analyses can gain an example figure from unchanged input."""
    if (out / "sensor_excerpt.csv").exists():
        return
    source = Path(request.get("dataset_path", ""))
    expected = request.get("dataset", {}).get("sha256")
    if source.is_file() and expected and digest(source) == expected:
        from .engine import _prepare, _write_sensor_excerpt
        rows, audit = _prepare(source, config)
        if audit["ok"]:
            _write_sensor_excerpt(rows, audit["config"], out)


def _link_review_evidence(result: dict, out: Path) -> None:
    publication = result.get("publication") or {}
    entries = list(publication.get("figures", [])) + list(publication.get("tables", []))
    for item in result.get("reviewer_readiness", []):
        found = [entry for entry in entries if item["id"] in entry.get("reviewer_ids", [])]
        item["publication_outputs"] = [{"id": entry["id"], "title": entry.get("title"),
            "status": entry.get("status"), "files": entry.get("files", {})} for entry in found]
    if result.get("reviewer_readiness"):
        write_json(out / "reviewer_readiness.json", {"demo": result.get("demo", False),
            "note": "Publication files are evidence, not automatic acceptance of reviewer comments.",
            "items": result["reviewer_readiness"]})
    for item in result.get("additional_reviewer_readiness", []):
        related = set(item.get("related_review_ids", []))
        found = [entry for entry in entries if related.intersection(entry.get("reviewer_ids", []))]
        item["publication_outputs"] = [{"id": entry["id"], "title": entry.get("title"),
            "status": entry.get("status"), "files": entry.get("files", {})} for entry in found]
    if result.get("additional_reviewer_readiness"):
        write_json(out / "additional_review_readiness.json", {"demo": result.get("demo", False),
            "source_catalog_sha256": result.get("additional_review_source_sha256"),
            "note": "Additional Reviewer 1 comments retain pending author decisions. Generated outputs support the related review topic; they do not certify resolution of the whole comment.",
            "items": result["additional_reviewer_readiness"]})


def publish_single(result, config, out, request, metadata):
    from .reporting import add_review_outputs
    from .publication import generate_publication_bundle
    result["demo"] = bool(request.get("demo"))
    result["dataset"] = request["dataset"]
    result["kind"] = "single"
    _ensure_excerpt(out, config, request)
    payload = freeze_metadata(metadata, out)
    write_json(out / "publication_software_manifest.json", source_fingerprint())
    add_review_outputs(result, config, out, demo=result["demo"])
    result["publication"] = generate_publication_bundle(result, config, out, demo=result["demo"], metadata=payload)
    _link_review_evidence(result, out)
    result["artifacts"] = artifact_index(out)
    write_json(out / "report.json", result)
    write_json(out / "studio_result.json", result)
    return result


def publish_campaign(result, out, request, metadata, progress, cancelled):
    from .publication import generate_campaign_publication
    result["demo"] = bool(request.get("demo"))
    result["dataset"] = request["dataset"]
    result["kind"] = "campaign"
    freeze_metadata(metadata, out)
    write_json(out / "publication_software_manifest.json", source_fingerprint())
    baseline_id = result["baseline_id"]
    baseline_scenario = next(item for item in result["scenarios"] if item["id"] == baseline_id)
    relative = baseline_scenario.get("artifacts_path") or f"scenarios/{baseline_id}"
    directory = (out / relative).resolve()
    if not directory.is_relative_to(out.resolve()):
        raise ValueError("Invalid baseline artifact path")
    baseline = deepcopy(baseline_scenario.get("result")) or read_json(directory / "analysis_result.json") or read_json(directory / "report.json")
    if not baseline or baseline.get("status") != "completed":
        raise ValueError("The campaign has no completed baseline for the primary figures.")
    baseline_config = read_json(directory / "config.json") or baseline_scenario["config"]
    progress({"stage": "publication", "message": "Generating the primary figures and supplementary tables", "completed": 0, "total": 2})
    baseline = publish_single(baseline, baseline_config, directory, request, metadata)
    if cancelled():
        raise RuntimeError("Publication cancelled")
    baseline_scenario["publication"] = baseline["publication"]
    result["baseline_result"] = baseline
    result["reviewer_readiness"] = deepcopy(baseline.get("reviewer_readiness", []))
    result["additional_reviewer_readiness"] = deepcopy(baseline.get("additional_reviewer_readiness", []))
    result["additional_review_source_sha256"] = baseline.get("additional_review_source_sha256")
    progress({"stage": "publication", "message": "Generating comparison figures, tables and the combined report", "completed": 1, "total": 2})
    result["publication"] = generate_campaign_publication(result, out)
    _link_review_evidence(result, out)
    result["artifacts"] = artifact_index(out)
    write_json(out / "report.json", result)
    write_json(out / "studio_result.json", result)
    return result


def execute(run_dir: Path, *, report_only=False) -> int:
    request_kind = read_json(run_dir / "request.json", {}).get("kind")
    if request_kind == "workbench":
        if report_only:
            raise ValueError("Resume the workbench phase to retry reports from verified saved fits.")
        from .workbench import execute as execute_workbench
        return execute_workbench(run_dir)
    if request_kind == "revision_lab":
        if report_only:
            raise ValueError("Resume the next-test queue to finish reports from its verified saved analyses.")
        from .revision_lab import execute as execute_revision_lab
        return execute_revision_lab(run_dir)
    if request_kind == "multitemporal":
        if report_only:
            raise ValueError("Resume the additional test to retry reports using its verified completed fits.")
        from .multitemporal import execute as execute_multitemporal
        return execute_multitemporal(run_dir)
    if request_kind == "overnight":
        if read_json(run_dir / "status.json", {}).get("operation") == "finish_without_10hz":
            from .overnight import finalize_without_10hz
            return finalize_without_10hz(run_dir)
        if report_only:
            raise ValueError("Use the overnight resume action to regenerate incomplete stage reports without refitting.")
        from .overnight import execute as execute_overnight
        return execute_overnight(run_dir)
    from .engine import run_validation
    request = read_json(run_dir / "request.json")
    if not request:
        raise ValueError("No valid run request is present")
    state = read_json(run_dir / "status.json", {})
    out = run_dir / "artifacts"
    out.mkdir(exist_ok=True)
    notice = ("SYNTHETIC DEMONSTRATION: all scores in this run are generated examples, not study findings."
              if request.get("demo") else "USER-SUPPLIED STUDY DATA: verify input provenance, annotation quality and the scope of the validation.")
    (out / "data_source_notice.txt").write_text(notice + "\nOnly status=completed represents a finished evaluation.\n", encoding="utf-8")

    def cancelled():
        return (run_dir / "cancel.requested").exists()

    def progress(value):
        state.update(status="running", progress=value, updated_at=now())
        write_json(run_dir / "status.json", state)

    try:
        if report_only:
            publication_request = read_json(run_dir / "report_request.json", {})
            metadata = publication_request.get("metadata") or request.get("metadata") or parse_metadata(study=request["config"].get("metadata", {}))
            result = (read_json(run_dir / "analysis_result.json") or read_json(run_dir / "result.json") or read_json(out / "report.json"))
            if not result or result.get("status") != "completed":
                raise ValueError("Only a completed analysis can be rendered without refitting")
            integrity = verify_analysis_inputs(result, out)
            analysis_source = next((path for path in [run_dir / "analysis_result.json", run_dir / "result.json", out / "report.json"] if path.is_file()), None)
            write_json(out / "report_regeneration.json", {
                "generated_at": now(), "model_fits_repeated": False,
                "source_analysis_file": analysis_source.name if analysis_source else None,
                "source_analysis_sha256": digest(analysis_source) if analysis_source else None,
                "author_records_updated": bool(publication_request.get("use_current_metadata")),
                "author_record_sources": metadata.get("source_files", []),
                "analysis_artifact_integrity": integrity,
            })
            progress({"stage": "publication", "message": "Reusing completed model results; preparing reviewer figures and tables", "completed": 0, "total": 1})
        else:
            metadata = request.get("metadata") or parse_metadata(study=request["config"].get("metadata", {}))
            freeze_metadata(metadata, out)
            write_json(out / "software_manifest.json", source_fingerprint())
            progress({"stage": "starting", "message": "Checking data and constructing independent folds", "completed": 0, "total": 1})
            if request.get("kind") == "campaign" or request.get("campaign") is not None:
                from .experiments import run_campaign
                result = run_campaign(request["dataset_path"], request["config"], request["campaign"], out,
                                      progress=progress, cancelled=cancelled)
                result["kind"] = "campaign"
            else:
                result = run_validation(request["dataset_path"], request["config"], out,
                                        progress=progress, cancelled=cancelled)
                result["kind"] = "single"
            result["demo"] = bool(request.get("demo"))
            result["dataset"] = request["dataset"]
            write_json(run_dir / "analysis_result.json", result)
            state["analysis_completed_at"] = now()
        if cancelled():
            raise RuntimeError("Cancelled by the user")
        rendering_start = time.perf_counter()
        if result.get("kind") == "campaign":
            result = publish_campaign(result, out, request, metadata, progress, cancelled)
        else:
            progress({"stage": "publication", "message": "Rendering publication figures, tables, captions and the reviewer report", "completed": 0, "total": 1})
            result = publish_single(result, request["config"], out, request, metadata)
        if cancelled():
            raise RuntimeError("Publication cancelled by the user")
        result["publication_seconds"] = time.perf_counter() - rendering_start
        result["publication_generated_at"] = now()
        write_json(run_dir / "result.json", result)
        write_json(out / "report.json", result)
        write_json(out / "studio_result.json", result)
        progress({"stage": "manuscript", "message": "Preparing run-derived manuscript paragraphs and reviewer decisions", "completed": 0, "total": 1})
        # Keep the overall job running until every automatic deliverable has
        # been written, so a completion poll cannot race the ZIP download.
        # Editorial failures remain explicit without discarding fitted models.
        try:
            from .manuscript_store import write_manuscript_artifacts
            result["manuscript"] = write_manuscript_artifacts(run_dir, _publication_finalizing=True)
            result["artifacts"] = artifact_index(out)
        except Exception as exc:
            result["manuscript"] = {"status": "pending", "error": str(exc),
                "note": "The analysis is complete. Open the manuscript step to retry its evidence-bound drafts."}
            traceback.print_exc()
        if cancelled():
            raise RuntimeError("Manuscript preparation cancelled by the user")
        write_json(run_dir / "result.json", result)
        write_json(out / "report.json", result)
        write_json(out / "studio_result.json", result)
        state.update(status="completed", error=None, progress={"stage": "completed",
            "message": ("Figures, tables, captions and manuscript drafts are ready" if result["manuscript"]["status"] == "available"
                        else "Model outputs are ready; manuscript preparation needs attention"), "completed": 1, "total": 1})
    except Exception as exc:
        if cancelled():
            state.update(status="cancelled", error="Cancelled by the user. Partial publication files are not a complete report.")
        else:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
    finally:
        state.update(updated_at=now(), finished_at=now())
        write_json(run_dir / "status.json", state)
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    raise SystemExit(execute(args.run_dir.resolve(), report_only=args.report_only))

