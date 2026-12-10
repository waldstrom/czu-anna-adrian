"""A disposable process runs each job; cancellation also stops estimator work."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import traceback

from .runtime import digest, now, read_json, write_json


def execute(run_dir: Path) -> int:
    from .engine import run_validation
    request = read_json(run_dir / "request.json")
    state = read_json(run_dir / "status.json", {})
    out = run_dir / "artifacts"
    out.mkdir(exist_ok=True)
    notice = ("SYNTHETIC DEMONSTRATION: all scores in this run are generated examples, not study findings."
              if request.get("demo") else "USER-SUPPLIED STUDY DATA: verify input provenance, annotation quality and the scope of the validation.")
    (out / "data_source_notice.txt").write_text(notice + "\nOnly status=completed represents a finished evaluation.\n", encoding="utf-8")
    project = Path(__file__).resolve().parent.parent
    source_files = [p for p in (project / "validation_studio").rglob("*") if p.is_file() and p.suffix in {".py", ".json", ".html", ".js", ".css"}]
    source_files += [project / "requirements-studio.txt"]
    software = {"files": {str(p.relative_to(project)).replace("\\", "/"): digest(p) for p in sorted(source_files)},
                "git_commit": None, "working_tree_modified": None}
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, timeout=5)
        if revision.returncode == 0:
            software["git_commit"] = revision.stdout.strip()
            modified = subprocess.run(["git", "status", "--porcelain"], cwd=project, capture_output=True, text=True, timeout=5)
            software["working_tree_modified"] = bool(modified.stdout.strip()) if modified.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    write_json(out / "software_manifest.json", software)

    def cancelled():
        return (run_dir / "cancel.requested").exists()

    def progress(value):
        state.update(status="running", progress=value, updated_at=now())
        write_json(run_dir / "status.json", state)

    try:
        progress({"stage": "starting", "message": "Checking data and constructing independent folds", "completed": 0, "total": 1})
        result = run_validation(request["dataset_path"], request["config"],
                                str(run_dir / "artifacts"), progress=progress,
                                cancelled=cancelled)
        if cancelled():
            state.update(status="cancelled", error="Cancelled by the user. Partial files are not final results.")
        else:
            from .reporting import add_review_outputs
            result["demo"] = bool(request.get("demo"))
            result["dataset"] = request["dataset"]
            add_review_outputs(result, request["config"], run_dir / "artifacts", demo=result["demo"])
            write_json(run_dir / "result.json", result)
            write_json(run_dir / "artifacts" / "report.json", result)
            write_json(run_dir / "artifacts" / "studio_result.json", result)
            state.update(status="completed", progress={"stage": "completed", "message": "Validation completed; results and reproducibility files are ready", "completed": 1, "total": 1})
    except Exception as exc:
        if cancelled():
            state.update(status="cancelled", error="Cancelled by the user. Partial files are not final results.")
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
    args = parser.parse_args()
    raise SystemExit(execute(args.run_dir.resolve()))
