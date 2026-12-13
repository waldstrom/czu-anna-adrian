"""Headless entry point for the same analysis/report pipeline as the browser.

python -m validation_studio.run --data study.csv --config config.json --output results --zip
python -m validation_studio.run --render-existing results --zip
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import uuid
import zipfile

from .author_metadata import parse_metadata
from .runtime import digest, now, read_json, write_json, visible_artifact


def archive(directory: Path) -> Path:
    target = directory / "reviewer-report.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as output:
        for path in sorted((directory / "artifacts").rglob("*")):
            if visible_artifact(path, directory / "artifacts"):
                output.write(path, path.relative_to(directory).as_posix())
        for name in ("status.json", "result.json", "analysis_result.json"):
            if (directory / name).exists():
                output.write(directory / name, name)
        request = read_json(directory / "request.json", {})
        import json
        output.writestr("config.json", json.dumps(request.get("config", {}), indent=2))
        if request.get("campaign") is not None:
            output.writestr("campaign.json", json.dumps(request["campaign"], indent=2))
        output.writestr("READ_ME.txt", "Publication figures, exact tables, captions and reproducibility records. The full source CSV is omitted. A deterministic short sensor excerpt used in the example figure is included. Refer to data_source_notice.txt and status.json before interpreting any results.\n")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate reviewer figures and tables from independent validation.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data", type=Path, help="Input sensor CSV")
    mode.add_argument("--render-existing", type=Path, help="Regenerate figures/tables without repeating completed model fits")
    parser.add_argument("--config", type=Path, help="Configuration exported by Validation Studio")
    parser.add_argument("--campaign", type=Path, help="Prespecified comparison-plan JSON")
    parser.add_argument("--full-review", action="store_true", help="Use the default reviewer-comparison plan and enable importance")
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--animal-metadata", type=Path)
    parser.add_argument("--annotation-metadata", type=Path)
    parser.add_argument("--plan-only", action="store_true", help="Write and display the campaign plan without fitting")
    parser.add_argument("--demo", action="store_true", help="Mark provided synthetic inputs and every output as a demonstration")
    parser.add_argument("--zip", action="store_true", help="Also assemble reviewer-report.zip")
    args = parser.parse_args(argv)
    from .worker import execute
    if args.render_existing:
        directory = args.render_existing.resolve()
        request = read_json(directory / "request.json")
        if not request:
            parser.error("The selected directory is not a saved Validation Studio run.")
        if args.animal_metadata or args.annotation_metadata:
            original = request.get("metadata", {})
            metadata = parse_metadata(
                args.animal_metadata.read_text(encoding="utf-8-sig") if args.animal_metadata else original.get("animal_csv", ""),
                args.annotation_metadata.read_text(encoding="utf-8-sig") if args.annotation_metadata else original.get("annotation_csv", ""),
                study=request["config"].get("metadata", {}))
            if not metadata["validation"]["ok"]:
                parser.error(str(metadata["validation"]["errors"]))
            write_json(directory / "report_request.json", {"metadata": metadata, "created_at": now(), "use_current_metadata": True})
        else:
            write_json(directory / "report_request.json", {
                "metadata": request.get("metadata") or parse_metadata(study=request["config"].get("metadata", {})),
                "created_at": now(), "use_current_metadata": False,
            })
        (directory / "cancel.requested").unlink(missing_ok=True)
        code = execute(directory, report_only=True)
    else:
        from .engine import audit_dataset, default_config, preview_splits
        from .experiments import default_plan, plan_experiments
        if not args.output:
            parser.error("--output is required for a new analysis.")
        if args.campaign and args.full_review:
            parser.error("Choose --campaign or --full-review, not both.")
        path = args.data.resolve()
        if not path.is_file():
            parser.error("The input CSV does not exist.")
        config = read_json(args.config) if args.config else default_config()
        if not isinstance(config, dict):
            parser.error("The configuration file must contain a JSON object.")
        config = config.get("config", config)
        if not isinstance(config, dict):
            parser.error("The exported configuration must contain a config object.")
        if args.full_review:
            config.setdefault("importance", {})["enabled"] = True
        audit = audit_dataset(path, config)
        if not audit["ok"]:
            parser.error(str(audit["errors"]))
        config = audit["config"]
        splits = preview_splits(path, config)
        if not splits["ok"]:
            parser.error(str(splits["errors"]))
        campaign = read_json(args.campaign) if args.campaign else default_plan() if args.full_review else None
        if args.campaign and not isinstance(campaign, dict):
            parser.error("The comparison-plan file must exist and contain a JSON object.")
        if campaign is not None:
            if not isinstance(campaign, dict):
                parser.error("The comparison-plan file must contain a JSON object.")
            campaign = campaign.get("plan", campaign.get("campaign", campaign))
            if not isinstance(campaign, dict):
                parser.error("The exported comparison plan must contain a plan object.")
        metadata = parse_metadata(args.animal_metadata.read_text(encoding="utf-8-sig") if args.animal_metadata else "",
                                  args.annotation_metadata.read_text(encoding="utf-8-sig") if args.annotation_metadata else "",
                                  study=config.get("metadata", {}))
        if not metadata["validation"]["ok"]:
            parser.error(str(metadata["validation"]["errors"]))
        directory = args.output.resolve()
        if directory.exists():
            if not directory.is_dir():
                parser.error("The output path must be a directory.")
            # A saved preflight is safe to replace after the user corrects it;
            # a directory containing any fitted run remains protected.
            existing = list(directory.iterdir())
            preflight_only = all(p.name in {"planned_comparisons.json", "artifacts"} for p in existing)
            artifact_dir = directory / "artifacts"
            if artifact_dir.exists():
                preflight_only = preflight_only and artifact_dir.is_dir() and not any(artifact_dir.iterdir())
            if existing and not preflight_only:
                parser.error("The output directory contains a saved run; choose a new directory or --render-existing.")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "artifacts").mkdir(exist_ok=True)
        if campaign is not None:
            plan = plan_experiments(path, config, campaign)
            write_json(directory / "planned_comparisons.json", plan)
            if not plan["ok"] or not plan["can_run"]:
                print("Comparison plan needs attention:", directory / "planned_comparisons.json")
                return 2
            if args.plan_only:
                print(directory / "planned_comparisons.json")
                return 0
        elif args.plan_only:
            parser.error("--plan-only requires a comparison campaign.")
        identifier = uuid.uuid4().hex
        dataset = {"id": identifier, "filename": path.name, "sha256": digest(path), "bytes": path.stat().st_size, "demo": args.demo}
        request = {"dataset_path": str(path), "dataset": dataset, "config": config, "demo": args.demo,
                   "kind": "campaign" if campaign is not None else "single", "campaign": campaign, "metadata": metadata}
        write_json(directory / "request.json", request)
        write_json(directory / "status.json", {"id": identifier, "dataset_id": identifier, "filename": path.name,
            "status": "queued", "kind": request["kind"], "demo": args.demo, "created_at": now(), "operation": "analysis"})
        write_json(directory / "artifacts" / "dataset_provenance.json", dataset)
        code = execute(directory)
    if code == 0:
        result = read_json(directory / "result.json", {})
        print("Reviewer report:", directory / "artifacts" / result.get("publication", {}).get("report_html", "report.json"))
        if args.zip:
            print("Evidence ZIP:", archive(directory))
    else:
        print("Run did not finish:", read_json(directory / "status.json", {}).get("error"), file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
