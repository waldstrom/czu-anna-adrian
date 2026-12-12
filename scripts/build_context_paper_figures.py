#!/usr/bin/env python3
"""Regenerate documented context figures, or plot a completed importance CSV."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validation_studio.context_figures import build_context_paper_figures, plot_importance_from_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "docs/figures/context_evidence.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--importance-csv", type=Path, help="Measured importance_raw.csv from a completed run")
    args = parser.parse_args()
    manifest = (plot_importance_from_csv(args.importance_csv, args.output_dir)
                if args.importance_csv else build_context_paper_figures(args.output_dir, args.evidence))
    print(f"Wrote {len(manifest['figures'])} figures to {args.output_dir}")
    if manifest.get("status") == "unavailable":
        print(manifest["reason"])


if __name__ == "__main__":
    main()
