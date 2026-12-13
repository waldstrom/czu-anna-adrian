"""# Red deer behavior inference

Use a trusted archive from the completed analysis. Verify its SHA-256 against
the independently saved run record before extracting or executing anything.
Python and joblib files can execute code. The internal hashes detect corruption,
they cannot authenticate the publisher. A public service should keep a fixed,
reviewed bundle on the server and accept only sensor data from clients.

## Run locally

1. Extract the archive into a new directory. Use the Python version recorded in
   manifest.json and install the matching runtime in a clean virtual environment
   with `python -m pip install -r requirements.txt`.
2. Inspect manifest.json for the available model names, class order and required
   sensor headers. Use the original sampling, units, coordinate axes, timestamp
   convention and preprocessing stage in config.json and feature_definitions.csv.
   Supply continuous recordings with a distinct session ID per deployment when
   the mapping requires one. Labels and externally calculated VeDBA are optional.
   The extractor computes VeDBA from acceleration whenever the model uses it.
3. Run `python predict.py MODEL recording.csv predictions.csv` here, replacing
   MODEL with an available name such as xgboost or random_forest. Add
   `--columns headers.json` for a JSON mapping of input keys to local headers,
   e.g. `{"acc_x": "Ax", "acc_y": "Ay", "acc_z": "Az"}`.
4. Read predictions.csv and predictions.csv.metadata.json for timestamps,
   class labels, the probability column map and audit warnings.

## Scope

These models were tuned separately and fitted on all eligible training windows.
The held-out scores describe the validation procedure. Deployment needs
independent validation on the intended population, instrumentation and setting.
Predictions force a known class on each usable window and probabilities may
be uncalibrated. Centered filters and context need future samples. Use complete
recordings for offline inference and keep gaps between sessions intact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def export_inference_bundle(out, config, fits, classes, environment, input_sha256):
    """Atomically package only the new all-data fits and their inference runtime."""
    from . import __version__
    from .features import effective_sensor_flags
    from .runtime import _replace_with_retry

    root = Path(__file__).resolve().parent
    out = Path(out)
    models = list(config["models"])
    if not config["deployment"]["fit_final"] or not models or [fit["model"] for fit in fits] != models:
        raise ValueError("Every requested model must have a separate all-data fit for inference.")
    files = {name: out / name for name in ("config.json", "deployment_fits.json",
             "feature_definitions.csv", "probability_columns.json")}
    for fit in fits:
        asset = f"models/{fit['model']}_final.joblib"
        if fit["model"] not in {"xgboost", "random_forest"} or fit["asset"] != asset:
            raise ValueError("Only a final deployment asset can be included in the inference bundle.")
        files[asset] = out / asset
    # Embedded source follows the training implementation, including any
    # optional feature variants. No source recordings or fold models are copied.
    for name in ("__init__", "engine", "features", "feature_parallel", "metrics", "motion_features", "multitemporal_features"):
        files[f"validation_studio/{name}.py"] = root / f"{name}.py"
    files["predict.py"] = Path(__file__).resolve()

    packages = environment["packages"]
    deps = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "psutil"]
    if "xgboost" in models:
        deps.append("xgboost-cpu" if packages.get("xgboost-cpu") else "xgboost")
    requirements = "".join(f"{name}=={packages[name]}\n" for name in deps if packages.get(name))
    generated = {"README.md": __doc__.encode("utf-8"), "requirements.txt": requirements.encode("utf-8")}
    flags = effective_sensor_flags(config)
    columns = config["columns"]
    required = ["animal_id", "acc_x", "acc_y", "acc_z"]
    required += ["timestamp"] if columns.get("timestamp") else ["date", "time"]
    if columns.get("session"):
        required += ["session"]
    if flags["include_magnetometer"]:
        required += ["mag_x", "mag_y", "mag_z"]
    manifest = {
        "format_version": 1, "studio_version": __version__, "python": environment["python"],
        "platform": environment["platform"], "input_sha256": input_sha256,
        "models": models, "classes": classes, "label_pooling": config["label_pooling"],
        "required_columns": {key: columns[key] for key in required},
        "effective_sensors": flags, "supplied_vedba_used": False,
        "created_utc": environment["created_utc"], "entry_point": "predict.py",
        "sha256": {**{name: _digest(path) for name, path in files.items()},
                   **{name: hashlib.sha256(data).hexdigest() for name, data in generated.items()}},
    }
    target = out / "inference_bundle.zip"
    with tempfile.TemporaryDirectory(dir=out, prefix=".inference-") as temp:
        pending = Path(temp) / target.name
        with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, path in files.items():
                archive.write(path, name)
            for name, data in generated.items():
                archive.writestr(name, data)
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        _replace_with_retry(str(pending), target)
    return {"archive": target.name, "sha256": _digest(target), "models": models, "classes": classes}


def main(argv=None):
    """Offline entry point extracted as predict.py alongside the exact runtime."""
    parser = argparse.ArgumentParser(description="Predict using a trusted all-data red deer model.")
    parser.add_argument("model", choices=("xgboost", "random_forest"))
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--columns", type=Path, help="Optional JSON header mapping.")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    asset = f"models/{args.model}_final.joblib"
    if manifest.get("format_version") != 1 or args.model not in manifest["models"] or asset not in manifest["sha256"]:
        parser.error("Select a model listed in this bundle's manifest.json.")
    for name, expected in manifest["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or _digest(path) != expected:
            parser.error("Missing or altered inference file: " + name)
    if args.output.exists() or Path(str(args.output) + ".metadata.json").exists():
        parser.error("Use a new output path to preserve existing data.")
    columns = json.loads(args.columns.read_text(encoding="utf-8")) if args.columns else None
    if args.columns and not isinstance(columns, dict):
        parser.error("Use a JSON object for the column mapping.")
    from validation_studio.engine import predict_csv
    result = predict_csv(args.recording, root / asset, args.output, columns)
    print(f"Saved {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
