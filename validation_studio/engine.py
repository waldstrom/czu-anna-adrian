"""Scientific backend for the local Validation Studio.

The legacy workflow remains separate. This engine partitions original rows,
recomputes features for every outer and inner partition, tunes only on inner
validation, and exports an auditable record of what was actually evaluated.
"""
from __future__ import annotations

import csv
import codecs
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib import metadata as import_metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import tempfile
import time
from typing import Callable
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from .features import (FeatureBatch, extract_features, feature_spec, effective_sensor_flags,
                       context_description, ordered_rows, target_mask as _target_mask)
from .multitemporal_features import context_config_errors
from .motion_features import motion_feature_spec
from .metrics import evaluate, cluster_bootstrap, paired_comparison, finite


class ValidationCancelled(RuntimeError):
    """Raised at cooperative cancellation checkpoints; partial outputs survive."""


class DatasetValidationError(ValueError):
    def __init__(self, message, audit=None):
        super().__init__(message)
        self.audit = audit


def default_config() -> dict:
    return {"columns": {k: None for k in ["animal_id", "timestamp", "date", "time", "session", "label",
             "acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z", "supplied_vedba"]},
        "sampling_hz": 10.0, "expected_animals": 7, "input_stage": "preprocessed", "other_policy": "keep",
        "timestamp_format": None, "timestamp_policy": "exact", "animal_id_policy": "literal",
        "unlabelled_policy": "legacy", "label_pooling": "off",
        "training": {"rare_phase_augmentation": False, "class_weight": "off"},
        "features": {"window_seconds": 1.0, "stride_seconds": 1.0, "target_hz": 10.0,
             "smoothing_samples": 5, "smoothing_polyorder": 2, "static_window_seconds": 2.0,
             "feature_set": "combined", "include_pose": False, "include_magnetometer": True,
             "include_vedba": True, "transition_policy": "drop", "multitemporal": "off", "motion": "off", "motion_source": "filtered"},
        "validation": {"strategy": "leave_one_animal_out", "n_splits": 7, "inner_splits": 3,
             "block_seconds": 15.0, "gap_seconds": 3.0, "seed": 42},
        "models": ["xgboost", "random_forest"], "tuning": {"trials": 20, "metric": "macro_f1", "threads": 2},
        "importance": {"enabled": False, "repeats": 5, "max_samples": 1000},
        "uncertainty": {"bootstrap_repeats": 1000}, "deployment": {"fit_final": False}, "metadata": {}}


def _merge(base, supplied):
    result = deepcopy(base)
    for key, value in (supplied or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_jsonable(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _write_sensor_excerpt(frame, config, output_dir):
    out = Path(output_dir)
    # A deterministic illustration of the actual imported signals. This is a
    # descriptive source excerpt, never a model-selection or training input.
    first_segment = frame.loc[frame["_segment"] == frame["_segment"].iloc[0]]
    excerpt = first_segment.loc[(first_segment["_time_ns"] - first_segment["_time_ns"].iloc[0]) < 60e9].head(10000)
    excerpt_columns = ["_row_id", "_animal", "_session", "_timestamp", "_label"] + [
        c for c in ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"] if c in excerpt]
    excerpt[excerpt_columns].rename(columns={"_row_id": "row_id", "_animal": "animal_id", "_session": "session_id",
        "_timestamp": "timestamp", "_label": "behavior"}).to_csv(out / "sensor_excerpt.csv", index=False)
    _write_json(out / "sensor_excerpt.json", {"selection": "First continuous segment in animal/session/time order; first 60 seconds, capped at 10000 native samples. Not selected by classification performance.",
        "input_stage": config["input_stage"], "sampling_hz": config["sampling_hz"], "rows": len(excerpt),
        "animal_id": str(excerpt["_animal"].iloc[0]), "session_id": str(excerpt["_session"].iloc[0]),
        "source_columns": config["columns"], "note": "These are imported sensor values before new filtering; preprocessed inputs are not relabeled as raw measurements."})


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_checkpoint_json(path, value):
    """Publish a checkpoint document only after its bytes are durable."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".pending-",
                                     dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        json.dump(_jsonable(value), stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


@contextmanager
def _validation_output_lock(out):
    """An OS-held lock survives no process, so power loss needs no stale-PID rule."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".validation.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another validation process is using this output directory. Wait for it to finish before resuming.") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _checkpoint_source_fingerprint():
    """Numerical implementation and package versions required for safe reuse."""
    root = Path(__file__).resolve().parent
    modules = ["engine.py", "prepared_cache.py", "source_identity.py", "features.py", "feature_parallel.py", "multitemporal_features.py", "motion_features.py", "importance.py", "metrics.py", "study_data.py", "__init__.py"]
    if (root / "animal_cache.py").is_file():
        modules.append("animal_cache.py")
    packages = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "xgboost-cpu", "optuna", "joblib"]:
        try:
            packages[name] = import_metadata.version(name)
        except import_metadata.PackageNotFoundError:
            packages[name] = None
    return {"files": {name: _sha(root / name) for name in modules}, "packages": packages,
            "python": platform.python_version()}


def _prepare_checkpoints(out, config, input_sha256, resume, execution_identity=None):
    folder = Path(out) / ".checkpoints"
    identity = {"schema_version": 1, "input_sha256": input_sha256,
                "config": _jsonable(config), "software": _checkpoint_source_fingerprint()}
    if execution_identity is not None:
        identity["execution"] = execution_identity
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    identity["fingerprint"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    manifest = folder / "run.json"
    if manifest.is_file():
        if not resume:
            raise ValueError("Output directory already contains checkpoints. Use resume=True or a fresh directory.")
        try:
            previous = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("The checkpoint run manifest is unreadable; previous evidence was left unchanged.") from exc
        if previous != identity:
            raise ValueError("Checkpoint identity mismatch: dataset, configuration, analysis source or package versions changed. Use a fresh output directory; previous evidence was left unchanged.")
    else:
        if resume and ((Path(out) / "report.json").exists() or (Path(out) / "split_manifest.csv").exists()
                       or any(folder.glob("fold_*"))):
            raise ValueError("This run has no verifiable checkpoint manifest. Preserve it and use a fresh directory; legacy partial results cannot be resumed safely.")
        folder.mkdir(parents=True, exist_ok=True)
        _atomic_checkpoint_json(manifest, identity)
    return identity


def _load_fold_checkpoint(out, identity, fold, models, expected_summary):
    """Read only checksummed JSON/CSV; model pickles are never loaded on resume."""
    out = Path(out)
    folder = out / ".checkpoints" / f"fold_{fold:02d}"
    if not folder.exists():
        return None
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if manifest["fingerprint"] != identity["fingerprint"] or manifest["fold"] != fold or manifest["models"] != models:
            raise ValueError("Fold identity does not match the frozen run.")
        expected_files = {(folder / "state.json").relative_to(out).as_posix()}
        expected_files.update((folder / f"{name}_predictions.csv").relative_to(out).as_posix() for name in models)
        expected_files.update(f"models/{name}_fold_{fold:02d}.joblib" for name in models)
        if set(manifest["files"]) != expected_files:
            raise ValueError("Fold artifact inventory is incomplete or unexpected.")
        for relative, checksum in manifest["files"].items():
            asset = (out / relative).resolve()
            if not asset.is_relative_to(out.resolve()) or not asset.is_file() or _sha(asset) != checksum:
                raise ValueError("Missing or changed checkpoint artifact: " + relative)
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        for field in ["fold", "train_row_hash", "test_row_hash", "train_rows", "test_rows"]:
            if state["summary"][field] != expected_summary[field]:
                raise ValueError("Saved fold split differs from the current deterministic split.")
        if {row["model"] for row in state["fold_metrics"]} != set(models) or len(state["fold_metrics"]) != len(models):
            raise ValueError("Saved fold does not contain exactly the requested completed models.")
        predictions = {}
        for name in models:
            table = pd.read_csv(folder / f"{name}_predictions.csv", keep_default_na=False,
                dtype={"animal_id": str, "session_id": str, "label": str, "prediction": str}, float_precision="round_trip")
            if table.empty or not table["model"].eq(name).all() or not table["fold"].eq(fold).all():
                raise ValueError("Invalid model/fold prediction checkpoint.")
            predictions[name] = table
        state["predictions"] = predictions
        return state
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Fold {fold} checkpoint verification failed: {exc}. Previous files were retained; do not mix this evidence into a new run.") from exc


def _adopt_verified_fold(source, out, identity, fold, models, summary):
    """Import a completed private job without fitting or trusting an unverified pickle."""
    source = Path(source)
    if json.loads((source / ".checkpoints" / "run.json").read_text(encoding="utf-8")) != identity:
        raise ValueError(f"Fold {fold} job has an incompatible checkpoint identity.")
    state = _load_fold_checkpoint(source, identity, fold, models, summary)
    if state is None:
        raise ValueError(f"Fold {fold} job has no completed checkpoint.")
    folder = out / ".checkpoints" / f"fold_{fold:02d}"
    if folder.exists():
        return _load_fold_checkpoint(out, identity, fold, models, summary)

    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)

    # Only complete immutable shard files are linked. A destination checkpoint
    # becomes visible after its models and the complete manifest are in place.
    with tempfile.TemporaryDirectory(prefix=".adopt-", dir=out) as tmp:
        for name in models:
            asset = f"{name}_fold_{fold:02d}.joblib"
            pending = Path(tmp) / asset
            link_or_copy(source / "models" / asset, pending)
            os.replace(pending, out / "models" / asset)
        pending = Path(tmp) / "fold"
        shutil.copytree(source / ".checkpoints" / folder.name, pending, copy_function=link_or_copy)
        os.replace(pending, folder)
    return state


def _save_fold_checkpoint(out, identity, fold, models, state, predictions, check):
    """A whole fold becomes reusable in one atomic directory rename."""
    out = Path(out)
    parent = out / ".checkpoints"
    destination = parent / f"fold_{fold:02d}"
    if destination.exists():
        raise ValueError("Refusing to overwrite a completed fold checkpoint.")
    check()
    pending = Path(tempfile.mkdtemp(prefix=f".pending-fold-{fold:02d}-", dir=parent))
    for name, table in predictions.items():
        asset = pending / f"{name}_predictions.csv"
        with asset.open("w", encoding="utf-8", newline="") as stream:
            table.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
    _atomic_checkpoint_json(pending / "state.json", state)
    files = {f".checkpoints/fold_{fold:02d}/{path.name}": _sha(path)
             for path in pending.iterdir() if path.is_file() and not path.name.startswith(".")}
    files.update({f"models/{name}_fold_{fold:02d}.joblib": _sha(out / "models" / f"{name}_fold_{fold:02d}.joblib")
                  for name in models})
    _atomic_checkpoint_json(pending / "manifest.json", {"schema_version": 1,
        "fingerprint": identity["fingerprint"], "fold": fold, "models": models, "files": files})
    check()
    os.replace(pending, destination)


def _csv_info(path, *, source_sha256=None):
    path = Path(path)
    if not path.is_file():
        raise ValueError("The selected input file does not exist.")
    with path.open("rb") as stream:
        head = stream.read(65536)
    encoding = "utf-8-sig"
    try:
        # A byte preview may end halfway through a valid UTF-8 character.
        text = codecs.getincrementaldecoder(encoding)().decode(head, final=False)
    except UnicodeDecodeError:
        encoding = "cp1252"
        text = head.decode(encoding)
    try:
        delimiter = csv.Sniffer().sniff(text, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return {"name": path.name, "size_bytes": path.stat().st_size,
            "sha256": source_sha256 or _sha(path), "delimiter": delimiter, "encoding": encoding}


def _read_csv(path, info=None, **kwargs):
    info = info or _csv_info(path)
    # IDs such as 001, NA and 1e3 are identifiers, never inferred numbers/NaNs.
    frame = pd.read_csv(path, sep=info["delimiter"], encoding=info["encoding"], dtype=str,
                        keep_default_na=False, na_filter=False, **kwargs)
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def _suggest(columns):
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in columns}
    aliases = {"animal_id": ["animalid", "animal", "deerid", "individualid", "individual", "id"],
        "timestamp": ["timestamp", "datetime", "dateandtime"], "date": ["date", "datum"],
        "time": ["timehhmmss", "time", "zeit"], "session": ["sessionid", "session", "deploymentid", "deployment"],
        "label": ["category", "behavior", "behaviour", "label", "activity"],
        "acc_x": ["accx", "accxsm", "accelerationx", "ax"], "acc_y": ["accy", "accysm", "accelerationy", "ay"],
        "acc_z": ["accz", "acczsm", "accelerationz", "az"],
        "mag_x": ["magx", "magxsm", "magnetometerx", "mx"],
        "mag_y": ["magy", "magysm", "magnetometery", "my"],
        "mag_z": ["magz", "magzsm", "magnetometerz", "mz"], "supplied_vedba": ["vedba"]}
    result = {key: next((norm[a] for a in choices if a in norm), None) for key, choices in aliases.items()}
    if not result["animal_id"] and columns:
        result["animal_id"] = columns[0]
    return result


def inspect_csv(path) -> dict:
    info = _csv_info(path)
    header = _read_csv(path, info, nrows=0)
    columns, preview, count = list(header.columns), [], 0
    # Large study tables contain many unused derived signals. Inspection needs
    # a count and eight rows, not every string value resident simultaneously.
    with pd.read_csv(path, sep=info["delimiter"], encoding=info["encoding"], dtype=str,
                     keep_default_na=False, na_filter=False, chunksize=50000) as reader:
        for chunk in reader:
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if len(preview) < 8:
                preview.extend(chunk.head(8 - len(preview)).to_dict("records"))
            count += len(chunk)
    return {"columns": columns, "preview": preview, "suggested_mapping": _suggest(columns),
            "row_count": count, "file_info": info}


def _config_errors(config):
    errors = []
    def check(condition, message):
        if not condition:
            errors.append({"code": "configuration", "message": message})
    try:
        for section in ["columns", "features", "validation", "tuning", "training", "importance", "uncertainty", "deployment", "metadata"]:
            if not isinstance(config.get(section), dict):
                raise ValueError(section + " must be an object.")
        f, v, t = config["features"], config["validation"], config["tuning"]
        hz, target = float(config["sampling_hz"]), float(f["target_hz"])
        numeric_values = [hz, target, config["expected_animals"], *[f[k] for k in ["window_seconds", "stride_seconds", "static_window_seconds", "smoothing_samples", "smoothing_polyorder"]],
            *[v[k] for k in ["n_splits", "inner_splits", "block_seconds", "gap_seconds", "seed"]], t["trials"], t["threads"],
            config["importance"]["repeats"], config["importance"]["max_samples"], config["uncertainty"]["bootstrap_repeats"]]
        if any(isinstance(value, bool) or not isinstance(value, (int, float, np.number)) for value in numeric_values):
            raise ValueError("Numeric settings must be JSON numbers, not strings or booleans.")
        if not all(np.isfinite(float(value)) for value in numeric_values):
            raise ValueError("All numeric settings must be finite; NaN and infinity are not accepted.")
        integers = [config["expected_animals"], f["smoothing_samples"], f["smoothing_polyorder"], v["n_splits"],
                    v["inner_splits"], v["seed"], t["trials"], t["threads"], config["importance"]["repeats"],
                    config["importance"]["max_samples"], config["uncertainty"]["bootstrap_repeats"]]
        if any(float(value) != int(value) for value in integers):
            raise ValueError("Counts, filter sizes, polynomial order and random seeds must be integers.")
        if any(value is not None and not isinstance(value, str) for value in config["columns"].values()):
            raise ValueError("Column mappings must be header strings or null.")
        if not isinstance(config["models"], list):
            raise ValueError("models must be a list of model names.")
        for value in [f["include_pose"], f.get("include_magnetometer", True), f.get("include_vedba", True),
                      config["importance"]["enabled"], config["deployment"]["fit_final"]]:
            if not isinstance(value, bool):
                raise ValueError("Feature, importance and deployment switches must be booleans.")
        check(0 <= int(v["seed"]) <= 2**31 - 1, "Random seed must be between 0 and 2147483647.")
        check(hz > 0 and target > 0 and target <= hz, "Sampling frequencies must be positive; target_hz cannot exceed acquisition sampling_hz.")
        if hz > 0 and target > 0:
            check(abs(hz / target - round(hz / target)) < 1e-7, "Acquisition rate must be an integer multiple of target_hz for point subsampling.")
        for key in ["window_seconds", "stride_seconds", "static_window_seconds"]:
            check(float(f[key]) > 0, key + " must be positive.")
            if config.get("timestamp_policy") not in {"uniform_within_second", "exact_elapsed"} and (key != "static_window_seconds" or f.get("include_vedba", True) or f["include_pose"]):
                check(abs(float(f[key]) * target - round(float(f[key]) * target)) < 1e-7 and round(float(f[key]) * target) >= 1,
                      key + " must contain an integer number of retained samples (at least one) when its derivation is enabled.")
        check(float(f["stride_seconds"]) >= float(f["window_seconds"]),
              "This validation engine requires non-overlapping feature windows (stride_seconds >= window_seconds).")
        sg, poly = int(f["smoothing_samples"]), int(f["smoothing_polyorder"])
        check(sg >= 1 and sg % 2 == 1, "Smoothing window must be an odd number of retained samples; use 1 to disable filtering.")
        check(poly >= 0 and (sg == 1 or poly < sg), "Smoothing polynomial order must be smaller than the smoothing window.")
        check(config["input_stage"] in {"raw", "preprocessed"}, "input_stage must be raw or preprocessed.")
        check(config["other_policy"] in {"keep", "exclude"}, "other_policy must be keep or exclude.")
        check(config.get("timestamp_policy", "exact") in {"exact", "exact_elapsed", "ordered_samples_within_second", "uniform_within_second"}, "Unknown timestamp_policy.")
        check(config.get("unlabelled_policy", "legacy") in {"legacy", "context_only"}, "Unknown unlabelled_policy.")
        check(config.get("label_pooling", "off") in {"off", "locomotion"}, "Unknown label_pooling.")
        check(config["training"].get("class_weight", "off") in {"off", "mild"}, "Unknown training.class_weight.")
        check(isinstance(config["training"].get("rare_phase_augmentation"), bool), "training.rare_phase_augmentation must be boolean.")
        if config.get("unlabelled_policy") == "context_only":
            check(config.get("timestamp_policy") == "exact_elapsed",
                  "Unlabelled sensor context requires recorded exact_elapsed timestamps.")
        # Original local-feature sensitivities can use the revised continuous
        # source at 2/3-second output or with raw blocked-time partitions. Target
        # eligibility still excludes every OTHER/0 centre, and feature/filter
        # support must remain wholly inside the assigned raw partition.
        # The richer branches retain their stricter one-second animal design.
        if config["training"].get("rare_phase_augmentation") or config.get("label_pooling") == "locomotion":
            check(config.get("timestamp_policy") == "exact_elapsed" and v["strategy"] == "leave_one_animal_out",
                  "Continuous unlabelled context, rare phase augmentation and pooling require exact_elapsed animal holdouts.")
            check(float(f["window_seconds"]) == 1 and float(f["stride_seconds"]) == 1,
                  "Continuous-context experiments retain one-second non-overlapping evaluation targets.")
        check(t.get("search_space", "standard") in {"standard", "expanded"}, "Unknown tuning.search_space.")
        check(config["importance"].get("detail", "sensor_family") in {"sensor_family", "multiscale"}, "Unknown importance.detail.")
        try:
            motion_feature_spec(config)
        except ValueError as exc:
            check(False, str(exc))
        check(config.get("animal_id_policy", "literal") in {"literal", "logger_individual_suffix"}, "Unknown animal_id_policy.")
        check(f["feature_set"] in {"combined", "acceleration", "invariant"}, "Unknown feature_set.")
        check(f["transition_policy"] in {"drop", "majority"}, "Unknown transition_policy.")
        for message in context_config_errors(config):
            check(False, message)
        check(v["strategy"] in {"leave_one_animal_out", "stratified_group", "blocked_time"}, "Unknown validation strategy.")
        check(int(config["expected_animals"]) >= 2, "expected_animals must be at least two.")
        check(int(v["n_splits"]) >= 2 and int(v["inner_splits"]) >= 2, "Outer and inner fold counts must be at least two.")
        check(float(v["block_seconds"]) > 0 and float(v["gap_seconds"]) >= 0, "Block duration must be positive; gap cannot be negative.")
        check(float(v["block_seconds"]) * hz >= 1, "A fixed time block must span at least one native sample period.")
        if config.get("timestamp_policy") == "uniform_within_second":
            check(float(v["block_seconds"]) >= 1 and float(v["block_seconds"]).is_integer(),
                  "Uniform-within-second reconstruction requires whole-second block lengths of at least 1 s, so a source second cannot cross temporal train/test/validation groups.")
            check(all(float(f[key]) >= 1e-9 for key in ["window_seconds", "stride_seconds", "static_window_seconds"]),
                  "Elapsed-time window durations must be at least one nanosecond.")
        check(int(t["trials"]) >= 1 and int(t["threads"]) >= 1, "At least one tuning trial and one thread are required.")
        check(t["metric"] in {"macro_f1", "accuracy"}, "Tuning metric must be macro_f1 or accuracy.")
        check(bool(config["models"]) and len(set(config["models"])) == len(config["models"]) and
              set(config["models"]).issubset({"xgboost", "random_forest"}), "Select unique supported model names.")
        check(int(config["importance"]["repeats"]) >= 1 and int(config["importance"]["max_samples"]) >= 1,
              "Importance repetitions and maximum samples must be positive.")
        check(int(config["uncertainty"]["bootstrap_repeats"]) >= 0, "Bootstrap repeats cannot be negative.")
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        errors.append({"code": "configuration", "message": "Invalid configuration value: " + str(exc)})
    return errors


def _raw_cache_key(config, sha, with_mag):
    # Bump the parser version when source interpretation or raw audit semantics change.
    settings = {name: config[name] for name in (
        "columns", "timestamp_format", "timestamp_policy", "animal_id_policy", "expected_animals",
        "sampling_hz", "input_stage", "other_policy", "unlabelled_policy")}
    settings.update(parser_version=1, pandas=pd.__version__, numpy=np.__version__, sha256=sha,
                    magnetometer=with_mag, decimal_comma=config["metadata"].get("decimal_separator") == ",")
    return hashlib.sha256(json.dumps(_jsonable(settings), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _csv_header(path, source_sha256=None):
    info = _csv_info(path, source_sha256=source_sha256)
    return info, list(_read_csv(path, info, nrows=0).columns)


def _resolved_mapping(mapping, columns):
    result = mapping.copy()
    for name, suggested in _suggest(columns).items():
        if result.get(name) in {None, ""}:
            result[name] = suggested
    return result


def _block_ids(frame, block_seconds):
    elapsed = (frame["_time_ns"] - frame["_segment_start_ns"]) / 1e9
    numbers = np.floor(elapsed / float(block_seconds)).astype(int)
    starts = frame["_segment"].ne(frame["_segment"].shift()) | numbers.ne(numbers.shift())
    names = frame.loc[starts, "_segment"].astype(str) + ":" + numbers[starts].astype(str)
    return names.to_numpy()[starts.to_numpy().cumsum() - 1]


def _prepare(path, supplied, for_inference=False, *, include_design_notices=True, audit_only=False, progress=None):
    # Standalone prediction archives use only the original CSV reader.
    if for_inference:
        return _prepare_csv(path, supplied, True, include_design_notices=include_design_notices)
    from .source_identity import registered_cache_dir, source_identity, source_unchanged

    directory = registered_cache_dir(path)
    if directory is None or (supplied is not None and not isinstance(supplied, dict)):
        if progress:
            progress({"stage": "raw_csv", "message": f"Reading {Path(path).name} and auditing the raw sensor rows."})
        return _prepare_csv(path, supplied, include_design_notices=include_design_notices)
    config = _merge(default_config(), supplied)
    if _config_errors(config):
        return _prepare_csv(path, supplied, include_design_notices=include_design_notices)

    from .prepared_cache import get_cached_csv_header, load_prepared, save_prepared

    sensors = effective_sensor_flags(config)
    with_mag = sensors["include_magnetometer"]
    for attempt in range(2):
        try:
            source = source_identity(path, directory)
        except (FileNotFoundError, PermissionError):
            return _prepare_csv(path, supplied, include_design_notices=include_design_notices)
        except OSError as exc:
            if attempt == 0:
                continue
            raise DatasetValidationError("Cannot verify the registered CSV: " + str(exc)) from exc
        try:
            header = get_cached_csv_header(directory, source.sha256, lambda: _csv_header(path, source.sha256),
                                           is_current=lambda: source_unchanged(path, source))
        except (OSError, ValueError, csv.Error):
            # Preserve the original diagnostic for an unreadable CSV header.
            return _prepare_csv(path, supplied, include_design_notices=include_design_notices)
        mapped = {**config, "columns": _resolved_mapping(config["columns"], header[1])}
        key = _raw_cache_key(mapped, source.sha256, with_mag)
        candidates = [key] if with_mag else [key, _raw_cache_key(mapped, source.sha256, True)]
        cached = None
        if progress:
            progress({"stage": "raw_cache", "message": f"Checking the prepared-data cache for {Path(path).name} (SHA-256 {source.sha256[:12]}…)."})
        for candidate in candidates:
            cached = load_prepared(directory, candidate, audit_only=audit_only)
            if cached is not None:
                frame, audit = cached
                # A new temporal grouping needs the timestamps for its block count.
                if frame is None and config["validation"]["block_seconds"] != audit["temporal_block_definition"]["block_seconds"]:
                    cached = load_prepared(directory, candidate)
                if cached is not None:
                    break
        if cached is None:
            if progress:
                progress({"stage": "raw_csv", "message": "No verified cache entry matches the source and import settings. Parsing the CSV and auditing the sensor rows."})
            frame, audit = _prepare_csv(path, supplied, include_design_notices=False, csv_header=header)
        else:
            frame, audit = cached
        if not source_unchanged(path, source):
            if progress:
                progress({"stage": "raw_cache", "message": "The source changed during preparation. Discarding this result."})
            continue
        if not audit["ok"]:
            return frame, audit
        if cached is None:
            if progress:
                progress({"stage": "raw_cache", "message": f"Writing {len(frame):,} audited rows to the prepared-data cache.", "rows": len(frame)})
            saved = save_prepared(directory, key, frame, {k: v for k, v in audit.items() if k != "config"})
            if progress:
                progress({"stage": "raw_cache", "message": "Prepared-data cache saved." if saved else "Cache write unavailable. Continuing with the audited data in memory."})
        elif progress:
            count = audit["summary"]["row_count"]
            payload = "audit" if frame is None else "sensor table and audit"
            progress({"stage": "raw_cache", "message": f"Restored the verified {payload} from cache ({count:,} source rows).", "rows": count})

        # Audit and frame belong to this call. Reapply the current design to the
        # verified source interpretation; model settings never select a raw cache.
        audit["config"] = _jsonable(mapped)
        audit["effective_sensor_flags"] = sensors
        temporal = audit["temporal_block_definition"]
        if temporal["block_seconds"] != config["validation"]["block_seconds"]:
            frame["_block"] = _block_ids(frame, config["validation"]["block_seconds"])
            temporal.update(block_seconds=float(config["validation"]["block_seconds"]), block_count=int(frame["_block"].nunique()))
        temporal["gap_seconds"] = float(config["validation"]["gap_seconds"])
        labels = pd.Series(audit["summary"]["classes"])
        audit["summary"]["modelled_classes"] = sorted(set(_pooled_labels(labels[_target_mask(labels, config)], config)))
        if include_design_notices:
            audit["warnings"].extend(_design_notices(config, audit["summary"]["animal_count"]))
        if frame is not None and not audit_only and not with_mag and "mag_x" in frame:
            frame = pd.DataFrame({name: frame[name] for name in frame if name not in {"mag_x", "mag_y", "mag_z"}},
                                 index=frame.index, copy=False)
        return None if audit_only else frame, audit
    raise DatasetValidationError("The registered CSV changed during preparation. Retry after the file finishes updating.")


def _prepare_csv(path, supplied, for_inference=False, *, include_design_notices=True, csv_header=None):
    if supplied is not None and not isinstance(supplied, dict):
        return pd.DataFrame(), {"ok": False, "errors": [{"code": "configuration", "message": "Configuration must be an object."}],
            "warnings": [], "summary": {}, "animals": [], "classes": [], "coverage": [], "config": default_config()}
    config = _merge(default_config(), supplied)
    errors, notices = _config_errors(config), []
    result = {"ok": False, "errors": errors, "warnings": notices, "summary": {}, "animals": [], "classes": [],
              "coverage": [], "config": config}
    if errors:
        return pd.DataFrame(), result
    try:
        info, header = csv_header or _csv_header(path)
    except Exception as exc:
        errors.append({"code": "csv", "message": "Cannot read the CSV: " + str(exc)})
        return pd.DataFrame(), result
    result["file_info"] = info
    sensor_flags = effective_sensor_flags(config)
    result["effective_sensor_flags"] = sensor_flags
    mapping = config["columns"] = _resolved_mapping(config["columns"], header)
    if config.get("timestamp_policy") == "uniform_within_second" and str(mapping.get("session") or "").strip().casefold() == "bookmark number":
        errors.append({"code": "annotation_bookmark_session", "message": "Bookmark number is annotation metadata, not a verified recording session. Leave session unmapped or use a true deployment/session field so overlapping source seconds remain in one validation group."})
    required = ["animal_id", "acc_x", "acc_y", "acc_z"]
    if not for_inference:
        required += ["label"]
    if sensor_flags["include_magnetometer"]:
        required += ["mag_x", "mag_y", "mag_z"]
    if mapping.get("timestamp"):
        required += ["timestamp"]
    else:
        required += ["date", "time"]
    for key in required:
        if not mapping.get(key) or mapping[key] not in header:
            errors.append({"code": "missing_column", "message": f"Map the required {key} column to an existing CSV header."})
    inactive = {"supplied_vedba"}
    if for_inference:
        # A training CSV can contain labels or additional date/time columns
        # alongside its timestamp. New sensor recordings need none of those.
        inactive.add("label")
        if mapping.get("timestamp"):
            inactive.update({"date", "time"})
    if not sensor_flags["include_magnetometer"]:
        inactive.update({"mag_x", "mag_y", "mag_z"})
    for key, name in mapping.items():
        if key in inactive:
            continue
        if name and name not in header:
            errors.append({"code": "unknown_column", "message": f"The mapped {key} column {name!r} is not present."})
    names = [mapping[k] for k in required if mapping.get(k)]
    if len(names) != len(set(names)):
        errors.append({"code": "duplicate_mapping", "message": "A CSV column cannot serve as both metadata/label and a sensor, or as two required fields."})
    metadata_columns = {mapping.get(k) for k in ["animal_id", "label", "timestamp", "date", "time", "session"]} - {None, ""}
    sensor_columns = {mapping.get(k) for k in ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z"]
                      if k not in inactive} - {None, ""}
    if metadata_columns & sensor_columns:
        errors.append({"code": "metadata_predictor", "message": "Metadata/annotation columns cannot also be mapped to sensor predictors."})
    if errors:
        return pd.DataFrame(), result
    selected = {name for key, name in mapping.items() if key not in inactive and name in header}
    # Annotation bookmarks are audit metadata only, never recording sessions,
    # split groups or predictors. Overlapping bookmarks share one source second.
    if config.get("timestamp_policy") == "uniform_within_second" and "Bookmark number" in header:
        selected.add("Bookmark number")
    try:
        raw = _read_csv(path, info, usecols=lambda name: str(name).strip() in selected)
    except Exception as exc:
        errors.append({"code": "csv", "message": "Cannot read mapped CSV fields: " + str(exc)})
        return pd.DataFrame(), result
    if not len(raw):
        errors.append({"code": "empty_csv", "message": "The CSV has no data rows."})
        return pd.DataFrame(), result
    frame = pd.DataFrame({"_row_id": np.arange(len(raw)), "_animal": raw[mapping["animal_id"]].astype(str),
                          "_label": "_unlabelled" if for_inference else raw[mapping["label"]].astype(str).str.strip()})
    frame["_source_animal"] = frame["_animal"]
    frame["_session"] = raw[mapping["session"]].astype(str) if mapping.get("session") else "recording"
    identity = pd.DataFrame({"source_animal_id": frame["_animal"], "animal_id": frame["_animal"], "logger_id": ""})
    if config.get("animal_id_policy") == "logger_individual_suffix":
        parsed = frame["_animal"].str.extract(r"^(?P<logger_id>[0-9]+)_(?P<animal_id>DT[1-9][0-9]*)$")
        invalid_identity = parsed.isna().any(axis=1)
        if invalid_identity.any():
            errors.append({"code": "animal_id_format", "message": "The selected logger/individual policy requires IDs such as 032_DT1. The DT suffix is the biological individual; the logger prefix is hardware metadata.",
                "rows": frame.loc[invalid_identity, "_row_id"].head(10).tolist()})
            return pd.DataFrame(), result
        identity[["animal_id", "logger_id"]] = parsed[["animal_id", "logger_id"]]
        frame["_animal"] = parsed["animal_id"]
        # Hardware replacement cannot join filter support, while all deployments
        # of the same DT individual still share the outer animal holdout.
        frame["_session"] = frame["_session"] + "|logger:" + parsed["logger_id"]
        notices.append({"code": "animal_identity_suffix", "message": "Validation groups use the unique DT individual suffix. Logger prefixes and full source IDs remain metadata; logger reuse does not create a shared biological individual."})
    crosswalk = identity.groupby(["source_animal_id", "animal_id", "logger_id"], sort=True, dropna=False).size().rename("rows").reset_index()
    result["identity"] = {"policy": config.get("animal_id_policy", "literal"), "crosswalk": crosswalk.to_dict("records"),
        "predictors": False, "source_column": mapping["animal_id"],
        "definition": "The biological animal identifier defines grouped validation. Original identifiers and logger hardware are retained for provenance and never used as model features."}
    for field in ["_animal", "_label", "_session"]:
        invalid = frame[field].str.strip().eq("")
        if invalid.any():
            errors.append({"code": "missing_" + field[1:], "message": f"{int(invalid.sum())} rows have a blank {field[1:]}.",
                           "rows": frame.loc[invalid, "_row_id"].head(10).tolist()})
    stamp = raw[mapping["timestamp"]] if mapping.get("timestamp") else raw[mapping["date"]] + " " + raw[mapping["time"]]
    fmt = config.get("timestamp_format")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            frame["_timestamp"] = pd.to_datetime(stamp, format=fmt or "mixed", dayfirst=not bool(fmt), utc=True, errors="coerce")
    except Exception as exc:
        errors.append({"code": "timestamp_format", "message": str(exc)})
        return pd.DataFrame(), result
    invalid = frame["_timestamp"].isna()
    if invalid.any():
        errors.append({"code": "invalid_timestamp", "message": f"{int(invalid.sum())} timestamps could not be parsed. No rows were silently discarded.",
                       "rows": frame.loc[invalid, "_row_id"].head(10).tolist()})
    reconstructed = False
    if config.get("timestamp_policy") == "uniform_within_second" and not invalid.any():
        frame["_source_timestamp"] = frame["_timestamp"].copy()
        frame["_source_second_ns"] = frame["_timestamp"].astype("int64")
        frame["_source_line"] = frame["_row_id"] + 2
        if "Bookmark number" in raw:
            frame["_bookmark"] = raw["Bookmark number"].astype(str)
        if not frame["_timestamp"].eq(frame["_timestamp"].dt.floor("s")).all():
            errors.append({"code": "timestamp_reconstruction", "message": "Uniform-within-second reconstruction requires original whole-second timestamps. Use exact timing for a source with genuine subsecond times."})
        else:
            keys = ["_animal", "_session", "_source_second_ns"]
            grouped = frame.groupby(keys, sort=False)
            frame["_bucket_count"] = grouped["_row_id"].transform("size").astype(np.int64)
            frame["_bucket_rank"] = grouped.cumcount().astype(np.int64)
            frame["_source_bucket"] = grouped.ngroup().astype(np.int64)
            original_delta = frame.groupby(["_animal", "_session"], sort=False)["_source_second_ns"].diff()
            source_backsteps = int((original_delta < 0).sum())
            offsets = (frame["_bucket_rank"].to_numpy(dtype=np.int64) * 1_000_000_000) // frame["_bucket_count"].to_numpy(dtype=np.int64)
            frame["_timestamp"] = pd.to_datetime(frame["_source_second_ns"].to_numpy() + offsets, utc=True)
            frame["_sample_end_ns"] = frame["_source_second_ns"].to_numpy() + (
                (frame["_bucket_rank"].to_numpy(dtype=np.int64) + 1) * 1_000_000_000) // frame["_bucket_count"].to_numpy(dtype=np.int64)
            counts = grouped.size()
            reconstructed = True
            result["timestamp_reconstruction"] = {
                "policy": "uniform_within_second", "algorithm": "t + rank/n seconds, rounded down to nanoseconds; rank starts at zero and follows original CSV order within each source bucket",
                "grouping": ["biological animal identifier", "true session including logger hardware", "original whole-second timestamp"],
                "bookmarks_define_sessions": False, "source_rows": len(frame), "retained_rows": len(frame), "rows_deleted": 0,
                "source_second_buckets": len(counts), "minimum_rows_per_second": int(counts.min()),
                "maximum_rows_per_second": int(counts.max()), "rows_per_second_histogram": {str(k): int(v) for k, v in counts.value_counts().sort_index().items()},
                "source_backwards_steps": source_backsteps, "chronological_sort_after_assignment": True,
                "subsecond_times_measured": False, "native_sampling_hz_verified": False,
                "nominal_sampling_hz": float(config["sampling_hz"]), "repetition_policy": "Retain repeated/overlapping records and labels; flag source lines without deduplication. Whole source seconds stay in one train/test/validation/embargo partition.",
                "duration_basis": "Each retained source row is assigned 1/n of its source second; these are reconstructed durations, not independently measured recording time.",
                "filter_caveat": "SG operates on sample indices with variable physical duration. Static estimation and feature windows use reconstructed elapsed time; nominal target_hz denotes only an optional row-thinning ratio.",
                "line_number_basis": "_source_line = data row index + 2 for single-line CSV records; timestamp_row_audit.csv additionally records exact physical CSV start/end lines when the source file is supplied."}
            notices.append({"code": "uniform_timestamp_reconstruction", "message": "User-authorized uniform-within-second timestamps use each bucket's actual exported row count, retain all rows and repetition flags, and sort source backsteps chronologically. They are assumed times, not recovered measured timestamps or proof of fixed 10 Hz acquisition."})
    if config.get("timestamp_policy") == "ordered_samples_within_second" and not invalid.any():
        hz = float(config["sampling_hz"])
        original_delta = frame.groupby(["_animal", "_session"], sort=False)["_timestamp"].diff()
        counts = frame.groupby(["_animal", "_session", "_timestamp"], sort=False)["_row_id"].transform("size")
        whole_seconds = frame["_timestamp"].eq(frame["_timestamp"].dt.floor("s")).all()
        if hz != int(hz) or hz < 1 or not whole_seconds or not counts.eq(int(hz)).all() or (original_delta < pd.Timedelta(0)).any():
            errors.append({"code": "timestamp_reconstruction", "message": "Ordered-sample reconstruction requires an integer native rate, whole-second timestamps, exactly sampling_hz rows in every present animal/session/second, and chronological original row order. Partial or repeated second buckets cannot be reconstructed safely."})
        else:
            offset = frame.groupby(["_animal", "_session", "_timestamp"], sort=False).cumcount() / hz
            frame["_timestamp"] += pd.to_timedelta(offset, unit="s")
            reconstructed = True
            notices.append({"code": "timestamp_reconstructed", "message": "Subsecond times were explicitly reconstructed from the declared native sample order. Every observed second contained exactly the declared sample count. This assumes complete, correctly ordered native samples; timing accuracy was not independently measured."})
    sensors = ["acc_x", "acc_y", "acc_z"]
    if sensor_flags["include_magnetometer"]:
        sensors += ["mag_x", "mag_y", "mag_z"]
    for key in sensors:
        # Logger axes are quantized. Parse each distinct spelling once, then
        # restore the original row order, including every invalid reading.
        codes, spellings = pd.factorize(raw[mapping[key]], sort=False, use_na_sentinel=False)
        text = pd.Series(spellings).str.strip()
        if config.get("metadata", {}).get("decimal_separator") == ",":
            text = text.str.replace(",", ".", regex=False)
        frame[key] = pd.to_numeric(text, errors="coerce").to_numpy()[codes]
        bad = ~np.isfinite(frame[key].to_numpy(dtype=float))
        if bad.any():
            errors.append({"code": "invalid_sensor", "message": f"{int(bad.sum())} rows contain missing/nonfinite/nonnumeric values in {mapping[key]}. Raw values are never filled with zero.",
                           "rows": frame.loc[bad, "_row_id"].head(10).tolist()})
    del raw, stamp
    animals = sorted(frame["_animal"].unique().tolist())
    if not for_inference and len(animals) != int(config["expected_animals"]):
        errors.append({"code": "animal_count", "message": f"Found {len(animals)} distinct animal identifiers; expected {config['expected_animals']}. IDs remain literal strings.",
                       "animals": animals})
    dupe = frame.duplicated(["_animal", "_session", "_timestamp"], keep=False)
    if dupe.any():
        errors.append({"code": "duplicate_timestamp", "message": f"{int(dupe.sum())} rows share an animal/session timestamp. Supply actual subsecond times; the engine does not invent them.",
                       "rows": frame.loc[dupe, "_row_id"].head(10).tolist()})
    result["summary"] = {"row_count": len(frame), "animal_count": len(animals), "sampling_hz": config["sampling_hz"],
                         "animal_id_policy": config.get("animal_id_policy", "literal"),
                         "source_identifier_count": int(crosswalk["source_animal_id"].nunique()),
                         "logger_count": int(crosswalk["logger_id"].nunique()) if config.get("animal_id_policy") == "logger_individual_suffix" else None,
                         "input_stage": config["input_stage"], "timestamp_reconstructed": reconstructed,
                         "classes": sorted(frame["_label"].unique().tolist())}
    if errors:
        return frame, result
    frame = frame.sort_values(["_animal", "_session", "_timestamp"], kind="stable").reset_index(drop=True)
    frame["_time_ns"] = frame["_timestamp"].astype("int64")
    time_values = frame["_time_ns"].to_numpy(dtype=np.int64)
    same_recording = frame["_animal"].eq(frame["_animal"].shift()) & frame["_session"].eq(frame["_session"].shift())
    delta = pd.Series(np.r_[0, np.diff(time_values)]/1e9, index=frame.index).where(same_recording)
    expected = 1.0 / float(config["sampling_hz"])
    positive = delta[delta > 0]
    uniform_time = config.get("timestamp_policy") == "uniform_within_second"
    exact_elapsed = config.get("timestamp_policy") == "exact_elapsed"
    if len(positive):
        observed = float(positive.median())
        result["summary"]["reconstructed_median_interval_seconds" if uniform_time else "observed_median_hz"] = observed if uniform_time else 1.0 / observed
        if not uniform_time and abs(observed - expected) > expected * .1:
            (notices if exact_elapsed else errors).append({"code": "sampling_rate", "message": f"Median timestamp spacing implies {1/observed:.6g} Hz, different from nominal {config['sampling_hz']} Hz. " +
                ("All recorded samples and elapsed times are retained; nominal Hz is not used to invent sample times." if exact_elapsed else "Resolve the specified sampling rate before fixed-rate extraction.")})
    gaps = (frame.groupby(["_animal", "_session"], sort=False)["_source_second_ns"].diff() > 1_000_000_000
            if uniform_time else delta > expected * 1.5)
    irregular = (pd.Series(False, index=frame.index) if uniform_time else
                 delta.notna() & ~gaps & ((delta - expected).abs() > expected * .2))
    if irregular.any():
        (notices if exact_elapsed else errors).append({"code": "irregular_sampling", "message": f"{int(irregular.sum())} within-recording intervals differ by over 20% from the nominal sampling period. " +
            ("Elapsed-time feature extraction retains these recorded timestamps without replacing them." if exact_elapsed else "Resolve timing before fixed-rate feature extraction.")})
    if gaps.any():
        notices.append({"code": "recording_gaps", "message": f"{int(gaps.sum())} recording gaps were found. They create separate signal segments and no feature/filter crosses them."})
    boundary = delta.isna() | gaps
    frame["_segment"] = boundary.cumsum().astype(int)
    frame["_ordinal"] = frame.groupby("_segment", sort=False).cumcount()
    frame["_segment_start_ns"] = frame.groupby("_segment", sort=False)["_time_ns"].transform("min")
    if exact_elapsed:
        # Intervals end at the next real sample. Only each segment's final
        # sample needs a duration estimate; use its median observed spacing,
        # falling back to the declared nominal period for singleton segments.
        within_delta = pd.Series(np.r_[0, np.diff(time_values)], index=frame.index).where(~boundary)
        typical = within_delta.groupby(frame["_segment"], sort=False).transform("median").fillna(expected*1e9)
        end_values = np.r_[time_values[1:], 0]
        final_sample = frame["_segment"].ne(frame["_segment"].shift(-1)).to_numpy()
        end_values[final_sample] = time_values[final_sample] + np.rint(typical.to_numpy()[final_sample]).astype(np.int64)
        frame["_sample_end_ns"] = end_values
    bout_start = boundary | frame["_label"].ne(frame["_label"].shift())
    bout_number = bout_start.cumsum()
    bout_ids = "bout-" + bout_number[bout_start].astype(str)
    frame["_bout"] = bout_ids.to_numpy()[bout_number.to_numpy() - 1]
    # Block IDs use observed recording segments, avoiding falsely continuous
    # intervals through gaps or across explicit deployments.
    frame["_block"] = _block_ids(frame, config["validation"]["block_seconds"])
    frame["_sample_duration_seconds"] = (1.0 / frame["_bucket_count"] if uniform_time else
        (frame["_sample_end_ns"]-frame["_time_ns"])/1e9 if exact_elapsed else expected)
    coverage = frame.groupby(["_animal", "_label"], sort=True).agg(samples=("_row_id", "size"), bouts=("_bout", "nunique"),
                                                                 seconds=("_sample_duration_seconds", "sum")).reset_index()
    result["coverage"] = coverage.rename(columns={"_animal": "animal_id", "_label": "label"}).to_dict("records")
    for animal, group in frame.groupby("_animal", sort=True)[["_segment", "_sample_duration_seconds", "_label"]]:
        result["animals"].append({"animal_id": animal, "rows": len(group), "sessions": int(group["_segment"].nunique()),
            "seconds": float(group["_sample_duration_seconds"].sum()), "classes": sorted(group["_label"].unique().tolist())})
    for label, group in frame.groupby("_label", sort=True)[["_animal", "_sample_duration_seconds", "_bout"]]:
        result["classes"].append({"label": label, "samples": len(group), "seconds": float(group["_sample_duration_seconds"].sum()),
            "bouts": int(group["_bout"].nunique()), "animals": int(group["_animal"].nunique())})
    excluded = ~_target_mask(frame["_label"], config)
    result["summary"].update(session_count=int(frame["_segment"].nunique()), labelled_hours=float(frame["_sample_duration_seconds"].sum())/3600,
        modelling_hours=float(frame.loc[~excluded, "_sample_duration_seconds"].sum())/3600, excluded_other_rows=int(excluded.sum()),
        nominal_sample_hours=len(frame)/float(config["sampling_hz"])/3600,
        duration_basis=("reconstructed 1/n share of each observed source second" if uniform_time else
                        "recorded intervals to next sample; final sample per segment uses its median spacing (nominal period for singleton)" if exact_elapsed else
                        "row count divided by configured sampling_hz"),
        timestamp_policy=config.get("timestamp_policy", "exact"),
        gaps=int(gaps.sum()), modelled_classes=sorted(set(_pooled_labels(frame.loc[~excluded, "_label"].unique(), config))),
        unlabelled_context_rows=int(excluded.sum()) if config.get("unlabelled_policy") == "context_only" else 0)
    if config.get("unlabelled_policy") == "context_only":
        result["summary"]["recorded_hours"] = float(frame["_sample_duration_seconds"].sum())/3600
        result["summary"]["labelled_hours"] = float(frame.loc[~excluded, "_sample_duration_seconds"].sum())/3600
    result["bout_definition"] = "A bout count is a contiguous run of one annotation label within an animal/recording segment, separated by label changes or recording gaps. These are annotation runs, not verified independent biological replicates."
    result["temporal_block_definition"] = {
        "block_seconds": float(config["validation"]["block_seconds"]),
        "gap_seconds": float(config["validation"]["gap_seconds"]),
        "block_count": int(frame["_block"].nunique()),
        "definition": "Fixed elapsed-time intervals anchored at each continuous animal/recording segment's first native sample, independent of behavior annotations. Final intervals can be shorter. They are not verified biological bouts.",
        "use": "Only blocked_time uses these intervals as split groups. Animal holdouts retain whole animals; adjacent intervals within the same partition can share signal processing.",
        "limitation": "Neither a chosen interval length nor the separate boundary embargo proves biological or temporal independence."}
    if uniform_time:
        result["temporal_block_definition"]["source_seconds_atomic"] = True
        result["temporal_block_definition"]["definition"] += " Whole source-second buckets remain atomic, including repeated export records; embargoes expand to entire touched source seconds."
    if not for_inference and frame.loc[~excluded, "_label"].nunique() < 2:
        errors.append({"code": "classes", "message": "At least two modelled behaviour classes are required."})
    if config["input_stage"] == "preprocessed":
        notices.append({"code": "upstream_preprocessing", "message": "Input is marked preprocessed. Earlier smoothing/calibration may already share signal across boundaries and cannot be undone here; new processing is partition-local, but raw acquisition and full leakage-free provenance are not established."})
    elif any("sm" in str(mapping[k]).lower() for k in ["acc_x", "acc_y", "acc_z"]):
        notices.append({"code": "raw_provenance", "message": "Acceleration headers suggest prior smoothing. Verify raw provenance before interpreting a raw-acquisition experiment."})
    if config.get("unlabelled_policy") == "context_only":
        notices.append({"code": "unlabelled_context", "message": "OTHER and code0 are unlabelled raw signal context only. Any target window containing such a row is ineligible for training, tuning or evaluation. Context can extend across annotation boundaries; complete animals remain separate in every inner and outer split. Scores concern annotated behaviors and do not validate unknown-behavior rejection."})
    elif config["other_policy"] == "exclude":
        notices.append({"code": "conditional_label_set", "message": "Other is excluded before feature extraction. Scores are conditional on modelled behaviours; the classifier has no validated rejection option."})
    if include_design_notices or errors:
        notices.extend(_design_notices(config, len(animals)))
    result["ok"] = not errors
    return frame, _jsonable(result)


def _design_notices(config, animal_count):
    """Describe the current extraction and validation choices for an audited source."""
    notices = []
    if float(config["features"]["target_hz"]) < float(config["sampling_hz"]):
        notices.append({"code": "decimation", "message": "Lower-rate inputs use point subsampling before new filtering. No high-rate anti-alias filter is applied; aliasing and real sensor/firmware behaviour remain limitations, and battery life is not measured."})
    if config["features"].get("include_pose"):
        notices.append({"code": "pose_calibration", "message": "Pitch/roll describe the declared sensor axes and assume a usable gravity estimate. They require calibrated axes and collar-placement interpretation; no anatomical orientation is inferred automatically."})
    if config["features"].get("multitemporal", "off") == "context_v1":
        notices.append({"code": "multitemporal_offline", "message": context_description(config) + " This is an offline, animal-held-out experiment. Context uses enabled sensors in each assigned continuous run, including mixed-label neighbors, and clips at real boundaries. Coverage and expanded SG/static/context support are metadata only. Directions describe sensor vectors, not calibrated posture or true heading."})
    if config["validation"]["strategy"] == "blocked_time":
        notices.append({"code": "fixed_time_blocks", "message": f"The {config['validation']['block_seconds']:g}-second groups are fixed recording intervals, not verified biological bouts. A separate {config['validation']['gap_seconds']:g}-second embargo removes nearby training rows. Temporal dependence beyond these boundaries can remain; this design does not hold out whole animals."})
    notices.append({"code": "small_sample", "message": f"{animal_count} animals give limited independent replication. Report per-animal and bout support; conditional bootstrap intervals do not include retraining uncertainty."})
    return notices


def audit_dataset(path, config=None, *, progress=None) -> dict:
    return _prepare(path, config, audit_only=True, progress=progress)[1]


def _pooled_labels(labels, config):
    values = np.asarray(labels, dtype=str)
    return np.where(np.isin(values, ["Running", "Trotting"]), "Fast locomotion", values) if config.get("label_pooling") == "locomotion" else values


def _eligible(frame, config):
    if config.get("unlabelled_policy") == "context_only":
        return frame.copy()
    if config["other_policy"] == "exclude":
        return frame.loc[~frame["_label"].str.casefold().eq("other")].copy()
    return frame.copy()


def _embargo_mask(train, test, gap_seconds):
    excluded = np.zeros(len(train), dtype=bool)
    if not len(train) or not len(test):
        return excluded
    gap = int(float(gap_seconds) * 1e9)
    # Block boundaries, not arbitrary feature rows, define the excluded gaps.
    positions = pd.Series(np.arange(len(train)), index=train.index)
    for (animal, session), test_group in test.groupby(["_animal", "_session"], sort=False):
        candidate = train.loc[(train["_animal"] == animal) & (train["_session"] == session)]
        if candidate.empty:
            continue
        pos = positions.loc[candidate.index].to_numpy()
        times = candidate["_time_ns"].to_numpy()
        for _, block in test_group.groupby("_block", sort=False):
            if "_source_bucket" in candidate:
                low, high = block["_source_second_ns"].min() - gap, block["_source_second_ns"].max() + 1_000_000_000 + gap
                seconds = candidate["_source_second_ns"].to_numpy()
                excluded[pos] |= (seconds + 1_000_000_000 > low) & (seconds < high)
            else:
                low, high = block["_time_ns"].min() - gap, block["_time_ns"].max() + gap
                excluded[pos] |= (times >= low) & (times <= high)
    return excluded


def _row_digest(rows):
    return hashlib.sha256(np.sort(rows["_row_id"].to_numpy(dtype=np.int64)).tobytes()).hexdigest()


def _minimum_partition_separation(train, test):
    """Nearest retained train/test times within the same animal/deployment."""
    minimum_ns = None
    for (animal, session), heldout in test.groupby(["_animal", "_session"], sort=False):
        training = train.loc[(train["_animal"] == animal) & (train["_session"] == session), "_time_ns"].to_numpy(dtype=np.int64)
        if not len(training):
            continue
        training = np.sort(training)
        times = heldout["_time_ns"].to_numpy(dtype=np.int64)
        positions = np.searchsorted(training, times)
        for offsets in [positions-1, positions]:
            valid = (offsets >= 0) & (offsets < len(training))
            if valid.any():
                distance = int(np.abs(training[offsets[valid]]-times[valid]).min())
                minimum_ns = distance if minimum_ns is None else min(distance, minimum_ns)
    return None if minimum_ns is None else minimum_ns / 1e9


def _split_isolation(item, config, inner=False, *, screening=False):
    """Fail closed if an actual raw-row fold violates its declared grouping."""
    fold, train, test, gap = item
    partitions = {"train": train["_row_id"].to_numpy(), "test": test["_row_id"].to_numpy(),
                  "embargo": gap["_row_id"].to_numpy()}
    for first, second in [("train", "test"), ("train", "embargo"), ("test", "embargo")]:
        if (partitions[first].size and partitions[second].size and
                np.intersect1d(partitions[first], partitions[second], assume_unique=True).size):
            raise DatasetValidationError(f"Fold {fold} has overlapping {first}/{second} raw rows; validation stopped.")
    strategy = config["validation"]["strategy"]
    column = "_block" if strategy == "blocked_time" else "_animal"
    train_groups, test_groups = set(train[column].unique()), set(test[column].unique())
    if train_groups & test_groups:
        raise DatasetValidationError(f"Fold {fold} shares a declared validation group between training and testing.")
    source_seconds_atomic = config.get("timestamp_policy") == "uniform_within_second"
    if source_seconds_atomic:
        buckets = {"train": set(train["_source_bucket"]), "test": set(test["_source_bucket"]), "embargo": set(gap["_source_bucket"])}
        for a, b in [("train", "test"), ("train", "embargo"), ("test", "embargo")]:
            if buckets[a] & buckets[b]:
                raise DatasetValidationError(f"Fold {fold} splits a repeated source-second bucket across {a}/{b}; validation stopped.")
    if strategy == "leave_one_animal_out" and not inner and not screening and len(test_groups) != 1:
        raise DatasetValidationError("Leave-one-animal-out must hold out exactly one complete animal in every outer fold.")
    distance = _minimum_partition_separation(train, test) if strategy == "blocked_time" else None
    requested_gap = float(config["validation"]["gap_seconds"])
    if distance is not None and distance + 1e-9 < requested_gap:
        raise DatasetValidationError(f"Fold {fold} violates the requested temporal embargo.")
    return {"passed": True, "level": "screening" if screening else "inner" if inner else "outer", "group_unit": "fixed time interval" if strategy == "blocked_time" else "whole animal",
        "row_partitions_disjoint": True, "validation_groups_disjoint": True,
        "source_seconds_atomic": source_seconds_atomic,
        "training_group_count": len(train_groups), "heldout_group_count": len(test_groups),
        "training_group_sha256": hashlib.sha256(json.dumps(sorted(train_groups), ensure_ascii=False).encode("utf-8")).hexdigest(),
        "heldout_group_sha256": hashlib.sha256(json.dumps(sorted(test_groups), ensure_ascii=False).encode("utf-8")).hexdigest(),
        "minimum_train_test_separation_seconds": distance,
        "configured_block_seconds": float(config["validation"]["block_seconds"]),
        "configured_gap_seconds": requested_gap, "embargo_applied": strategy == "blocked_time",
        "train_row_sha256": _row_digest(train), "test_row_sha256": _row_digest(test), "embargo_row_sha256": _row_digest(gap),
        "scope": "Verified assigned raw rows/groups. This does not verify upstream preprocessing or biological independence."}


def _verify_feature_isolation(rows, batch, config):
    """Check every feature and conservative processing-support interval.

    Raw CSV row IDs need not be chronological. Positions and native ordinals in
    the supplied partition establish continuity, including holes from held-out
    intervals, embargoes and removed annotations.
    """
    ordered = ordered_rows(rows)
    index = pd.Index(ordered["_row_id"])
    if not index.is_unique:
        raise DatasetValidationError("Feature input contains duplicate raw-row IDs.")
    segments = ordered["_segment"].to_numpy()
    ordinals = ordered["_ordinal"].to_numpy()
    expected = round(float(config["features"]["window_seconds"]) * float(config["sampling_hz"]))
    for first, last, exact_window in [("raw_start_row", "raw_end_row", True),
                                     ("support_start_row", "support_end_row", False),
                                     ("processing_run_start_row", "processing_run_end_row", False)]:
        if batch.meta.empty:
            continue
        left = index.get_indexer(batch.meta[first])
        right = index.get_indexer(batch.meta[last])
        if (left < 0).any() or (right < 0).any():
            raise DatasetValidationError("A feature/filter support endpoint is outside its assigned raw partition.")
        contiguous = (right >= left) & (segments[left] == segments[right]) & (ordinals[right]-ordinals[left] == right-left)
        if exact_window:
            if config.get("timestamp_policy") in {"uniform_within_second", "exact_elapsed"}:
                contiguous &= right-left+1 == batch.meta["raw_samples_per_window"].to_numpy()
                times = ordered["_time_ns"].to_numpy()
                contiguous &= times[left] >= batch.meta["window_start_ns"].to_numpy()
                contiguous &= times[right] < batch.meta["window_end_ns"].to_numpy()
            else:
                contiguous &= right-left+1 == expected
        if not contiguous.all():
            raise DatasetValidationError("A feature/filter interval crosses a recording gap or an excluded/held-out row.")
    return {"passed": True, "partition_rows": len(rows), "partition_row_sha256": _row_digest(rows),
        "feature_windows_checked": len(batch.X), "feature_windows_within_partition": True,
        "filter_support_within_partition": True, "processing_runs_within_partition": True,
        "effective_sensor_flags": effective_sensor_flags(config),
        "static_acceleration_computed": batch.diagnostics["static_acceleration_computed"],
        "multitemporal": config["features"].get("multitemporal", "off"),
        "scope": "Recorded bounds conservatively contain all newly applied SG, static-estimation, vector-change and optional multitemporal context support; all remain inside the supplied raw partition."}


class _FoldPlan:
    """Materialize a partition on access. Each raw row has one test-fold ID."""

    def __init__(self, frame, test_fold, embargoes):
        self.frame = frame
        self.test_fold = test_fold
        self.embargoes = embargoes

    def __len__(self):
        return len(self.embargoes)

    def __getitem__(self, index):
        fold_numbers = range(1, len(self) + 1)
        if isinstance(index, slice):
            return [self[number - 1] for number in fold_numbers[index]]
        number = fold_numbers[index]
        heldout = self.test_fold == number
        train = ~heldout
        embargo = self.embargoes[number - 1]
        train[embargo] = False
        return (number, self.frame.iloc[np.flatnonzero(train)], self.frame.iloc[np.flatnonzero(heldout)],
                self.frame.iloc[embargo])


def _folds(frame, config, inner=False):
    v = config["validation"]
    strategy = v["strategy"]
    n = int(v["inner_splits"] if inner else v["n_splits"])
    groups = frame["_block"] if strategy == "blocked_time" else frame["_animal"]
    unique = sorted(groups.unique().tolist())
    if len(unique) < 2:
        raise DatasetValidationError("At least two independent groups are needed for nested validation in every outer training partition.")
    if inner:
        n = min(n, len(unique))
    elif strategy == "leave_one_animal_out":
        n = len(unique)
    elif n > len(unique):
        raise DatasetValidationError(f"Requested {n} folds but only {len(unique)} independent groups exist.")
    if strategy == "leave_one_animal_out" and not inner:
        iterator = ((np.flatnonzero(groups.to_numpy() != animal), np.flatnonzero(groups.to_numpy() == animal)) for animal in unique)
    elif strategy == "stratified_group" and not inner:
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=int(v["seed"]))
        iterator = splitter.split(np.zeros(len(frame)), frame["_label"], groups)
    else:
        iterator = GroupKFold(n_splits=n).split(np.zeros(len(frame)), frame["_label"], groups)
    # The full preflight needs only split identities and clocks. Keep a
    # compact assignment after auditing rather than copying every sensor in
    # all folds. All splitters above return ascending source positions.
    columns = ["_row_id", "_animal"]
    if config.get("timestamp_policy") == "uniform_within_second":
        columns.append("_source_bucket")
    if strategy == "blocked_time":
        columns.extend(["_block", "_session", "_time_ns"])
        if "_source_bucket" in frame:
            if "_source_bucket" not in columns:
                columns.append("_source_bucket")
            columns.append("_source_second_ns")
    audit_rows = frame[columns]
    test_fold = np.zeros(len(frame), dtype=np.int32)
    embargoes = []
    test_count = 0
    for i, (train_ix, test_ix) in enumerate(iterator, 1):
        train, test = audit_rows.iloc[train_ix], audit_rows.iloc[test_ix]
        embargo_ix = np.empty(0, dtype=np.intp)
        if strategy == "blocked_time":
            excluded = _embargo_mask(train, test, v["gap_seconds"])
            embargo_ix = train_ix[excluded]
            train = train.iloc[np.flatnonzero(~excluded)]
        if train.empty or test.empty:
            raise DatasetValidationError(f"Fold {i} is empty after boundary gaps. Reduce the gap or provide longer recordings.")
        _split_isolation((i, train, test, audit_rows.iloc[embargo_ix]), config, inner=inner)
        test_fold[test_ix] = i
        test_count += len(test_ix)
        embargoes.append(embargo_ix)
    if test_count != len(frame) or not test_fold.all() or not frame["_row_id"].is_unique:
        raise DatasetValidationError("Every eligible raw row must be assigned to exactly one held-out fold.")
    return _FoldPlan(frame, test_fold, embargoes)


def _fold_summary(item, config=None, inner=False, *, screening=False):
    fold, train, test, gap = item
    train_labels, test_labels = pd.Series(train["_label"].unique()), pd.Series(test["_label"].unique())
    raw_train_classes, raw_test_classes = set(train_labels), set(test_labels)
    train_classes, test_classes = raw_train_classes, raw_test_classes
    if config is not None:
        train_classes = set(_pooled_labels(train_labels[_target_mask(train_labels, config)], config))
        test_classes = set(_pooled_labels(test_labels[_target_mask(test_labels, config)], config))
    result = {"fold": fold, "train_animals": sorted(train["_animal"].unique().tolist()),
        "test_animals": sorted(test["_animal"].unique().tolist()), "train_rows": len(train), "test_rows": len(test),
        "gap_rows": len(gap), "train_classes": sorted(train_classes),
        "test_classes": sorted(test_classes), "train_row_hash": _row_digest(train), "test_row_hash": _row_digest(test),
        "train_time_block_count": int(train["_block"].nunique()), "test_time_block_count": int(test["_block"].nunique()),
        "missing_training_classes": sorted(test_classes - train_classes),
        "same_animals_in_train_test": sorted(set(train["_animal"].unique()) & set(test["_animal"].unique()))}
    if raw_train_classes != train_classes or raw_test_classes != test_classes:
        result.update(raw_annotation_train_classes=sorted(raw_train_classes), raw_annotation_test_classes=sorted(raw_test_classes))
    if config is not None:
        result["isolation"] = _split_isolation(item, config, inner=inner, screening=screening)
    return result


def preview_splits(path, config=None) -> dict:
    frame, audit = _prepare(path, config)
    result = {"ok": audit["ok"], "errors": list(audit["errors"]), "warnings": audit["warnings"],
              "strategy": audit["config"]["validation"]["strategy"], "folds": [], "limitations": [],
              "config": audit["config"], "validation": audit["config"]["validation"],
              "temporal_block_definition": audit.get("temporal_block_definition"),
              "processing_isolation": "Raw-row/group assignments are checked here. Actual feature/filter-support bounds are checked again during each outer and inner extraction."}
    if not audit["ok"]:
        return result
    try:
        rows = _eligible(frame, audit["config"])
        outer = _folds(rows, audit["config"])
        for fold in outer:
            summary = _fold_summary(fold, audit["config"])
            summary["inner_folds"] = [_fold_summary(f, audit["config"], inner=True) for f in _folds(fold[1], audit["config"], inner=True)]
            result["folds"].append(summary)
    except DatasetValidationError as exc:
        result["ok"] = False
        result["errors"].append({"code": "split_design", "message": str(exc)})
    result["limitations"] = ["Grouped folds share training observations; their scores are not independent biological replicates.",
        "Fixed time intervals and boundary embargoes are separate configurable durations. A 15-second interval is not a verified biological bout or a guarantee that temporal correlation has disappeared.",
        "Blocked-time validation tests new recording periods, not necessarily unseen individuals." if result["strategy"] == "blocked_time" else
        "Animal holdouts assess the sampled animals; they do not establish transfer to wild deployments, males, different sensors or species."]
    return _jsonable(result)


def _suggest_params(trial, model_name, config=None):
    if model_name == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [None, 4, 8, 12, 20]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_float("max_features", .3, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"])}
    if (config or {}).get("tuning", {}).get("search_space") == "expanded":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", .02, .2, log=True),
                "subsample": trial.suggest_float("subsample", .65, 1.),
                "colsample_bytree": trial.suggest_float("colsample_bytree", .5, 1.),
                "min_child_weight": trial.suggest_float("min_child_weight", .5, 20., log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 5., log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", .1, 30., log=True),
                "gamma": trial.suggest_float("gamma", 0., 5.)}
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", .015, .25, log=True),
            "subsample": trial.suggest_float("subsample", .6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", .6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 2.0),
            "reg_lambda": trial.suggest_float("reg_lambda", .01, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0, 2.0)}


def _training_weights(batch, config):
    policy = config.get("training", {})
    augmented = batch.meta.get("augmented_phase", pd.Series(False, index=np.arange(len(batch.y)))).to_numpy(dtype=bool)
    original = pd.Series(batch.y[~augmented]).value_counts()
    expanded = pd.Series(batch.y).value_counts()
    if not len(original):
        raise DatasetValidationError("No original one-second targets remain for training.")
    multipliers = {label: min(2., np.sqrt(float(original.max())/count)) if policy.get("class_weight") == "mild" else 1.
                   for label,count in original.items()}
    normalizer = sum(original[label]*weight for label,weight in multipliers.items())/int(original.sum())
    # Compute each class ratio once per fit, avoiding two Series lookups
    # for every second of every inner trial.
    ratios = {label: multipliers[label]/normalizer*original[label]/expanded[label] for label in original.index}
    weights = pd.Series(batch.y).map(ratios).to_numpy(dtype=float)
    audit = {"original_targets": int(original.sum()), "expanded_targets": len(batch.y),
             "original_class_counts": {str(k):int(v) for k,v in original.items()},
             "expanded_class_counts": {str(k):int(v) for k,v in expanded.items()},
             "class_multiplier_before_normalization": multipliers,
             "effective_class_mass": {str(label):float(weights[np.asarray(batch.y)==label].sum()) for label in original.index},
             "policy": policy.get("class_weight", "off"),
             "augmentation": "Rare extra phases share each class's original target mass; class weighting is calculated from unaugmented training targets only."}
    return weights, audit


def _training_inputs(batch, config):
    """Fit preprocessing exclusively on the supplied training partition."""
    names = batch.X.columns[batch.X.notna().any(axis=0)].tolist()
    if not names:
        raise DatasetValidationError("All feature columns are undefined in this training partition.")
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(batch.X[names])
    encoder = LabelEncoder().fit(batch.y)
    y = encoder.transform(batch.y)
    weights, training_audit = _training_weights(batch, config)
    weighted = (config.get("training", {}).get("class_weight", "off") != "off" or
                batch.meta.get("augmented_phase", pd.Series(dtype=bool)).any())
    preprocessing = {"imputer": imputer, "feature_names": names, "label_encoder": encoder,
        "dropped_all_missing_features": [c for c in batch.X if c not in names], "training_balance": training_audit}
    return X, y, (weights if weighted else None), preprocessing


def _fit(batch, model_name, params, config, seed, *, device=None):
    return _fit_inputs(_training_inputs(batch, config), model_name, params, config, seed, device)


def _fit_inputs(inputs, model_name, params, config, seed, device):
    X, y, weights, preprocessing = inputs
    encoder = preprocessing["label_encoder"]
    if len(encoder.classes_) == 1:
        if model_name == "xgboost" and device and device.startswith("cuda:"):
            raise DatasetValidationError("GPU XGBoost cannot fit a one-class training partition. No CPU fit was substituted.")
        model = DummyClassifier(strategy="most_frequent")
    elif model_name == "random_forest":
        model = RandomForestClassifier(**params, random_state=seed, n_jobs=int(config["tuning"]["threads"]))
    else:
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise RuntimeError("XGBoost is not installed. Install the Validation Studio requirements before starting this model.") from exc
        objective = ({"objective": "binary:logistic", "eval_metric": "logloss"}
                     if len(encoder.classes_) == 2 else
                     {"objective": "multi:softprob", "num_class": len(encoder.classes_), "eval_metric": "mlogloss"})
        model = XGBClassifier(**params, random_state=seed, n_jobs=int(config["tuning"]["threads"]),
            tree_method="hist", **({"device": device} if device is not None else {}), **objective)
    if weights is not None:
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)
    fit_backend = {}
    if device is not None:
        if model_name == "xgboost" and not isinstance(model, DummyClassifier):
            from .apollo_hardware import verify_xgboost_device
            fit_backend["fit_backend"] = verify_xgboost_device(model, device)
        else:
            fit_backend["fit_backend"] = {"device": "cpu", "estimator": type(model).__name__}
    return {**fit_backend, "model": model, **preprocessing}


def _predict(bundle, X, all_classes):
    transformed = bundle["imputer"].transform(X[bundle["feature_names"]])
    encoded = bundle["model"].predict(transformed).astype(int)
    prediction = bundle["label_encoder"].inverse_transform(encoded)
    local = bundle["model"].predict_proba(transformed)
    probabilities = np.zeros((len(X), len(all_classes)), dtype=float)
    for local_i, encoded_class in enumerate(bundle["model"].classes_):
        label = str(bundle["label_encoder"].classes_[int(encoded_class)])
        probabilities[:, all_classes.index(label)] = local[:, local_i]
    return prediction, probabilities


def _inner_trial_score(train, valid, config, runtime, classes):
    """Build the scorer for one inner split; its training transform never leaves that split."""
    truth = valid.y
    validation_labels = np.unique(truth)
    if runtime:
        inputs = _training_inputs(train, config)
        preprocessing = inputs[3]
        validation = preprocessing["imputer"].transform(valid.X[preprocessing["feature_names"]])

        def predict(name, params, seed):
            fitted = _fit_inputs(inputs, name, params, config, seed, runtime["device"])
            encoded = fitted["model"].predict(validation).astype(int)
            return preprocessing["label_encoder"].inverse_transform(encoded)
    else:
        def predict(name, params, seed):
            fitted = _fit(train, name, params, config, seed)
            return _predict(fitted, valid.X, classes)[0]

    def score(name, params, seed):
        prediction = predict(name, params, seed)
        if config["tuning"]["metric"] == "accuracy":
            return float(np.mean(prediction == truth))
        return float(f1_score(truth, prediction, labels=validation_labels, average="macro", zero_division=0))
    return score


def _importance(bundle, batch, all_classes, config, fold, name, check, progress=None):
    if config["importance"].get("detail") == "multiscale":
        from .importance import heldout_multiscale_importance
        return heldout_multiscale_importance(bundle, batch, all_classes, config, fold, name, check, _predict, feature_spec(config), progress)
    rng = np.random.default_rng(int(config["validation"]["seed"]) + fold)
    maximum = int(config["importance"]["max_samples"])
    ix = np.arange(len(batch.X))
    if len(ix) > maximum:
        ix = np.sort(rng.choice(ix, maximum, replace=False))
    X, y = batch.X.iloc[ix].reset_index(drop=True), batch.y[ix]
    baseline, _ = _predict(bundle, X, all_classes)
    groups = {}
    for record in feature_spec(config):
        if record["feature"] in bundle["feature_names"]:
            groups.setdefault(record["family"], []).append(record["feature"])
    output = []
    for family, names in groups.items():
        for repeat in range(int(config["importance"]["repeats"])):
            check()
            permuted = X.copy()
            # Joint row permutation preserves within-family correlations.
            order = rng.permutation(len(X))
            permuted[names] = X[names].to_numpy()[order]
            prediction, _ = _predict(bundle, permuted, all_classes)
            for label in all_classes:
                mask = y == label
                support = int(mask.sum())
                drop = float(np.mean(baseline[mask] == label) - np.mean(prediction[mask] == label)) if support else None
                output.append({"model": name, "fold": fold, "family": family, "class": label,
                    "repeat": repeat + 1, "support": support, "recall_drop": drop,
                    "permutation": "joint sensor-family row permutation on held-out feature vectors"})
    return output


def _execution_identity(execution, config, allowed_presets):
    if execution is None:
        return None
    from .screening import FIXED_PARAMS
    if execution.get("preset") not in allowed_presets:
        raise ValueError("Select a supported Apollo evaluation preset.")
    if not re.fullmatch(r"(cpu|cuda:[0-9]+)", str(execution.get("device", ""))):
        raise ValueError("Apollo needs an explicit cpu or cuda:N device.")
    if str(execution["device"]).startswith("cuda:") and "xgboost" not in config["models"]:
        raise ValueError("A CUDA job must fit XGBoost.")
    if config["validation"]["strategy"] != "leave_one_animal_out":
        raise ValueError("Apollo evaluation requires animal-grouped validation.")
    if execution["preset"] == "loao" and config["deployment"]["fit_final"]:
        raise ValueError("Fixed-parameter LOAO does not include a deployment fit.")
    index = execution.get("model_index", 0)
    if type(index) is not int or index < 0 or (index and len(config["models"]) != 1):
        raise ValueError("The Apollo model seed offset must identify a separated model.")
    root = Path(__file__).resolve().parent
    return {"preset": execution["preset"], "device": execution["device"],
            "model_index": index, "fixed_params": deepcopy(FIXED_PARAMS) if execution["preset"] != "full" else None,
            "backend_sources": {name: _sha(root / name) for name in ("apollo_hardware.py", "apollo_cache.py")}}


def run_validation(path, config, output_dir, progress: Callable | None = None,
                   cancelled: Callable | None = None, resume: bool = False, *,
                   execution=None, outer_fold=None, verified_folds=None) -> dict:
    """Run or explicitly resume a frozen evaluation, with one writer per folder.

    Completed outer folds are checkpointed atomically. Resume requires identical
    source data, resolved configuration, numerical source and package versions.
    An interrupted fold is fitted again in full; completed folds are reused only
    after every prediction, state and model artifact passes its checksum.
    """
    with _validation_output_lock(output_dir):
        return _run_validation(path, config, output_dir, progress, cancelled, resume, execution, outer_fold, verified_folds)


def _run_validation(path, config, output_dir, progress=None, cancelled=None, resume=False,
                    execution=None, outer_fold=None, verified_folds=None):
    """Execute honest nested evaluation and return paths relative to output_dir.

    No dataset is downloaded or published. Fixed temporal settings in config are
    not selected using outer scores; comparative configurations require separate
    prespecified runs, not post-hoc selection of the best outer test result.
    """
    started = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not resume and ((out / "report.json").exists() or (out / "split_manifest.csv").exists()
                       or (out / ".checkpoints" / "run.json").exists()):
        raise ValueError("Output directory already contains a run. Use a fresh directory to preserve its provenance.")
    def check():
        if cancelled and cancelled():
            raise ValidationCancelled("Validation cancelled; partial files are retained, but are not a complete evaluation.")
    def emit(stage, message, completed=0, total=1, **extra):
        check()
        if progress:
            progress({"stage": stage, "message": message, "completed": completed, "total": total, **extra})
    emit("audit", "Checking identifiers, timestamps, sensors and recording coverage")
    frame, audit = _prepare(path, config, progress=progress)
    config = audit["config"]
    if not audit["ok"] and resume:
        raise DatasetValidationError("Dataset/configuration audit failed before resuming; previous evidence was left unchanged: " + "; ".join(e["message"] for e in audit["errors"]), audit)
    runtime = _execution_identity(execution, config, {"loao", "full"})
    if (outer_fold is not None or verified_folds is not None) and runtime is None:
        raise ValueError("Sharded validation requires an explicit Apollo execution policy.")
    if outer_fold is not None and verified_folds is not None:
        raise ValueError("Use either one outer fold or a complete verified fold collection.")
    fixed = runtime is not None and runtime["preset"] == "loao"
    fit_model = partial(_fit, device=runtime["device"]) if runtime else _fit
    checkpoint_identity = (_prepare_checkpoints(out, config, audit["file_info"]["sha256"], resume, runtime)
                           if audit["ok"] else None)
    _write_json(out / "config.json", config)
    _write_json(out / "audit.json", audit)
    if not audit["ok"]:
        raise DatasetValidationError("Dataset/configuration audit failed: " + "; ".join(e["message"] for e in audit["errors"]), audit)
    _write_json(out / "identity_crosswalk.json", audit["identity"])
    if config.get("timestamp_policy") == "uniform_within_second":
        from .study_data import write_timestamp_reconstruction_audit
        emit("audit", "Recording assumed timestamps, all source lines and retained repetitions")
        reconstruction = write_timestamp_reconstruction_audit(frame, out, config, source_path=path)
        audit["timestamp_reconstruction_artifacts"] = reconstruction["files"]
        audit["timestamp_reconstruction_disclosure"] = reconstruction["summary"]
        _write_json(out / "audit.json", audit)
    _write_sensor_excerpt(frame, config, out)
    if not fixed:
        try:
            import optuna
        except ImportError as exc:
            raise RuntimeError("Optuna is not installed. Install the Validation Studio requirements; tuning is never silently skipped.") from exc
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    if "xgboost" in config["models"]:
        try:
            import xgboost  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("XGBoost is not installed. Install the Validation Studio requirements.") from exc
    # This optional validation accelerator is unnecessary for prediction bundles.
    build_features = extract_features
    if execution and execution.get("feature_cache"):
        from .apollo_cache import apollo_partition_extractor
        build_features = apollo_partition_extractor(frame, config, extract_features, directory=execution["feature_cache"],
            source_sha=audit["file_info"]["sha256"], progress=progress)
    elif Path(__file__).with_name("animal_cache.py").is_file():
        from .animal_cache import partition_extractor
        build_features = partition_extractor(frame, config, extract_features, progress=progress)
    rows = _eligible(frame, config)
    classes = sorted(set(_pooled_labels(rows.loc[_target_mask(rows["_label"], config), "_label"].to_numpy(), config)))
    outer = _folds(rows, config)
    n_outer = len(outer)
    if outer_fold is not None:
        if type(outer_fold) is not int or not 1 <= outer_fold <= n_outer:
            raise ValueError(f"Outer fold must be an integer from 1 to {n_outer}.")
        outer = [outer[outer_fold - 1]]
    if verified_folds is not None and set(verified_folds) != set(range(1, n_outer + 1)):
        raise ValueError("Aggregation requires exactly one completed job per outer fold.")
    emit("split", f"Checking {len(outer)} outer folds on {len(rows):,} eligible sensor rows.", rows=len(rows))
    split_summaries = [_fold_summary(fold, config) for fold in outer]
    if not fixed and verified_folds is None:
        for item in outer:
            _folds(item[1], config, inner=True)
        del item
    if runtime and outer_fold is None:
        # LOAO is losslessly encoded with one integer per source row. A row is
        # held out in its assigned fold and trains in every other fold. Zero
        # denotes exclusion from all folds under the frozen eligibility policy.
        assignment = pd.Series(outer.test_fold, index=rows["_row_id"]).reindex(frame["_row_id"], fill_value=0)
        pd.DataFrame({"row_id": frame["_row_id"].to_numpy(), "heldout_fold": assignment.to_numpy()}).to_csv(
            out / "split_manifest.csv", index=False)
    (out / "models").mkdir(exist_ok=True)
    pd.DataFrame(feature_spec(config)).to_csv(out / "feature_definitions.csv", index=False)
    environment = {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "machine": platform.machine(), "cpu_count": os.cpu_count(), "threads_per_model": int(config["tuning"]["threads"]),
        "created_utc": datetime.now(timezone.utc).isoformat(), "packages": {}}
    try:
        environment["physical_memory_bytes"] = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        environment["physical_memory_bytes"] = None
    if not environment["processor"] and Path("/proc/cpuinfo").is_file():
        cpu_text = Path("/proc/cpuinfo").read_text(errors="replace")
        cpu_match = re.search(r"^model name\s*:\s*(.+)$", cpu_text, flags=re.MULTILINE)
        if cpu_match:
            environment["processor"] = cpu_match.group(1).strip()
    environment["timing_scope"] = {"preprocessing_seconds_shared": "Outer and inner feature preparation shared by models in each fold. For eligible complete-animal designs, a first extraction includes the cost of features reused later in this run.",
        "tuning_seconds": "All inner fits, predictions and objective evaluations for the declared search budget.",
        "fit_seconds": "Selected model fit on the complete outer-training partition (or all data for final).",
        "inference_seconds": "Class predictions and probability predictions on the held-out feature matrix.",
        "not_timed_separately": ["I/O", "model serialisation", "importance", "conditional bootstrap"],
        "total_elapsed_seconds": "report.summary.elapsed_seconds covers the run through artifact hashing; no timing ratio is inferred."}
    for package in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "xgboost-cpu", "optuna", "joblib", "psutil"]:
        try:
            environment["packages"][package] = import_metadata.version(package)
        except import_metadata.PackageNotFoundError:
            environment["packages"][package] = None
    if runtime:
        environment["execution"] = runtime
    if resume and (out / "environment.json").is_file():
        prior_environment = json.loads((out / "environment.json").read_text(encoding="utf-8"))
        prior_environment.setdefault("resume_sessions", []).append(environment)
        _atomic_checkpoint_json(out / "environment.json", prior_environment)
    else:
        _atomic_checkpoint_json(out / "environment.json", environment)
    trial_rows, timing_rows, importance_rows, fold_metrics, feature_diagnostics = [], [], [], [], []
    isolation_evidence = {"schema_version": 1, "strategy": config["validation"]["strategy"],
        "validation": config["validation"], "effective_sensor_flags": effective_sensor_flags(config),
        "temporal_block_definition": audit["temporal_block_definition"], "outer": [], "deployment_inner": [],
        "upstream_preprocessing_verified": False,
        "scope": "Executable checks cover newly applied processing and raw-row assignments only. Raw provenance is user-declared; prior smoothed inputs may already mix information and cannot be repaired by these checks."}
    predictions = {name: [] for name in config["models"]}
    deployment_studies = int(outer_fold is None and config["deployment"]["fit_final"])
    total_trials = (len(outer) + deployment_studies) * len(config["models"]) * int(config["tuning"]["trials"])
    if fixed:
        total_trials = 0
    completed_trials = 0
    # Checkpoint JSON sorts keys. Fix the exported schema on both a first
    # run and a resume, including the empty history for fixed parameters.
    trial_columns = ["model", "phase", "outer_fold", "trial", "objective", "value", "inner_scores", "params", "seed"]
    manifest_first = True
    reused_folds, computed_folds = [], []
    for fold, train_rows, test_rows, embargo in outer:
        check()
        expected_summary = next(value for value in split_summaries if value["fold"] == fold)
        emit("features", f"Fold {fold}/{n_outer}. "
             f"Training {len(train_rows):,} rows, held out {len(test_rows):,} ({', '.join(expected_summary['test_animals'])}), "
             f"embargo {len(embargo):,}.", fold-1, n_outer, fold=fold)
        if runtime is None:
            manifest_columns = {"_row_id": "row_id", "_animal": "animal_id", "_session": "session_id", "_timestamp": "timestamp",
                "_segment": "segment_id", "_ordinal": "native_ordinal", "_block": "time_block_id", "_bout": "annotation_run_id"}
            if config.get("timestamp_policy") == "uniform_within_second":
                manifest_columns.update({"_source_line": "source_record_line_assuming_single_line", "_source_animal": "source_animal_id",
                    "_source_timestamp": "source_timestamp", "_source_bucket": "source_second_bucket", "_bucket_rank": "source_bucket_rank",
                    "_bucket_count": "source_bucket_count", "_sample_duration_seconds": "reconstructed_sample_duration_seconds"})
            manifest = frame[list(manifest_columns)].rename(columns=manifest_columns).copy()
            manifest["fold"] = fold
            manifest["partition"] = "excluded_other"
            for label, part in [("train", train_rows), ("test", test_rows), ("embargo", embargo)]:
                manifest.loc[manifest["row_id"].isin(part["_row_id"]), "partition"] = label
            manifest.to_csv(out / "split_manifest.csv", index=False, mode="w" if manifest_first else "a", header=manifest_first)
            del manifest
            manifest_first = False
        if verified_folds is not None:
            cached = _adopt_verified_fold(verified_folds[fold], out, checkpoint_identity, fold, config["models"], expected_summary)
        else:
            cached = (_load_fold_checkpoint(out, checkpoint_identity, fold, config["models"], expected_summary)
                      if resume else None)
        if cached is not None:
            expected_summary.update(cached["summary"])
            for name in config["models"]:
                predictions[name].append(cached["predictions"][name])
            trial_rows.extend(cached["trial_rows"])
            timing_rows.extend(cached["timing_rows"])
            importance_rows.extend(cached["importance_rows"])
            fold_metrics.extend(cached["fold_metrics"])
            feature_diagnostics.append(cached["feature_diagnostics"])
            isolation_evidence["outer"].append(cached["partition_isolation"])
            completed_trials += len(cached["trial_rows"])
            reused_folds.append(fold)
            pd.DataFrame(trial_rows, columns=trial_columns).to_csv(out / "tuning_trials.csv", index=False)
            pd.DataFrame(timing_rows).to_csv(out / "timings.csv", index=False)
            _write_json(out / "metrics_folds.json", fold_metrics)
            _write_json(out / "split_summary.json", split_summaries)
            _write_json(out / "feature_diagnostics.json", feature_diagnostics)
            _write_json(out / "partition_isolation.json", isolation_evidence)
            emit("fold_reused", f"Reused verified fold {fold}/{n_outer}; no model was refitted", fold, n_outer, fold=fold)
            continue
        pre_start = time.perf_counter()
        emit("feature_extract", f"Fold {fold}: preparing the outer training and held-out feature tables.",
             fold-1, n_outer, fold=fold)
        train, test = build_features(train_rows, config, check, training=True), build_features(test_rows, config, check)
        if train.X.empty or test.X.empty:
            raise DatasetValidationError(f"Fold {fold} has no usable training/test windows. Inspect gaps, labels, filter length and window duration.")
        fold_isolation = {"fold": fold, "raw_split": _split_isolation((fold, train_rows, test_rows, embargo), config),
            "training_features": _verify_feature_isolation(train_rows, train, config),
            "test_features": _verify_feature_isolation(test_rows, test, config), "inner": []}
        inner_scorers, inner_summaries, inner_diagnostics = [], [], []
        parent_ids = pd.Index(train_rows["_row_id"])
        for inner_fold, inner_train, inner_test, inner_gap in (() if fixed else _folds(train_rows, config, inner=True)):
            if any((parent_ids.get_indexer(part["_row_id"]) < 0).any()
                   for part in (inner_train, inner_test, inner_gap)):
                raise DatasetValidationError("An inner partition contains raw rows outside its outer-training partition.")
            a, b = build_features(inner_train, config, check, training=True), build_features(inner_test, config, check)
            if a.X.empty or b.X.empty:
                raise DatasetValidationError(f"Outer fold {fold}, inner fold {inner_fold} has no usable windows. Change the prespecified split/window policy or provide longer recordings.")
            inner_summary = _fold_summary((inner_fold, inner_train, inner_test, inner_gap), config, inner=True)
            inner_summaries.append(inner_summary)
            fold_isolation["inner"].append({"fold": inner_fold, "within_outer_training": True,
                "raw_split": inner_summary["isolation"],
                "training_features": _verify_feature_isolation(inner_train, a, config),
                "validation_features": _verify_feature_isolation(inner_test, b, config)})
            inner_diagnostics.append({"fold": inner_fold, "train": a.diagnostics, "validation": b.diagnostics})
            inner_scorers.append((inner_fold, _inner_trial_score(a, b, config, runtime, classes)))
        del parent_ids
        if not fixed:
            del inner_train, inner_test, inner_gap, a, b
        isolation_evidence["outer"].append(fold_isolation)
        _write_json(out / "partition_isolation.json", isolation_evidence)
        feature_seconds = time.perf_counter() - pre_start
        feature_diagnostics.append({"fold": fold, "train": train.diagnostics, "test": test.diagnostics,
            "inner": inner_diagnostics})
        summary = next(v for v in split_summaries if v["fold"] == fold)
        summary.update(train_windows=len(train.X), test_windows=len(test.X),
            train_class_windows={str(k): int(v) for k, v in pd.Series(train.y).value_counts().items()},
            test_class_windows={str(k): int(v) for k, v in pd.Series(test.y).value_counts().items()},
            retained_train_seconds=int((~train.meta.get("augmented_phase", pd.Series(False, index=np.arange(len(train.X))))).sum()) * float(config["features"]["window_seconds"]),
            augmented_training_windows=int(train.meta.get("augmented_phase", pd.Series(dtype=bool)).sum()),
            retained_test_seconds=len(test.X) * float(config["features"]["window_seconds"]),
            inner_folds=inner_summaries)
        emit("feature_check", f"Fold {fold}: verified {len(train.X):,} training and {len(test.X):,} held-out windows, "
             f"{train.X.shape[1]} features and {len(inner_scorers)} inner splits in {feature_seconds:.2f} s.",
             fold-1, n_outer, fold=fold)
        for model_index, name in enumerate(config["models"]):
            tune_start = time.perf_counter()
            if not fixed:
                emit("tuning_start", f"Fold {fold}: tuning {name} across {config['tuning']['trials']} trials "
                     f"with {len(inner_scorers)} training-only splits per trial.", completed_trials, total_trials, model=name, fold=fold)
            seed = int(config["validation"]["seed"]) + 100 * fold + model_index + (runtime["model_index"] if runtime else 0)
            def objective(trial):
                nonlocal completed_trials
                check()
                params = (_suggest_params(trial, name, config) if config["tuning"].get("search_space") == "expanded"
                          else _suggest_params(trial, name))
                scores = []
                for inner_fold, score in inner_scorers:
                    check()
                    scores.append(score(name, params, seed + inner_fold))
                result = float(np.mean(scores))
                trial.set_user_attr("inner_scores", scores)
                trial_rows.append({"model": name, "phase": "evaluation", "outer_fold": fold, "trial": trial.number,
                    "objective": config["tuning"]["metric"], "value": result,
                    "inner_scores": json.dumps(scores), "params": json.dumps(params, sort_keys=True), "seed": seed})
                completed_trials += 1
                emit("tuning", f"{name}: outer fold {fold}, trial {trial.number+1}/{config['tuning']['trials']}",
                     completed_trials, total_trials, model=name, fold=fold)
                return result
            if fixed:
                selected_params = runtime["fixed_params"][name]
                inner_score, tune_seconds = None, 0.
            else:
                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
                study.optimize(objective, n_trials=int(config["tuning"]["trials"]), n_jobs=1, show_progress_bar=False)
                selected_params, inner_score = study.best_params, study.best_value
                tune_seconds = time.perf_counter() - tune_start
            check()
            emit("outer_fit", f"Fold {fold}: fitting {name} with the selected parameters on {len(train.X):,} training windows "
                 f"({config['tuning']['threads']} threads).", fold-1, n_outer, model=name, fold=fold)
            fit_start = time.perf_counter()
            fitted = fit_model(train, name, selected_params, config, seed)
            fit_seconds = time.perf_counter() - fit_start
            emit("predict", f"Fold {fold}: {name} fitted in {fit_seconds:.2f} s. Predicting {len(test.X):,} "
                 f"held-out windows.", fold-1, n_outer, model=name, fold=fold)
            predict_start = time.perf_counter()
            predicted, proba = _predict(fitted, test.X, classes)
            inference_seconds = time.perf_counter() - predict_start
            measured = evaluate(test.y, predicted, proba, classes, test.meta)
            fold_metrics.append({"model": name, "fold": fold, "selected_params": selected_params,
                **({"fit_backend": fitted["fit_backend"]} if runtime else {}), "inner_score": inner_score, "metrics": measured,
                "missing_training_classes": sorted(set(classes) - set(train.y)),
                "training_balance": fitted["training_balance"],
                "dropped_all_missing_features": fitted["dropped_all_missing_features"]})
            pred = test.meta.copy()
            pred["model"] = name; pred["fold"] = fold; pred["prediction"] = predicted
            for i, label in enumerate(classes):
                pred["probability_" + str(i)] = proba[:, i]
            predictions[name].append(pred)
            joblib.dump({**fitted, "config": config, "classes": classes,
                "purpose": "outer-fold evaluation model, not an all-data deployment model",
                "input_sha256": audit["file_info"]["sha256"], "fold": fold,
                "feature_definitions": feature_spec(config)}, out / "models" / f"{name}_fold_{fold:02d}.joblib")
            if config["importance"]["enabled"]:
                emit("importance", f"Calculating held-out sensor-family importance for {name}, fold {fold}", fold-1, n_outer)
                importance_rows.extend(_importance(fitted, test, classes, config, fold, name, check,
                    lambda done,total,group: emit("importance", f"{name}: outer fold {fold}, importance {done}/{total}: {group}",
                        fold-1+done/max(1,total), n_outer, model=name, fold=fold, group=group, group_index=done, group_total=total)))
            timing_rows.append({"model": name, "fold": fold, "raw_train_rows": len(train_rows), "raw_test_rows": len(test_rows),
                "train_windows": len(train.X), "test_windows": len(test.X), "preprocessing_seconds_shared": feature_seconds,
                "tuning_seconds": tune_seconds, "fit_seconds": fit_seconds, "inference_seconds": inference_seconds,
                "threads": config["tuning"]["threads"], "processor": environment["processor"],
                "platform": environment["platform"], "timing_repetitions": 1})
            pd.DataFrame(trial_rows, columns=trial_columns).to_csv(out / "tuning_trials.csv", index=False)
            pd.DataFrame(timing_rows).to_csv(out / "timings.csv", index=False)
        _write_json(out / "metrics_folds.json", fold_metrics)
        _write_json(out / "split_summary.json", split_summaries)
        _write_json(out / "feature_diagnostics.json", feature_diagnostics)
        _save_fold_checkpoint(out, checkpoint_identity, fold, config["models"], {
            "summary": summary, "fold_metrics": [row for row in fold_metrics if row["fold"] == fold],
            "trial_rows": [row for row in trial_rows if row["outer_fold"] == fold],
            "timing_rows": [row for row in timing_rows if row["fold"] == fold],
            "importance_rows": [row for row in importance_rows if row["fold"] == fold],
            "feature_diagnostics": feature_diagnostics[-1], "partition_isolation": isolation_evidence["outer"][-1],
        }, {name: predictions[name][-1] for name in config["models"]}, check)
        computed_folds.append(fold)
        emit("fold_checkpoint", f"Saved complete fold {fold}/{n_outer} for safe recovery", fold, n_outer, fold=fold)
    if outer_fold is not None:
        return {"status": "fold_completed", "fold": outer_fold, "computed_folds": computed_folds,
                "reused_folds": reused_folds, "fingerprint": checkpoint_identity["fingerprint"]}
    emit("summary", "Combining held-out predictions and estimating conditional animal-cluster intervals")
    all_predictions, model_reports, per_class_rows, per_animal_rows = {}, {}, [], []
    for name, pieces in predictions.items():
        table = pd.concat(pieces, ignore_index=True)
        identity = ["animal_id", "session_id", "raw_start_row", "raw_end_row"]
        if table.duplicated(identity).any():
            raise RuntimeError("A feature window was evaluated more than once in outer testing; refusing to pool duplicates.")
        all_predictions[name] = table
        probabilities = table[["probability_" + str(i) for i in range(len(classes))]].to_numpy()
        pooled = evaluate(table["label"], table["prediction"], probabilities, classes, table)
        per_animal = []
        for animal, group in table.groupby("animal_id", sort=True):
            individual = evaluate(group["label"], group["prediction"],
                group[["probability_" + str(i) for i in range(len(classes))]].to_numpy(), classes, group)
            per_animal.append({"animal_id": animal, **individual})
            per_animal_rows.append({"model": name, "animal_id": animal, **{k: v for k, v in individual.items()
                if k not in {"per_class", "confusion_matrix", "averaging"}}})
        uncertainty = cluster_bootstrap(table["label"].to_numpy(), table["prediction"].to_numpy(), table["animal_id"].to_numpy(),
            repeats=int(config["uncertainty"]["bootstrap_repeats"]), seed=int(config["validation"]["seed"]), check_cancel=check)
        model_reports[name] = {"pooled": pooled, "per_animal": per_animal, "bootstrap": uncertainty}
        per_class_rows.extend({"model": name, **record} for record in pooled["per_class"])
    comparisons = []
    names = list(all_predictions)
    if len(names) == 2:
        comparisons.append(paired_comparison(all_predictions[names[0]], all_predictions[names[1]], names[0], names[1],
            repeats=int(config["uncertainty"]["bootstrap_repeats"]), seed=int(config["validation"]["seed"]), check_cancel=check))
    pd.concat(all_predictions.values(), ignore_index=True).to_csv(out / "predictions_oof.csv", index=False)
    _write_json(out / "probability_columns.json", {"probability_" + str(i): label for i, label in enumerate(classes)})
    pd.DataFrame(per_class_rows).to_csv(out / "metrics_per_class.csv", index=False)
    pd.DataFrame(per_animal_rows).to_csv(out / "metrics_per_animal.csv", index=False)
    _write_json(out / "metrics_summary.json", model_reports)
    _write_json(out / "paired_comparisons.json", comparisons)
    deployment_fits = []
    if config["deployment"]["fit_final"]:
        emit("deployment", "Tuning a separate all-data deployment fit; outer scores are already fixed", completed_trials, total_trials)
        feature_start = time.perf_counter()
        all_batch = build_features(rows, config, check, training=True)
        isolation_evidence["deployment_features"] = _verify_feature_isolation(rows, all_batch, config)
        deployment_inner = []
        for inner_fold, a, b, gap in _folds(rows, config, inner=True):
            aa, bb = build_features(a, config, check, training=True), build_features(b, config, check)
            if aa.X.empty or bb.X.empty:
                raise DatasetValidationError("The separate all-data fit has an empty inner fold; no final model was created.")
            isolation_evidence["deployment_inner"].append({"fold": inner_fold,
                "raw_split": _split_isolation((inner_fold, a, b, gap), config, inner=True),
                "training_features": _verify_feature_isolation(a, aa, config),
                "validation_features": _verify_feature_isolation(b, bb, config)})
            deployment_inner.append((inner_fold, _inner_trial_score(aa, bb, config, runtime, classes)))
        del aa, bb, a, b, gap
        _write_json(out / "partition_isolation.json", isolation_evidence)
        shared_seconds = time.perf_counter() - feature_start
        for model_index, name in enumerate(config["models"]):
            check()
            seed = int(config["validation"]["seed"]) + 10000 + model_index + (runtime["model_index"] if runtime else 0)
            tune_start = time.perf_counter()
            def final_objective(trial):
                nonlocal completed_trials
                params = (_suggest_params(trial, name, config) if config["tuning"].get("search_space") == "expanded"
                          else _suggest_params(trial, name))
                scores = []
                for inner_fold, score in deployment_inner:
                    check()
                    scores.append(score(name, params, seed + inner_fold))
                value = float(np.mean(scores))
                trial_rows.append({"model": name, "phase": "deployment", "outer_fold": "final", "trial": trial.number,
                    "objective": config["tuning"]["metric"], "value": value, "inner_scores": json.dumps(scores),
                    "params": json.dumps(params, sort_keys=True), "seed": seed})
                completed_trials += 1
                emit("deployment", f"Separate final fit: {name}, trial {trial.number+1}/{config['tuning']['trials']}", completed_trials, total_trials)
                return value
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(final_objective, n_trials=int(config["tuning"]["trials"]), n_jobs=1, show_progress_bar=False)
            tuning_seconds = time.perf_counter() - tune_start
            emit("deployment_fit", f"Fitting the final {name} model on all {len(all_batch.X):,} eligible windows.",
                 completed_trials, total_trials, model=name)
            fit_start = time.perf_counter()
            bundle = fit_model(all_batch, name, study.best_params, config, seed)
            fitting_seconds = time.perf_counter() - fit_start
            asset = f"models/{name}_final.joblib"
            joblib.dump({**bundle, "config": config, "classes": classes,
                "purpose": "deployment fit on all eligible observed rows; validation scores belong to separate outer-fold models",
                "input_sha256": audit["file_info"]["sha256"], "selected_params": study.best_params,
                "feature_definitions": feature_spec(config)}, out / asset)
            emit("deployment_saved", f"Final {name} model fitted in {fitting_seconds:.2f} s and saved at {asset}.",
                 completed_trials, total_trials, model=name)
            deployment_fits.append({"model": name, "asset": asset, "selected_params": study.best_params,
                "feature_order": bundle["feature_names"], "dropped_all_missing_features": bundle["dropped_all_missing_features"],
                "fitted_classes": bundle["label_encoder"].classes_.tolist(),
                "training_windows": len(all_batch.X), "inner_selection_score": study.best_value,
                "warning": "Selection score is not an independent evaluation of the final model. Use the outer evaluation to characterize the training procedure; external deployment validation remains necessary."})
            timing_rows.append({"model": name, "fold": "final", "raw_train_rows": len(rows), "raw_test_rows": 0,
                "train_windows": len(all_batch.X), "test_windows": 0, "preprocessing_seconds_shared": shared_seconds,
                "tuning_seconds": tuning_seconds, "fit_seconds": fitting_seconds, "inference_seconds": 0,
                "threads": config["tuning"]["threads"], "processor": environment["processor"],
                "platform": environment["platform"], "timing_repetitions": 1})
        _write_json(out / "deployment_fits.json", deployment_fits)
        pd.DataFrame(trial_rows, columns=trial_columns).to_csv(out / "tuning_trials.csv", index=False)
        pd.DataFrame(timing_rows).to_csv(out / "timings.csv", index=False)
    if importance_rows:
        importance = pd.DataFrame(importance_rows)
        importance.to_csv(out / "importance_raw.csv", index=False)
        if "scope" in importance:
            importance.groupby(["model", "fold", "scope", "family", "class"], as_index=False).agg(
                mean_recall_drop=("recall_drop", "mean"), sd_recall_drop=("recall_drop", "std"),
                mean_f1_drop=("f1_drop", "mean"), sd_f1_drop=("f1_drop", "std"),
                mean_macro_f1_drop=("macro_f1_drop", "mean"), sd_macro_f1_drop=("macro_f1_drop", "std"),
                support=("support", "first"), n_evaluated=("n_evaluated", "first"),
                full_heldout_class_support=("full_heldout_class_support", "first"), sampling=("sampling", "first")
            ).to_csv(out / "importance_summary.csv", index=False)
            legacy_importance = importance.loc[importance["scope"] == "sensor_family"]
        else:
            legacy_importance = importance
        means = legacy_importance.groupby(["model", "fold", "class", "family"], as_index=False).agg(
            mean_recall_drop=("recall_drop", "mean"), sd_recall_drop=("recall_drop", "std"), support=("support", "first"))
        positive = means["mean_recall_drop"].clip(lower=0)
        denominator = positive.groupby([means["model"], means["fold"], means["class"]]).transform("sum")
        means["positive_share_percent"] = np.where(denominator > 0, positive/denominator*100, np.nan)
        means.to_csv(out / "importance_normalised.csv", index=False)
    limitations = [notice["message"] for notice in audit["warnings"]] + [
        ("Every outer animal is evaluated using the same prespecified hyperparameters. No inner tuning was performed." if fixed else
         "All hyperparameter selection uses inner folds. Temporal settings are fixed by this run's configuration; selecting a setting after inspecting outer results would require another independent evaluation."),
        "Outer folds share training animals/recordings. No naive t test, McNemar stability claim or p value is produced.",
        "Window labels use all native annotations in the physical window. Transition windows are dropped or majority-labelled as configured; ties are dropped. Scores apply to retained windows, not all recording time.",
        audit["bout_definition"],
        "Signal filters are centered and operate offline within each partition/run. This is not a validated causal real-time pipeline.",
        "The supplied VeDBA column is never used. When enabled, VeDBA is recomputed from retained acceleration after decimation; when disabled it is not computed. Static acceleration is estimated only when VeDBA or pose needs it. Previously smoothed acceleration cannot be made raw again.",
        ("Smoothing, static estimation and feature-support bounds are checked inside each outer raw partition." if fixed else
         "New smoothing/static estimation and all feature-support bounds are verified inside their raw partitions at outer and inner levels. Fixed time blocks are annotation-independent recording intervals, not verified biological bouts; their duration does not prove temporal independence."),
        "Undefined higher moments are missing. Features undefined throughout training are removed; the remaining missing features are imputed from training medians only.",
        "Measured times are a single run on the recorded host. Preprocessing is shared between models and must not be counted twice; no 100-fold timing or battery-life claim is inferred.",
        ("A separate all-data deployment fit was tuned after the outer evaluation. Its inner selection score is not independent test performance; deployment validation remains necessary."
         if deployment_fits else "Saved models are outer-fold evaluation models. No all-data deployment model was fitted; fitting and independently validating a deployment package is a separate step.")]
    if config["validation"]["strategy"] == "blocked_time":
        limitations.append("Blocked-time folds can contain the same animals in training and testing. They do not measure generalization to unseen deer; the chosen temporal gap does not prove absence of all autocorrelation.")
    if config.get("timestamp_policy") == "uniform_within_second":
        limitations.extend([
            "Subsecond times are assumed t+rank/n within each animal/session/source second, using all exported rows in original within-bucket order. Source backsteps are stably sorted afterwards. All repetitions and their labels remain; exact source lines and overlap flags are disclosed in timestamp_reconstruction_audit.json and its CSVs. No automatic deduplication occurs.",
            "Reported reconstructed durations sum 1/n seconds per source row. The nominal sampling_hz and target_hz settings do not verify physical sample rate; the latter specifies an optional row-thinning ratio. Sample-index SG has variable physical duration; static estimation and feature windows use the assumed reconstructed clock.",
            "Entire source-second buckets are atomic across raw train/test/validation/embargo assignments. Feature eligibility may still exclude incomplete or mixed-label windows, and configured temporal embargoes may exclude boundary buckets; these are reported separately from repetition retention."])
    if config.get("timestamp_policy") == "exact_elapsed":
        limitations.append("Recorded subsecond times are retained without reconstruction. Each raw sample interval ends at the next recorded timestamp; the final sample in a continuous segment uses its median spacing, or the nominal period for a singleton. Local statistics and static means summarize recorded samples; context_v1 moments use actual interval durations. Clock precision alone does not certify physical acquisition rate or raw sensor provenance.")
    if config["features"].get("motion") == "motion_v1":
        limitations.append("The motion_v1 baseline adds 36 movement and sensor-direction statistics to the selected context representation. Jerk and turning use actual timestamp differences. Spectral summaries at 3 and 10 seconds use explicit within-run 10-Hz interpolation, at least 80% coverage and a native-spacing frequency cap. Undefined features remain missing; frequency peaks describe dynamic acceleration magnitude and are not validated anatomical stride frequencies.")
        limitations.append("The 36 motion features use recorded acceleration before the new Savitzky-Golay filter, with a separate partition-local static estimate. Local and context predictors remain filtered. This isolates sensitivity to filtering the added motion branch; previously applied sensor or export filtering cannot be reversed." if config["features"].get("motion_source") == "raw" else
            "The 36 motion features use the same newly filtered acceleration as the local/context representation. Additional raw gait predictors, when enabled, leave this baseline intact.")
    if config.get("training", {}).get("class_weight") == "mild":
        limitations.append("Mild class weights use sqrt(largest original training-class support / this class's original support), capped at 2 before normalization. Each fit estimates weights only from its own unaugmented training targets. Total effective training mass is preserved; class weights do not add biological replication.")
    if config.get("training", {}).get("rare_phase_augmentation"):
        limitations.append("Rare phase augmentation adds at most three overlapping one-second Running/Trotting training targets per eligible original epoch, at 0.25-second offsets. Each extra target must retain original-label purity and shares its class's original weight mass. Inner validation and outer test remain on the unchanged one-second grid. Additional views are correlated observations, not new independent bouts or animals.")
    if config.get("label_pooling") == "locomotion":
        limitations.append("Running and Trotting are mapped to Fast locomotion only after original seven-class target eligibility is established. This is a six-class task, with the same eligible test centers. Compare against baseline predictions mapped into the same six labels; a higher six-class Macro F1 alone does not show a better classifier.")
    if importance_rows:
        if config["importance"].get("detail") == "multiscale":
            limitations.append("Signed permutation changes in Macro F1, class F1 and recall are retained. Sensor-family and context-scale groups are permuted jointly on every held-out row. Individual-feature diagnostics use a fixed uniform subsample when necessary, with observed class support and undefined metrics for absent classes. Correlated inputs, temporal dependence and out-of-distribution combinations limit interpretation; these are model reliance diagnostics, not causal contributions or independent uncertainty estimates. The legacy normalized sensor-family table is a separate positive-share display, not the signed importance result.")
        else:
            limitations.append("Importance permutes sensor families jointly across held-out feature rows. Correlated inputs and out-of-distribution combinations limit interpretation. Raw signed recall changes are retained; plotted shares clip negatives to zero and are undefined if no positive total. These are model reliance diagnostics, not causal contributions or independent uncertainty estimates.")
    _write_json(out / "pipeline_manifest.json", {"input_sha256": audit["file_info"]["sha256"],
        "split_manifest_sha256": _sha(out / "split_manifest.csv"), "config_sha256": _sha(out / "config.json"),
        "raw_row_ids": "zero-based CSV data-row positions, excluding header; never a predictor",
        "model_assets": "Each joblib contains estimator, train-only imputer, selected feature names, train-only label encoder, configuration and feature definitions. Only load trusted joblib files.",
        "inference_entry_point": "predict_csv(path, trusted_final_joblib, output_path=None, columns=None) uses the separately fitted final bundle on unlabelled new recordings. If no final bundle was requested, only evaluation models are available.",
        "feature_order": [s["feature"] for s in feature_spec(config)], "class_order": classes,
        "effective_sensor_flags": effective_sensor_flags(config),
        "animal_identity_policy": config.get("animal_id_policy", "literal"),
        "identity_crosswalk_file": "identity_crosswalk.json", "identity_crosswalk_sha256": _sha(out / "identity_crosswalk.json"),
        "partition_isolation_file": "partition_isolation.json", "temporal_block_definition": audit["temporal_block_definition"],
        "timestamp_policy": config.get("timestamp_policy", "exact"),
        "timestamp_reconstruction_file": "timestamp_reconstruction_audit.json" if config.get("timestamp_policy") == "uniform_within_second" else None,
        "deployment_fits": deployment_fits,
        **({"execution": runtime, "split_manifest_layout": "One row per CSV row_id. heldout_fold=0 is excluded; otherwise this row trains in every other outer fold."} if runtime else {}),
        "scope": ("Prespecified fixed-parameter animal holdouts with pooled outer predictions." if fixed else
                  "One fixed temporal configuration, nested grouped model tuning and pooled outer predictions."), "limitations": limitations})
    resume_record = {"requested": bool(resume), "reused_folds": reused_folds, "computed_folds": computed_folds,
        "checkpoint_scope": "Complete outer folds, including every requested model. Partial folds and optional all-data deployment fits are fitted again.",
        "identity_fingerprint": checkpoint_identity["fingerprint"],
        "verified": "Dataset bytes, resolved configuration, numerical source, package versions, deterministic raw splits and all checkpoint artifact hashes.",
        "timing_note": "Reused folds retain their original measured runtime and hardware fields; current elapsed time includes recovery and newly computed work."}
    _write_json(out / "resume.json", resume_record)
    if deployment_fits:
        from .model_bundle import export_inference_bundle
        inference = export_inference_bundle(out, config, deployment_fits, classes, environment, audit["file_info"]["sha256"])
    # Manifests and browser URLs use the same portable names on Windows and Unix.
    artifacts = [{"filename": p.relative_to(out).as_posix(), "label": p.name, "size_bytes": p.stat().st_size,
                  "sha256": _sha(p)} for p in sorted(out.rglob("*")) if p.is_file()
                 and not any(part.startswith(".") for part in p.relative_to(out).parts)
                 and p.name not in {"report.json", "studio_result.json"}]
    result = {"status": "completed", "summary": {**audit["summary"], "outer_folds": len(outer),
        "models": names, "elapsed_seconds": time.perf_counter()-started, "configuration": config["features"],
        "strategy": config["validation"]["strategy"], "input_sha256": audit["file_info"]["sha256"]},
        "metrics": model_reports, "models": model_reports, "folds": split_summaries, "deployment_fits": deployment_fits,
        "paired_comparisons": comparisons, "artifacts": artifacts, "limitations": limitations,
        **({"inference": inference} if deployment_fits else {}),
        "warnings": audit["warnings"], "runtime": timing_rows, "resume": resume_record,
        "partition_isolation": {"file": "partition_isolation.json", "outer_folds_checked": len(isolation_evidence["outer"]),
            "inner_folds_checked": sum(len(item["inner"]) for item in isolation_evidence["outer"]),
            "new_processing_checks_passed": True, "upstream_preprocessing_verified": False},
        "confusion_matrices": {name: record["pooled"]["confusion_matrix"] for name, record in model_reports.items()}}
    if verified_folds is not None:
        result["summary"]["elapsed_scope"] = "Assembly and any deployment fit in this process. Independent outer job times are recorded in timings.csv."
    if runtime:
        result.update(evaluation_kind="fixed_loao" if fixed else "nested_cv", execution=runtime)
    _write_json(out / "report.json", result)
    emit("completed", "Independent evaluation complete; review per-animal support and limitations", 1, 1)
    return _jsonable(result)


def predict_csv(path, model_path, output_path=None, columns=None) -> pd.DataFrame:
    """Predict new recordings with a trusted, separately fitted final bundle.

    Behaviour labels are neither required nor read. A constant internal target
    placeholder is used solely to reuse the physical-window extraction code;
    it is never a predictor. All input timing and numeric checks still apply.
    Joblib files execute Python when loaded: use only your own trusted artifacts.
    """
    bundle = joblib.load(model_path)
    if not str(bundle.get("purpose", "")).startswith("deployment fit"):
        raise ValueError("Select a separately fitted final deployment bundle, not an outer-fold evaluation model.")
    config = deepcopy(bundle["config"])
    if columns is not None:
        config["columns"].update(columns)
    rows, audit = _prepare(path, config, for_inference=True)
    if not audit["ok"]:
        raise DatasetValidationError("Inference input audit failed: " + "; ".join(e["message"] for e in audit["errors"]), audit)
    batch = extract_features(rows, config)
    if batch.X.empty:
        raise DatasetValidationError("No complete prediction windows were available in the new recording.")
    predicted, probabilities = _predict(bundle, batch.X, bundle["classes"])
    result = batch.meta.drop(columns=["label", "original_label", "bout_ids"], errors="ignore").copy()
    result["prediction"] = predicted
    result["maximum_probability"] = probabilities.max(axis=1)
    for i, label in enumerate(bundle["classes"]):
        result["probability_" + str(i)] = probabilities[:, i]
    result.attrs["probability_columns"] = {"probability_" + str(i): label for i, label in enumerate(bundle["classes"])}
    result.attrs["warnings"] = audit["warnings"]
    result.attrs["model_sha256"] = _sha(model_path)
    result.attrs["training_input_sha256"] = bundle.get("input_sha256")
    result.attrs["inference_input_sha256"] = audit["file_info"]["sha256"]
    result.attrs["fitted_classes"] = bundle["label_encoder"].classes_.tolist()
    missing = sorted(set(bundle["classes"]) - set(result.attrs["fitted_classes"]))
    if missing:
        result.attrs["warnings"].append({"code": "unsupported_labels",
            "message": "No eligible training windows for these classes. Output probabilities are zero.",
            "classes": missing})
    result.attrs["scope"] = "Forced-label predictions, not a validated unknown-behaviour rejection scheme. Actual labels were not used."
    if output_path is not None:
        result.to_csv(output_path, index=False)
        _write_json(str(output_path) + ".metadata.json", result.attrs)
    return result


