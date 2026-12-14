"""Local elapsed-time inference, grouped validation and XGBoost deployment fits.

Recording I/O, range assignment and trusted model selection belong to the
server. This layer only consumes canonical recordings and writes into a new job.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from joblib import cpu_count
from sklearn.metrics import precision_recall_curve

from .engine import _sha, _write_json, default_config
from .features import effective_sensor_flags, extract_features, feature_spec
from .metrics import basic_scores, evaluate

MAX_ROWS = 2_000_000
_GB = 1_000_000_000
_ACCEL = ["acc_x", "acc_y", "acc_z"]
_MAG = ["mag_x", "mag_y", "mag_z"]
_CUDA_HELP = ("Using CPU. Check the NVIDIA driver with nvidia-smi, available GPU memory, "
              "CUDA_VISIBLE_DEVICES and that this environment has GPU-enabled xgboost "
              "instead of xgboost-cpu. Retry the hardware check after restarting.")


def _memory():
    vm = psutil.virtual_memory()
    total, available = vm.total, vm.available
    try:
        root = Path("/sys/fs/cgroup")
        cap = int((root / "memory.max").read_text())
        used = int((root / "memory.current").read_text())
        total, available = min(total, cap), min(available, max(0, cap - used))
    except (OSError, ValueError):
        pass
    return total, available


def _verify_device(booster, device, *, fitted):
    learner = json.loads(booster.save_config())["learner"]
    actual = learner["generic_param"]["device"]
    if actual != ("cuda:0" if device == "cuda" else "cpu"):
        raise RuntimeError(f"XGBoost requested {device} but selected {actual}.")
    if fitted and device == "cuda":
        updaters = learner["gradient_booster"]["updater"]
        if not any(row["name"] == "grow_gpu_hist" for row in updaters):
            raise RuntimeError("The XGBoost CUDA training algorithm was not active.")


def _benchmark(device):
    import xgboost as xgb

    if device == "cuda" and not xgb.build_info().get("USE_CUDA"):
        raise RuntimeError(f"XGBoost {xgb.__version__} was built without CUDA.")
    x = np.random.default_rng(42).normal(size=(4096, 12)).astype("float32")
    matrix = xgb.DMatrix(x, label=(x[:, 0] > 0).astype(int), nthread=1)
    start = perf_counter()
    model = xgb.train(dict(device=device, tree_method="hist", objective="binary:logistic",
                           seed=42, max_depth=3, nthread=1), matrix, num_boost_round=8)
    _verify_device(model, device, fitted=True)
    if not np.isfinite(model.predict(matrix)).all():
        raise RuntimeError("Probe produced invalid probabilities.")
    return round(1000 * (perf_counter() - start), 2)


def _probe(device):
    # A driver failure or native process abort must not take down the server.
    proc = subprocess.run([sys.executable, "-m", "validation_studio.field_engine", device],
                          env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                   MKL_NUM_THREADS="1"), cwd=Path(__file__).resolve().parents[1],
                          timeout=45, capture_output=True, text=True, errors="replace")
    if proc.returncode:
        detail = proc.stderr.strip() or f"Probe exited with code {proc.returncode}."
        raise RuntimeError(detail[:500])
    return float(proc.stdout.strip())


def hardware(probe=False):
    """Report the host inventory separately from evidence of actual CUDA fits."""
    total, available = _memory()
    notes, gpus = [], []
    try:
        info = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.free",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              errors="replace", timeout=5, check=True)
        gpus = [line.strip() for line in info.stdout.splitlines() if line.strip()]
    except FileNotFoundError:
        notes.append("NVIDIA driver tool nvidia-smi was not found.")
    except (OSError, subprocess.SubprocessError) as exc:
        notes.append(f"NVIDIA inventory unavailable ({str(exc)[:150]}).")
    result = dict(cpu_threads=cpu_count(), ram_available_gb=round(available / _GB, 2),
                  ram_total_gb=round(total / _GB, 2), gpus=gpus, cuda_ready=None,
                  benchmark_ms={"cpu": None, "cuda": None})
    if probe:
        result["cuda_ready"] = False
        for device in ("cpu", "cuda"):
            if device == "cuda" and not gpus:
                notes.append("No NVIDIA GPU detected. CPU selected.")
                break
            try:
                result["benchmark_ms"][device] = _probe(device)
                if device == "cuda":
                    notes.append("CUDA fit and predictions verified on visible device 0.")
                    result["cuda_ready"] = True
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                notes.append(f"{device.upper()} probe failed. {exc}")
                notes.append(_CUDA_HELP if device == "cuda" else "Check the Studio Python installation.")
    elif gpus:
        notes.append("NVIDIA hardware detected. Run the benchmark to verify XGBoost CUDA support.")
    else:
        notes.append("CPU selected.")
    result["detail"] = " ".join(notes)
    return result


def _config(base, use_mag, animals):
    if base:
        cfg = deepcopy(base["config"])
        use_mag = effective_sensor_flags(cfg)["include_magnetometer"]
    else:
        cfg = default_config()
        cfg.update(timestamp_policy="exact_elapsed", input_stage="raw",
                   unlabelled_policy="context_only", other_policy="exclude")
        cfg["features"].update(multitemporal="context_v1", motion="motion_v1",
                               include_magnetometer=use_mag, relative_posture=not use_mag)
    cfg.update(expected_animals=animals, metadata={}, models=["xgboost"])
    columns = ["animal_id", "session", "timestamp", "label", *_ACCEL] + (_MAG if use_mag else [])
    cfg["columns"] = {key: key if key in columns else None for key in cfg["columns"]}
    cfg["validation"]["n_splits"] = animals
    cfg["tuning"].update(threads=min(8, cpu_count()), trials=0)
    cfg["importance"]["enabled"] = False
    cfg["deployment"]["fit_final"] = True
    return cfg


def _rows(frame, cfg, inference):
    """Implement the study's exact_elapsed geometry on the prepared native or resampled clock."""
    sensors = _ACCEL + (_MAG if effective_sensor_flags(cfg)["include_magnetometer"] else [])
    if not set(sensors) <= set(frame) or not np.isfinite(frame[sensors].to_numpy(float)).all():
        raise ValueError("Every sample needs finite values on all selected axes. Check acceleration "
                         "and choose a model without magnetometry if magnetic axes are incomplete.")
    columns = {"animal_id": "_animal", "session": "_session", "timestamp": "_timestamp"}
    rows = frame[[*columns, *sensors]].rename(columns=columns)
    if rows[list(columns.values())].isna().any().any():
        raise ValueError("Every sample needs an animal, session and timestamp.")
    for col in ("_animal", "_session"):
        rows[col] = rows[col].astype(str).str.strip()
        if rows[col].eq("").any():
            raise ValueError("Assign an animal and session to each recording range.")
    if inference:
        # Never use annotations, even to discard windows near label transitions.
        rows["_label"] = "Predict"
    else:
        if "label" not in frame:
            raise ValueError("Training requires a behaviour label column.")
        labels = frame["label"].fillna("").astype(str).str.strip().replace("", "Unlabelled")
        if labels.str.len().max() > 128 or labels.str.casefold().eq("uncertain").any():
            raise ValueError("Use labels up to 128 characters. Uncertain is reserved for low confidence.")
        rows["_label"] = labels
    rows["_row_id"] = np.arange(len(rows))
    # Keep the first selected recording first in the preview even when the
    # other animals or sessions sort earlier alphabetically.
    rows["_order"] = rows.groupby(["_animal", "_session"], sort=False).ngroup()
    rows = rows.sort_values(["_order", "_timestamp"], ignore_index=True)
    rows["_time_ns"] = rows["_timestamp"].astype("datetime64[ns]").astype("int64")
    order = rows.pop("_order")
    same = order.eq(order.shift())
    delta = rows["_time_ns"].diff()
    if (same & (delta <= 0)).any():
        raise ValueError("Overlapping samples in an animal/session. Split files into unique sessions.")
    nominal_ns = 1e9 / cfg["sampling_hz"]
    boundary = ~same | (delta > nominal_ns * 1.5)
    rows["_segment"] = boundary.cumsum()
    groups = rows.groupby("_segment", sort=False)
    rows["_ordinal"] = groups.cumcount()
    rows["_segment_start_ns"] = groups["_time_ns"].transform("first")
    # Each interval ends at the next actual sample. For the final sample in
    # each continuous run use its median interval, as in engine._prepare_csv.
    within = delta.mask(boundary)
    typical = within.groupby(rows["_segment"], sort=False).transform("median").fillna(nominal_ns)
    duration = within.shift(-1).fillna(typical).round().astype(np.int64)
    rows["_sample_end_ns"] = rows["_time_ns"] + duration
    rows["_bout"] = (boundary | rows["_label"].ne(rows["_label"].shift())).cumsum()
    return rows


def _load(model_dir):
    """Only the caller may choose trusted built-in IDs or local job paths."""
    import xgboost as xgb

    if isinstance(model_dir, str):
        from .study_models import load_model
        study = load_model(model_dir)
        return dict(config=study["config"], classes=study["classes"], features=study["feature_names"],
                    medians=study["imputer"].statistics_, booster=study["model"].get_booster(),
                    parent=model_dir)
    if not isinstance(model_dir, Path):
        raise ValueError("Select a trained model before inference or fine-tuning.")
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    asset = model_dir / "model.ubj"
    required = {"sha256", "xgboost_version", "config", "classes", "features", "medians"}
    if (meta.get("format") != "field-xgb-v1" or not required <= meta.keys()
            or not asset.is_file() or _sha(asset) != meta["sha256"]):
        raise ValueError("The saved model is incomplete or has changed. Select another completed job.")
    # A newer XGBoost can write multiclass vector intercepts that older
    # readers silently reinterpret as scalars. Check before deserialization.
    saved = tuple(map(int, meta["xgboost_version"].split(".")[:2]))
    current = tuple(map(int, xgb.__version__.split(".")[:2]))
    if saved > current:
        raise ValueError(f"Model created with XGBoost {meta['xgboost_version']}. "
                         "Use the original environment or a newer XGBoost to keep its probabilities intact.")
    booster = xgb.Booster()
    booster.load_model(asset)
    names = [item["feature"] for item in feature_spec(meta["config"])]
    used = set(meta["features"])
    if (booster.num_features() != len(used) or [n for n in names if n in used] != meta["features"]
            or len(meta["medians"]) != len(used) or not np.isfinite(meta["medians"]).all()):
        raise ValueError("The saved input schema has changed. Restore both model files from the same job.")
    return dict(meta, booster=booster, parent=meta["sha256"])


def _matrix(X, model):
    names = model["features"]
    if set(names) - set(X.columns) or len(names) != len(model["medians"]):
        raise ValueError("This feature schema does not match the saved model. Check the Studio version.")
    values = X[names].to_numpy(dtype=float)
    return np.where(np.isnan(values), np.asarray(model["medians"], dtype=float), values)


def _fit(X, y, params, base=None):
    """Median imputation uses only training animals, or the original fit on continuation."""
    import xgboost as xgb

    classes = np.unique(y).tolist()
    if base:
        if set(classes) != set(base["classes"]):
            raise ValueError("Fine-tuning needs every original class and no new ones. Expected "
                             + ", ".join(base["classes"]) + ". Found " + ", ".join(classes) + ".")
        model = {key: base[key] for key in ("classes", "features", "medians")}
    else:
        medians = X.median().dropna()
        if medians.empty:
            raise ValueError("All features are undefined in this training split.")
        model = dict(classes=classes, features=medians.index.tolist(), medians=medians.tolist())
    encoded = pd.Categorical(y, categories=model["classes"]).codes
    train = xgb.DMatrix(_matrix(X, model), label=encoded, nthread=params["nthread"])
    settings = params.copy()
    rounds = settings.pop("rounds")
    if len(classes) == 2:
        settings.update(objective="binary:logistic")
    else:
        settings.update(objective="multi:softprob", num_class=len(classes))
    booster = xgb.train(settings, train, num_boost_round=rounds, xgb_model=base["booster"] if base else None)
    _verify_device(booster, settings["device"], fitted=True)
    return dict(model, booster=booster)


def _predict(model, X, classes, params):
    import xgboost as xgb

    booster = model["booster"]
    booster.set_param({"device": params["device"], "nthread": params["nthread"]})
    matrix = xgb.DMatrix(_matrix(X, model), nthread=params["nthread"])
    proba = booster.predict(matrix)
    _verify_device(booster, params["device"], fitted=False)
    if proba.ndim == 1:
        proba = np.column_stack((1 - proba, proba))
    if not np.isfinite(proba).all() or proba.shape[1] != len(model["classes"]):
        raise ValueError("Invalid model probabilities. Check the saved classifier and feature schema.")
    aligned = np.zeros((len(X), len(classes)))
    aligned[:, [classes.index(label) for label in model["classes"]]] = proba
    return aligned


def _compute(batch, mode, base, classes, loao, params, log):
    if mode == "inference":
        return base, _predict(base, batch.X, classes, params), None
    proba, metrics = None, None
    if mode == "training" and loao:
        animals = batch.meta["animal_id"].unique()
        if not 2 <= len(animals) <= 100:
            raise ValueError("LOAO needs 2–100 animals with labelled windows. Review the assignments "
                             "or disable validation to fit a deployment model only.")
        proba = np.zeros((len(batch.y), len(classes)))
        folds = []
        for number, animal in enumerate(animals, start=1):
            log(f"LOAO {number}/{len(animals)} · holding out {animal}")
            test = batch.meta["animal_id"].eq(animal).to_numpy()
            train_classes = np.unique(batch.y[~test])
            if len(train_classes) < 2:
                raise ValueError(f"Holding out {animal} leaves one training class. Add labelled animals "
                                 "or disable LOAO to fit a deployment model only.")
            fitted = _fit(batch.X.loc[~test], batch.y[~test], params)
            proba[test] = _predict(fitted, batch.X.loc[test], classes, params)
            scores = basic_scores(batch.y[test], np.take(classes, proba[test].argmax(axis=1)))
            log(f"Tested {test.sum():,} windows · OA {scores['accuracy']:.1%} · macro F1 {scores['macro_f1']:.1%}")
            folds.append(dict(animal_id=animal, windows=int(test.sum()), oa=scores["accuracy"],
                              macro_f1=scores["macro_f1"], missing_train_classes=sorted(set(classes) - set(train_classes))))
            del fitted
        metrics = evaluate(batch.y, np.take(classes, proba.argmax(axis=1)), proba, classes, batch.meta)
        metrics.update(oa=metrics["accuracy"], folds=folds)
    log(f"{'Continuing' if base else 'Fitting'} XGBoost on {len(batch.y):,} labelled windows")
    return _fit(batch.X, batch.y, params, base), proba, metrics


def _predictions(windows, proba, classes, threshold):
    confidence = proba.max(axis=1)
    raw = np.take(classes, proba.argmax(axis=1))
    pred = windows.assign(prediction=raw, confidence=confidence,
                          label=np.where(confidence < threshold, "Uncertain", raw))
    for index in range(len(classes)):
        pred[f"probability_{index}"] = proba[:, index]
    # Do not join across gaps, label transitions or separate recording ranges.
    split = (pred["start"].ne(pred["end"].shift()) | pred["label"].ne(pred["label"].shift())
             | pred["session"].ne(pred["session"].shift())
             | pred["animal_id"].ne(pred["animal_id"].shift()))
    bouts = pred.groupby(split.cumsum(), sort=False).agg(
        animal_id=("animal_id", "first"), session=("session", "first"),
        start=("start", "first"), end=("end", "last"), seconds=("start", "size"),
        label=("label", "first"), confidence=("confidence", "mean"))
    return pred, bouts


def _export_scores(out, batch, proba, classes, metrics):
    _write_json(out / "performance.json", metrics)
    pd.DataFrame(metrics["folds"]).to_csv(out / "folds.csv", index=False)
    curves = []
    with (out / "precision_recall.csv").open("w", encoding="utf-8", newline="") as stream:
        for index, label in enumerate(classes):
            p, r, t = precision_recall_curve(batch.y == label, proba[:, index])
            pd.DataFrame(dict(label=label, precision=p, recall=r, threshold=np.r_[t, np.nan])).to_csv(
                stream, index=False, header=index == 0)
            # Preserve both sides of vertical jumps on the display grid. All
            # probabilities contribute to average precision and the CSV.
            points = np.unique(np.searchsorted(-r, np.linspace(-1, 0, 75)))
            points = np.unique(np.r_[points, points[1:] - 1, len(r) - 1])[::-1]
            row = metrics["per_class"][index]
            curves.append({**{k: row[k] for k in ("label", "support", "precision", "recall", "f1")},
                           "ap": row["average_precision"],
                           "pr": np.column_stack((r[points], p[points])).round(7).tolist()})
    return curves


def _save(out, model, cfg, params, parent):
    import xgboost as xgb

    asset = out / "model.ubj"
    booster = model["booster"]
    booster.save_model(asset)
    gain = booster.get_score(importance_type="gain")
    importance = pd.DataFrame({"feature": model["features"],
        "mean_split_gain": [gain.get(f"f{i}", 0.0) for i in range(len(model["features"]))]}
    ).sort_values("mean_split_gain", ascending=False)
    importance.to_csv(out / "gain.csv", index=False)
    _write_json(out / "model.json", dict(format="field-xgb-v1", xgboost_version=xgb.__version__, config=cfg, params=params,
                parent=parent, total_rounds=booster.num_boosted_rounds(), sha256=_sha(asset),
                use_mag=effective_sensor_flags(cfg)["include_magnetometer"], classes=model["classes"],
                features=model["features"], medians=model["medians"]))
    return importance.head(15).rename(columns={"mean_split_gain": "value"}).to_dict("records")


def _preflight(frame, out, mode, rounds, depth):
    if len(frame) < 5 or len(frame) > MAX_ROWS:
        raise ValueError(f"Choose at least one second and up to {MAX_ROWS:,} samples. Split larger recordings.")
    training = mode != "inference"
    nclasses = frame["label"].nunique() if training and "label" in frame else 0
    nodes = min(2**depth, len(frame) // 10) * rounds * min(32, nclasses)
    need = 256 * 1024**2 + len(frame) * (4000 if training else 2800) + nodes * 128
    _, available = _memory()
    if need > available * .75:
        raise ValueError(f"Estimated RAM needed {need/_GB:.2f} GB exceeds 75% of available "
                         f"{available/_GB:.2f} GB. Close applications or select a shorter range.")
    out.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(out).free < 64 * 1024**2 + len(frame) * 500 + nodes * 96:
        raise ValueError("Insufficient disk space for analysis files. Free space or shorten the range.")
    return need


def run_field(frame, out, *, mode="inference", model_dir=None, use_mag=False, device="auto",
              rounds=80, depth=5, learning_rate=.1, loao=True, threshold=0., log=print):
    """Fit or apply a model, returning a JSON-safe summary and named exports.

    The caller must allocate a new output directory. A str model_dir is always
    a catalogue ID. A Path must point to an application-owned completed job.
    """
    from . import __version__
    import xgboost as xgb

    started = perf_counter()
    out = Path(out)
    if mode not in ("inference", "training", "finetune") or device not in ("cpu", "cuda", "auto"):
        raise ValueError("Choose inference, training or finetune and a CPU, CUDA or auto device.")
    if (type(rounds) is not int or not 1 <= rounds <= 500 or type(depth) is not int
            or not 1 <= depth <= 10 or not .001 <= learning_rate <= 1 or not 0 <= threshold <= 1):
        raise ValueError("Use 1–500 rounds, depth 1–10, learning rate 0.001–1 and confidence 0–1.")
    need = _preflight(frame, out, mode, rounds, depth)
    log(f"{len(frame):,} samples · estimated working memory {need/_GB:.2f} GB")
    if (out / "model.ubj").exists() or (out / "analysis.json").exists():
        raise ValueError("Choose a fresh job directory to preserve previous results.")
    base = None if mode == "training" else _load(model_dir)
    cfg = _config(base, use_mag, frame["animal_id"].nunique())
    rows = _rows(frame, cfg, mode == "inference")
    warnings = []

    def warn(message):
        warnings.append(message)
        log(message)

    segments = rows["_segment"].nunique()
    if segments > 5000:
        raise ValueError("Over 5,000 continuous segments. Check clock gaps and split recordings into smaller jobs.")
    log(f"Computing VeDBA and features in 1 s elapsed windows · {segments:,} continuous segment(s)")
    last_update = perf_counter()

    def feature_progress():
        nonlocal last_update
        now = perf_counter()
        if now - last_update > 15:
            last_update = now
            log(f"Extracting features · {now - started:.0f} s elapsed · {_memory()[1]/_GB:.1f} GB RAM free")

    batch = extract_features(rows, cfg, check_cancel=feature_progress)
    if batch.X.empty:
        raise ValueError("No complete one-second windows. Check continuity and, for training, "
                         "supply consistent behaviour labels for complete seconds.")
    omitted = set(rows["_animal"]) - set(batch.meta["animal_id"])
    if omitted:
        warn(f"{len(omitted)} animals had no eligible windows. Check labels and segment lengths.")
    del rows
    classes = base["classes"] if mode == "inference" else np.unique(batch.y).tolist()
    if not 2 <= len(classes) <= 32:
        raise ValueError(f"Found {len(classes)} classes after filtering. Training requires 2–32 "
                         "behaviours with complete labelled seconds. Check labels and range assignments.")
    if mode == "finetune":
        warn("Continuing a previous fit. No independent validation is reported for fine-tuning.")
    if mode != "inference":
        log(f"Excluded {batch.diagnostics['transition_windows_dropped']:,} mixed-label "
            f"and {batch.diagnostics['unlabelled_windows_dropped']:,} unlabelled windows")
    log(f"{len(batch.y):,} eligible windows · {batch.X.shape[1]} candidate features")
    selected = "cpu"
    if device != "cpu":
        log("Checking the available device in a separate process")
        inventory = hardware(probe=True)
        if inventory["cuda_ready"]:
            selected = "cuda"
        elif inventory["gpus"] or device == "cuda":
            warn(inventory["detail"])
    params = dict(device=selected, nthread=cfg["tuning"]["threads"], seed=42, tree_method="hist",
                  rounds=rounds, max_depth=depth, learning_rate=learning_rate)
    log(f"Using {selected.upper()} · {params['nthread']} CPU threads")
    try:
        model, proba, metrics = _compute(batch, mode, base, classes, loao, params, log)
    except (xgb.core.XGBoostError, RuntimeError, OSError) as error:
        if selected != "cuda":
            raise
        warn(f"CUDA failed. {str(error)[:350]} {_CUDA_HELP} Restarting this analysis on CPU.")
        params["device"] = "cpu"
        model, proba, metrics = _compute(batch, mode, base, classes, loao, params, log)

    log("Writing features and analysis exports")
    meta = batch.meta
    windows = pd.DataFrame({"animal_id": meta["animal_id"], "session": meta["session_id"],
                            "samples": meta["samples_per_window"]})
    unit = "ns" if (meta["window_start_ns"] % 1_000_000).any() else "ms"
    for name in ("start", "end"):
        times = meta[f"window_{name}_ns"].to_numpy(dtype="datetime64[ns]")
        windows[name] = np.datetime_as_string(times, unit=unit)
    if mode != "inference":
        windows["observed"] = batch.y
    pd.concat([windows, batch.X], axis=1).to_csv(out / "features.csv.gz", index=False,
        compression={"method": "gzip", "compresslevel": 1}, chunksize=2000)
    pd.DataFrame(feature_spec(cfg)).to_csv(out / "feature_definitions.csv", index=False)
    files = ["analysis.json", "features.csv.gz", "feature_definitions.csv"]
    charts = {"classes": [], "importance": []}
    bouts = pd.DataFrame()
    counts = pd.Series(batch.y).value_counts()
    if proba is not None:
        pred, bouts = _predictions(windows, proba, classes, threshold)
        pred.to_csv(out / "predictions.csv", index=False)
        bouts.to_csv(out / "bouts.csv", index=False)
        files += ["predictions.csv", "bouts.csv"]
        counts = pred["label"].value_counts()
    if metrics:
        if any(f["missing_train_classes"] for f in metrics["folds"]):
            warn("Some classes were absent in a training fold. Their held-out probability is zero. See folds.csv.")
        charts["classes"] = _export_scores(out, batch, proba, classes, metrics)
        files += ["performance.json", "folds.csv", "precision_recall.csv"]
    parent = base["parent"] if base else None
    if mode != "inference":
        charts["importance"] = _save(out, model, cfg, params, parent)
        files += ["model.json", "model.ubj", "gain.csv"]
    summary = dict(mode=mode, windows=len(batch.y), classes=classes, device=params["device"],
                   elapsed_s=round(perf_counter()-started, 3), warnings=warnings, metrics=metrics,
                   counts=counts.to_dict(), bouts=bouts.head(300).to_dict("records"),
                   bout_count=len(bouts), files=files, threshold=threshold, charts=charts)
    _write_json(out / "analysis.json", dict(summary, parent=parent, studio_version=__version__,
                xgboost_version=xgb.__version__, estimated_memory_bytes=need,
                device_requested=device, features=cfg["features"], diagnostics=batch.diagnostics,
                probability_columns={f"probability_{i}": label for i, label in enumerate(classes)}))
    log(f"Completed in {summary['elapsed_s']:.2f} s")
    return summary


if __name__ == "__main__":
    if sys.argv[1:] not in (["cpu"], ["cuda"]):
        raise SystemExit("Supply cpu or cuda to run the hardware benchmark.")
    try:
        print(_benchmark(sys.argv[1]))
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
