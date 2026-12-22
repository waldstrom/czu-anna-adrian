"""Process-shared cache of deterministic, complete-animal features on Apollo.

A verified feature matrix is mapped read-only. Labels, metadata and diagnostics
are reconstructed using safe, typed formats. Train-only preprocessing and
model state are always owned by the current fold. Use a local POSIX filesystem.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
import scipy

from .animal_cache import partition_extractor
from .features import FeatureBatch
from .runtime import digest


def _fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


@lru_cache(maxsize=1)
def _software():
    root = Path(__file__).parent
    files = ("engine.py", "animal_cache.py", "apollo_cache.py", "features.py", "feature_parallel.py",
             "motion_features.py", "multitemporal_features.py")
    return {"modules": {name: digest(root / name) for name in files}, "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__}


@contextmanager
def _locked(lock, exclusive, check_cancel):
    import fcntl

    with lock.open("a+b") as stream:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        if check_cancel is None:
            fcntl.flock(stream, operation)
        else:
            while True:
                check_cancel()
                try:
                    fcntl.flock(stream, operation | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(.1)
        yield  # Closing the file also releases the lock after cancellation or a crash.


def _load(entry, key):
    try:
        record = json.loads((entry / "manifest.json").read_bytes())
        header = record["payload"]
        if record["checksum"] != _fingerprint(header) or _fingerprint(header["input"]) != key:
            return None
        for name in ("X.npy", "y.npy", "meta.parquet"):
            if digest(entry / name) != header["sha256"][name]:
                return None
        matrix = np.load(entry / "X.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(entry / "y.npy", mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(labels), len(header["columns"])):
            return None
        X = pd.DataFrame(matrix, columns=header["columns"], copy=False)
        meta = pd.read_parquet(entry / "meta.parquet", engine="pyarrow")
        if len(meta) != len(labels):
            return None
        return FeatureBatch(X, labels, meta, header["diagnostics"])
    except (FileNotFoundError, ValueError, KeyError, TypeError, EOFError):
        return None


def _publish(entry, key, identity, batch):
    entry.parent.mkdir(parents=True, exist_ok=True)
    # The caller holds the key's exclusive lock. Reclaim staging directories
    # left by a killed builder without touching any other ongoing extraction.
    for stale in entry.parent.glob(f".{key}-*"):
        shutil.rmtree(stale)
    with tempfile.TemporaryDirectory(prefix=f".{key}-", dir=entry.parent) as name:
        stage = Path(name)
        matrix = batch.X.to_numpy(copy=False)
        if matrix.dtype.kind != "f" or any(dtype != matrix.dtype for dtype in batch.X.dtypes):
            raise ValueError("The Apollo feature cache requires homogeneous floating-point sensor features.")
        np.save(stage / "X.npy", matrix, allow_pickle=False)
        np.save(stage / "y.npy", batch.y, allow_pickle=False)
        batch.meta.to_parquet(stage / "meta.parquet", engine="pyarrow", version="2.6", compression="snappy")
        names = ("X.npy", "y.npy", "meta.parquet")
        header = {"input": identity, "columns": list(batch.X), "diagnostics": batch.diagnostics,
                  "sha256": {name: digest(stage / name) for name in names}}
        record = {"payload": header, "checksum": _fingerprint(header)}
        (stage / "manifest.json").write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        if entry.exists():
            shutil.rmtree(entry)  # A failed checksum was rechecked under the exclusive lock.
        os.replace(stage, entry)


def apollo_partition_extractor(frame, config, extract, *, directory, source_sha, progress=None):
    """Return the Studio partition extractor backed by verified complete-animal shards."""
    if not isinstance(source_sha, str) or not re.fullmatch("[0-9a-f]{64}", source_sha):
        raise ValueError("A verified source SHA-256 is required for the Apollo feature cache.")
    # Include every raw/feature setting by default, except settings for fitting,
    # reporting and the split sampler. The complete-animal gate additionally
    # rejects training augmentation and checks exact row identity and order.
    settings = {k: v for k, v in config.items() if k not in {
        "models", "training", "tuning", "importance", "uncertainty", "deployment", "validation", "label_pooling"}}
    namespace = _fingerprint({"format": 1, "source_sha256": source_sha, "settings": settings, "software": _software()})
    base = Path(directory) / "animals-v1" / namespace

    def complete(rows, resolved, check_cancel=None, *, training=False):
        animal = str(rows["_animal"].iat[0])
        # Hash the actual ordered canonical values as well as the source SHA.
        # This covers row IDs, index, partial recordings, clocks and sensors.
        row_hashes = pd.util.hash_pandas_object(rows, index=True).to_numpy()
        identity = {"namespace": namespace, "animal": animal, "source_sha256": source_sha,
                    "raw_rows": len(rows), "ordered_rows_sha256": hashlib.sha256(row_hashes).hexdigest(),
                    "schema": [(str(c), str(t)) for c, t in rows.dtypes.items()]}
        key = _fingerprint(identity)
        base.mkdir(parents=True, exist_ok=True)
        entry, lock = base / key, base / (key + ".lock")
        with _locked(lock, False, check_cancel):
            batch = _load(entry, key)
        built = False
        if batch is None:
            with _locked(lock, True, check_cancel):
                batch = _load(entry, key)
                if batch is None:
                    if progress:
                        progress({"stage": "feature_animal", "animal": animal, "rows": len(rows),
                                  "message": f"Extracting {len(rows):,} sensor rows for {animal} into the shared feature cache."})
                    # Exact elapsed-time extraction applies locomotion pooling
                    # after computing common target windows and signal features.
                    neutral = {**resolved, "label_pooling": "off"}
                    fresh = extract(rows, neutral, check_cancel, training=training)
                    _publish(entry, key, identity, fresh)
                    del fresh
                    batch = _load(entry, key)
                    if batch is None:
                        raise OSError(f"Cannot verify newly written feature cache for {animal}.")
                    built = True
        if progress:
            action = "Published" if built else "Reused"
            progress({"stage": "apollo_feature_cache", "animal": animal, "cache_hit": not built,
                      "windows": len(batch.y), "columns": len(batch.X.columns),
                      "message": f"{action} {len(batch.y):,} verified {animal} windows from the shared feature cache."})
        if resolved.get("label_pooling", "off") == "locomotion" and len(batch.y):
            pooled = np.where(np.isin(batch.y, ["Running", "Trotting"]), "Fast locomotion", batch.y)
            meta = batch.meta.assign(original_label=batch.y.copy(), label=pooled)
            return FeatureBatch(batch.X, pooled, meta, batch.diagnostics)
        return batch

    return partition_extractor(frame, config, extract, progress=progress, complete_animal=complete)
