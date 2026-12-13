"""Losslessly cache successful raw preparations in one atomically published file.

The payload is Parquet v2.6, including pandas schema and Studio's audit, followed
by its 32-byte SHA-256. Readers verify one immutable file generation before
using either the raw columns or the lightweight audit. Cached files contain no
Python objects to unpickle.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile

from .runtime import _replace_with_retry, read_json, write_json


FORMAT_VERSION = 1
_HEADER_FORMAT = 1  # Bump when CSV sniffing, header normalization or the sidecar changes.
_METADATA = b"deer-studio.raw-preparation"
_LOG = logging.getLogger(__name__)


def _path(directory, key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Prepared cache keys must be SHA-256 hex digests.")
    return Path(directory) / f"v{FORMAT_VERSION}" / f"{key}.cache"


def _header_checksum(payload):
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _valid_header(info, columns, source_sha):
    return (isinstance(info, dict) and info.get("sha256") == source_sha
            and isinstance(source_sha, str) and re.fullmatch(r"[0-9a-f]{64}", source_sha)
            and isinstance(info.get("name"), str) and bool(info["name"])
            and type(info.get("size_bytes")) is int and info["size_bytes"] >= 0
            and info.get("delimiter") in (",", ";", "\t", "|")
            and info.get("encoding") in ("utf-8-sig", "cp1252")
            and isinstance(columns, list) and bool(columns) and all(isinstance(c, str) for c in columns))


def get_cached_csv_header(directory, source_sha, loader, *, is_current=None):
    """Resolve the CSV dialect and columns once per verified source and parser."""
    import pandas as pd

    if directory is None:
        return loader()
    path = Path(directory) / "csv-header.json"
    parser = [_HEADER_FORMAT, list(sys.version_info[:3]), pd.__version__]
    try:
        saved = read_json(path)
        if saved is not None:
            payload = saved["payload"]
            if (saved["checksum"] == _header_checksum(payload) and payload["parser"] == parser
                    and _valid_header(payload["info"], payload["columns"], source_sha)):
                return payload["info"], payload["columns"]
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
        _LOG.debug("Cannot read cached CSV header: %s", error)

    info, columns = loader()  # Preserve the ordinary parser's errors and result.
    try:
        if _valid_header(info, columns, source_sha) and (is_current is None or is_current()):
            payload = {"parser": parser, "info": info, "columns": columns}
            write_json(path, {"payload": payload, "checksum": _header_checksum(payload)})
    except (OSError, ValueError, TypeError, RecursionError) as error:
        _LOG.debug("Cannot write cached CSV header: %s", error)
    return info, columns


def load_prepared(directory, key, *, audit_only=False):
    """Return (frame, audit) on a verified hit, or (None, audit) for audit_only."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = _path(directory, key)
        with pa.memory_map(str(path), "r") as source:
            # Mapping the file lets hashing and Parquet share the same bytes,
            # even when another process atomically replaces this path.
            size = source.size()
            if size <= 32:
                return None
            mapped = source.read_buffer()
            payload = mapped.slice(0, size - 32)
            if hashlib.sha256(payload).digest() != mapped.slice(size - 32).to_pybytes():
                return None
            parquet = pq.ParquetFile(pa.BufferReader(payload))
            header = json.loads(parquet.schema_arrow.metadata[_METADATA])
            if header["format"] != FORMAT_VERSION or header["key"] != key:
                return None
            audit = header["audit"]
            if audit["ok"] is not True or audit["summary"]["row_count"] != parquet.metadata.num_rows:
                return None
            frame = None if audit_only else parquet.read(use_pandas_metadata=True).to_pandas()
            return frame, audit
    except FileNotFoundError:
        return None
    except Exception as error:
        # A failed optional cache must not prevent the ordinary CSV audit.
        _LOG.debug("Cannot read prepared cache entry %s: %s", key, error)
        return None


def save_prepared(directory, key, frame, audit):
    """Atomically publish one completed, successful preparation if caching works."""
    temporary = None
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if audit["ok"] is not True or audit["summary"]["row_count"] != len(frame):
            return False
        path = _path(directory, key)
        table = pa.Table.from_pandas(frame, preserve_index=None, safe=True)
        metadata = dict(table.schema.metadata or {})
        metadata[_METADATA] = json.dumps(
            {"format": FORMAT_VERSION, "key": key, "audit": audit},
            ensure_ascii=False, allow_nan=False, separators=(",", ":"),
        ).encode("utf-8")
        table = table.replace_schema_metadata(metadata)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
        with os.fdopen(fd, "w+b") as stream:
            pq.write_table(table, stream, version="2.6", compression="snappy", write_statistics=False)
            stream.seek(0)
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
            stream.write(checksum.digest())
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(temporary, path)
        return True
    except Exception as error:
        _LOG.debug("Cannot write prepared cache entry %s: %s", key, error)
        return False
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass  # Successful publication consumed the temporary name.
            except OSError as error:
                _LOG.debug("Cannot remove temporary prepared cache file: %s", error)
