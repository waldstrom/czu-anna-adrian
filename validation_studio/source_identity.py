"""Content identity of a registered Studio source, shared across processes."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import time

from . import runtime


@dataclass(frozen=True)
class SourceIdentity:
    sha256: str
    size_bytes: int
    _stamp: tuple | None
    _directory: Path


def registered_cache_dir(path) -> Path | None:
    path = Path(path)
    directory = path.parent
    if (path.name == "input.csv" and directory.parent.name == "datasets"
            and re.fullmatch(r"[0-9a-f]{32}", directory.name)
            and (directory / "dataset.json").is_file()):
        return directory / ".prepared-cache"
    return None


def _local_linux(dev):
    # Remote/coarse filesystems can synthesise inode numbers or cache attrs.
    device = f"{os.major(dev)}:{os.minor(dev)}"
    local = {"ext4", "xfs", "btrfs", "tmpfs"}
    try:
        with open("/proc/self/mountinfo", "rb") as mounts:
            for line in mounts:
                fields, _, kind = line.partition(b" - ")
                if fields.split(None, 3)[2] == device.encode():
                    return kind.split(None, 1)[0].decode("ascii") in local
    except (OSError, IndexError, UnicodeError):
        pass
    return False


def _windows_stamp(source, path, size):
    # st_ctime historically reports file creation time on Windows. For a
    # local NTFS disk, request the separate ChangeTime of the open file.
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class FileBasicInfo(ctypes.Structure):
        _fields_ = [(key, ctypes.c_longlong) for key in
                    ("creation", "access", "write", "change")] + [("attributes", wintypes.DWORD)]

    class FileIdInfo(ctypes.Structure):
        _fields_ = [("volume_serial", ctypes.c_uint64), ("file_id", ctypes.c_ubyte * 16)]

    kernel = ctypes.windll.kernel32
    if kernel.GetDriveTypeW(ctypes.c_wchar_p(path.resolve().anchor)) != 3:  # DRIVE_FIXED
        return None
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(source.fileno()))
    fs = ctypes.create_unicode_buffer(32)
    if (not kernel.GetVolumeInformationByHandleW(handle, None, 0, None, None, None, fs, len(fs))
            or fs.value != "NTFS"):
        return None
    # The serial + 128-bit ID identify the actual open file even if the
    # Python runtime exposes zero st_dev/st_ino through fstat.
    file_id = FileIdInfo()
    if (not kernel.GetFileInformationByHandleEx(handle, 18, ctypes.byref(file_id), ctypes.sizeof(file_id))
            or not file_id.volume_serial or not any(file_id.file_id)):  # FileIdInfo
        return None
    basic = FileBasicInfo()
    if not kernel.GetFileInformationByHandleEx(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
        return None
    change_ns = (basic.change - 116444736000000000) * 100  # FILETIME to Unix nanoseconds
    if change_ns <= 0:
        return None
    return ("ntfs", file_id.volume_serial, bytes(file_id.file_id).hex(), size, basic.write, change_ns)


def _metadata(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _stamp(source, path, info):
    if not stat.S_ISREG(info.st_mode):
        return None
    if os.name == "nt":
        try:
            return _windows_stamp(source, path, info.st_size)
        except (AttributeError, OSError):
            return None
    if (sys.platform == "linux" and info.st_dev and info.st_ino
            and info.st_ctime_ns > 0 and _local_linux(info.st_dev)):
        return (sys.platform, *_metadata(info), info.st_ctime_ns)
    return None


def _record_digest(stamp, sha):
    return hashlib.sha256(json.dumps([stamp, sha], separators=(",", ":")).encode()).hexdigest()


def _read_identity(record, stamp):
    if stamp is None:
        return None
    try:
        value = runtime.read_json(record)
        if not isinstance(value, dict):
            return None
        sha = value.get("sha256")
        if (value.get("stamp") == list(stamp) and isinstance(sha, str)
                and re.fullmatch(r"[0-9a-f]{64}", sha)
                and value.get("checksum") == _record_digest(stamp, sha)):
            return sha
    except (OSError, UnicodeError, ValueError):
        pass
    return None


def _hash_stream(source):
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def source_identity(path, cache_dir) -> SourceIdentity:
    path, directory = Path(path), Path(cache_dir)
    record = directory / "source-identity.json"
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        original_stamp = _stamp(source, path, before)
        stamp = original_stamp
        # Files with changes in the current filesystem clock tick can share
        # timestamps. Only memoize snapshots demonstrably older than that tick.
        if stamp is not None and stamp[-1] > time.time_ns() - 1_000_000_000:
            stamp = None
        sha = _read_identity(record, stamp)
        calculated = sha is None
        if calculated:
            sha = _hash_stream(source)
        # Reopen by name to detect a rename during hashing. On some Windows
        # Python releases stat(path) and fstat(handle) expose different ctimes.
        with path.open("rb") as current:
            after = os.fstat(current.fileno())
            if (_metadata(after) != _metadata(before) or
                    (original_stamp is not None and _stamp(current, path, after) != original_stamp)):
                raise OSError("The source CSV changed during checksum verification.")
    if calculated and stamp is not None:
        try:
            runtime.write_json(record, {"stamp": stamp, "sha256": sha,
                                        "checksum": _record_digest(stamp, sha)})
        except OSError:
            pass  # Read-only workspace or a full cache disk.
    return SourceIdentity(sha, before.st_size, stamp, directory)


def source_unchanged(path, identity: SourceIdentity) -> bool:
    """Check the path again after preparing or loading data, including replacement."""
    try:
        if identity._stamp is not None:
            path = Path(path)
            with path.open("rb") as source:
                return _stamp(source, path, os.fstat(source.fileno())) == identity._stamp
        # On unsupported filesystems compare the actual bytes across preparation.
        return source_identity(path, identity._directory).sha256 == identity.sha256
    except OSError:
        return False


def verified_digest(path) -> str:
    """Preserve byte hashing for paths outside the Studio's registered datasets."""
    directory = registered_cache_dir(path)
    if directory is None:
        return runtime.digest(Path(path))
    return source_identity(path, directory).sha256
