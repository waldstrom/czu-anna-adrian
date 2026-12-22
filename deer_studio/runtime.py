"""Small, dependency-free persistence helpers shared by server and workers."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time


# Windows readers, virus scanners and network shares can briefly hold a file
# without FILE_SHARE_DELETE. Keep the old document intact while retrying the
# same atomic replacement. The sleeps total 2.575 seconds; permanent permission
# errors still fail visibly instead of silently discarding a status/checkpoint.
_WINDOWS_REPLACE_DELAYS = (.025, .05, .1, .2, .4, .8, 1.)
_WINDOWS_REPLACE_ERRORS = {5, 32, 33}  # access denied, sharing, lock violation


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _replace_with_retry(temporary: str, path: Path) -> None:
    """Retry only Windows errors that may represent a short-lived file lock."""
    for attempt in range(len(_WINDOWS_REPLACE_DELAYS) + 1):
        try:
            os.replace(temporary, path)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in _WINDOWS_REPLACE_ERRORS:
                raise
            if attempt == len(_WINDOWS_REPLACE_DELAYS):
                # Retain the exception type, errno, winerror and source/target
                # paths. strerror also reaches callers which only display str.
                exc.strerror = (
                    f"{exc.strerror or 'Windows denied file replacement'}. "
                    f"Atomic update of {path} remained blocked after {attempt + 1} attempts. "
                    "Check for another process holding the file and the folder or network-share permissions. "
                    "The existing destination was not removed."
                )
                raise
            time.sleep(_WINDOWS_REPLACE_DELAYS[attempt])


def write_json(path: Path, value) -> None:
    """Atomically publish JSON, tolerating brief Windows replacement locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj))
            stream.write("\n")
        # The temporary stream must be closed before Windows can rename it.
        _replace_with_retry(temporary, path)
    finally:
        original_error = sys.exc_info()[1]
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass  # Successful replacement already consumed the temporary file.
        except OSError as cleanup_error:
            if original_error is None:
                raise
            # A second filesystem error must not hide the publication failure.
            # In this case only the hidden temporary file can remain behind.
            if hasattr(original_error, "add_note"):
                original_error.add_note(f"Could not remove temporary file {temporary}: {cleanup_error}")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def visible_artifact(path: Path, root: Path) -> bool:
    """Do not expose transactional report workspaces or half-written files."""
    return path.is_file() and all(not part.startswith(".") for part in path.relative_to(root).parts)


@contextmanager
def workspace_lock(out):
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
            raise ValueError("Another Deer Studio process is using this output directory. Wait for it to finish before resuming.") from exc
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
