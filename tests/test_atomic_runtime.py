"""Exercise Windows publication failures without requiring a Windows host."""
import errno
import json
from pathlib import Path

import pytest

from validation_studio import runtime


def windows_error(code, source, destination):
    error = PermissionError(errno.EACCES, "Access denied", str(source), None, str(destination))
    # winerror is supplied by Windows; attach it for deterministic Linux tests.
    error.winerror = code
    return error


@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_transient_windows_lock_retries_same_closed_temporary_file(tmp_path, monkeypatch, winerror):
    path = tmp_path / "status.json"
    path.write_text('{"status":"previous"}', encoding="utf-8")
    replace = runtime.os.replace
    fdopen = runtime.os.fdopen
    attempts, sleeps, streams = [], [], []

    def tracked_fdopen(*args, **kwargs):
        stream = fdopen(*args, **kwargs)
        streams.append(stream)
        return stream

    def temporarily_locked(source, target):
        assert all(stream.closed for stream in streams)
        assert json.loads(Path(source).read_text(encoding="utf-8")) == {"status": "completed"}
        assert json.loads(path.read_text(encoding="utf-8")) == {"status": "previous"}
        attempts.append(str(source))
        if len(attempts) < 3:
            raise windows_error(winerror, source, target)
        return replace(source, target)

    monkeypatch.setattr(runtime.os, "fdopen", tracked_fdopen)
    monkeypatch.setattr(runtime.os, "replace", temporarily_locked)
    monkeypatch.setattr(runtime.time, "sleep", sleeps.append)
    runtime.write_json(path, {"status": "completed"})

    assert len(attempts) == 3
    assert len(set(attempts)) == 1
    assert sleeps == list(runtime._WINDOWS_REPLACE_DELAYS[:2])
    assert runtime.read_json(path) == {"status": "completed"}
    assert not list(tmp_path.glob(".pending-*"))


def test_permanent_windows_denial_is_bounded_preserves_old_json_and_error(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    previous = b'{"status":"paused","completed":7}'
    path.write_bytes(previous)
    attempts, sleeps, errors = [], [], []

    def denied(source, target):
        attempts.append(str(source))
        error = windows_error(5, source, target)
        errors.append(error)
        raise error

    monkeypatch.setattr(runtime.os, "replace", denied)
    monkeypatch.setattr(runtime.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError, match="remained blocked after 8 attempts") as raised:
        runtime.write_json(path, {"status": "completed"})

    assert raised.value is errors[-1]
    assert raised.value.winerror == 5
    assert raised.value.errno == errno.EACCES
    assert raised.value.filename == attempts[-1]
    assert raised.value.filename2 == str(path)
    assert len(attempts) == len(runtime._WINDOWS_REPLACE_DELAYS) + 1
    assert sleeps == list(runtime._WINDOWS_REPLACE_DELAYS)
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".pending-*"))


@pytest.mark.parametrize("code", [None, 3, 112])
def test_posix_permission_and_unrelated_windows_errors_are_not_retried(tmp_path, monkeypatch, code):
    path = tmp_path / "status.json"
    previous = b'{"status":"previous"}'
    path.write_bytes(previous)
    attempts, sleeps = [], []
    failure = PermissionError(errno.EACCES, "Not a transient sharing error", str(path))
    if code is not None:
        failure.winerror = code

    def denied(*args):
        attempts.append(args)
        raise failure

    monkeypatch.setattr(runtime.os, "replace", denied)
    monkeypatch.setattr(runtime.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError) as raised:
        runtime.write_json(path, {"status": "completed"})

    assert raised.value is failure
    assert len(attempts) == 1
    assert sleeps == []
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".pending-*"))


def test_serialization_failure_removes_temporary_without_touching_destination(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    previous = b'{"status":"previous"}'
    path.write_bytes(previous)
    attempts = []
    monkeypatch.setattr(runtime.os, "replace", lambda *args: attempts.append(args))
    with pytest.raises(ValueError, match="Out of range float values"):
        runtime.write_json(path, {"invalid": float("nan")})
    assert attempts == []
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".pending-*"))


def test_cleanup_failure_does_not_mask_original_publication_error(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    previous = b'{"status":"previous"}'
    path.write_bytes(previous)
    failure = OSError(errno.EIO, "Original publication failure")

    def failed_replace(*args):
        raise failure

    def failed_cleanup(*args):
        raise PermissionError(errno.EACCES, "Temporary file still locked")

    with monkeypatch.context() as patch:
        patch.setattr(runtime.os, "replace", failed_replace)
        patch.setattr(runtime.os, "unlink", failed_cleanup)
        with pytest.raises(OSError) as raised:
            runtime.write_json(path, {"status": "completed"})

    assert raised.value is failure
    assert path.read_bytes() == previous
    pending = list(tmp_path.glob(".pending-*"))
    assert len(pending) == 1
    if hasattr(failure, "__notes__"):
        assert "Could not remove temporary file" in failure.__notes__[0]
    pending[0].unlink()


def test_successful_publication_supports_new_nested_path_and_unicode(tmp_path):
    path = tmp_path / "new" / "status.json"
    payload = {"status": "completed", "message": "Prüfung dokončena", "count": 8}
    runtime.write_json(path, payload)
    assert runtime.read_json(path) == payload
    assert not list(path.parent.glob(".pending-*"))
