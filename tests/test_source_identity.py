import hashlib
import json
import os
import time

import pytest

from validation_studio import source_identity as sid


@pytest.fixture
def registered(tmp_path):
    path = tmp_path / "datasets" / ("1" * 32) / "input.csv"
    path.parent.mkdir(parents=True)
    (path.parent / "dataset.json").write_text('{"sha256": "untrusted"}', encoding="utf-8")
    path.write_bytes(b"x\n1\n")
    return path


@pytest.fixture
def supported(monkeypatch, registered):
    # Exercise the native stamps, including NTFS ChangeTime on Windows CI.
    with registered.open("rb") as source:
        if sid._stamp(source, registered, os.fstat(source.fileno())) is None:
            pytest.skip("This filesystem uses full content hashes instead of change metadata")
    # Test files are newly created. Advance the eligibility clock without a sleep.
    now = sid.time.time_ns()
    monkeypatch.setattr(sid.time, "time_ns", lambda: now + 100_000_000_000)


def test_registered_content_hash_reused_and_detects_equal_size_mtime_edit(registered, supported, monkeypatch):
    observed = []
    hash_stream = sid._hash_stream
    def count(source):
        observed.append(1)
        return hash_stream(source)
    monkeypatch.setattr(sid, "_hash_stream", count)
    cache = sid.registered_cache_dir(registered)
    first = sid.source_identity(registered, cache)
    assert first.sha256 == hashlib.sha256(b"x\n1\n").hexdigest()
    assert first.size_bytes == 4 and sid.source_unchanged(registered, first)
    assert sid.verified_digest(registered) == first.sha256 and len(observed) == 1

    times = registered.stat()
    time.sleep(.025)  # Cross a Windows filesystem clock tick.
    registered.write_bytes(b"x\n2\n")
    os.utime(registered, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert not sid.source_unchanged(registered, first)
    assert sid.verified_digest(registered) == hashlib.sha256(b"x\n2\n").hexdigest()
    assert len(observed) == 2


def test_new_inode_and_corrupt_record_revalidated(registered, supported):
    directory = sid.registered_cache_dir(registered)
    first = sid.source_identity(registered, directory)
    record = directory / "source-identity.json"
    metadata = json.loads(record.read_text(encoding="utf-8"))
    metadata["sha256"] = "a" * 64
    record.write_text(json.dumps(metadata), encoding="utf-8")
    assert sid.source_identity(registered, directory) == first
    replacement = registered.with_suffix(".tmp")
    replacement.write_bytes(b"y\n1\n")
    replacement.replace(registered)
    assert not sid.source_unchanged(registered, first)
    assert sid.verified_digest(registered) == hashlib.sha256(b"y\n1\n").hexdigest()


def test_weak_filesystem_or_recent_change_rechecks_bytes(registered, monkeypatch):
    directory = sid.registered_cache_dir(registered)
    for fake_change in (None, sid.time.time_ns() + 10_000_000_000):
        def stamp(source, path, info):
            return None if fake_change is None else ("test", *sid._metadata(info), fake_change)
        monkeypatch.setattr(sid, "_stamp", stamp)
        original = sid.source_identity(registered, directory)
        assert original._stamp is None
        assert sid.source_unchanged(registered, original)
        registered.write_bytes(b"z\n0\n")
        assert not sid.source_unchanged(registered, original)
        assert not (directory / "source-identity.json").exists()
        registered.write_bytes(b"x\n1\n")


def test_does_not_publish_digest_if_edited_during_hash(registered, monkeypatch):
    directory = sid.registered_cache_dir(registered)
    def mutating(source):
        digest = hashlib.sha256(source.read()).hexdigest()
        with registered.open("ab") as edit:
            edit.write(b"more\n")
        return digest
    monkeypatch.setattr(sid, "_hash_stream", mutating)
    with pytest.raises(OSError, match="changed"):
        sid.source_identity(registered, directory)
    assert not (directory / "source-identity.json").exists()


def test_unregistered_file_uses_normal_hash_without_creating_state(registered):
    (registered.parent / "dataset.json").unlink()
    assert sid.registered_cache_dir(registered) is None
    assert sid.verified_digest(registered) == hashlib.sha256(registered.read_bytes()).hexdigest()
    assert not (registered.parent / ".prepared-cache").exists()

def test_change_after_reading_memoized_digest_is_caught(registered, supported, monkeypatch):
    directory = sid.registered_cache_dir(registered)
    sid.source_identity(registered, directory)
    read_identity = sid._read_identity

    def mutate(record, stamp):
        sha = read_identity(record, stamp)
        assert sha is not None
        with registered.open("ab") as edit:
            edit.write(b"more\n")
        return sha

    monkeypatch.setattr(sid, "_read_identity", mutate)
    with pytest.raises(OSError, match="changed"):
        sid.source_identity(registered, directory)


def test_ntfs_open_handle_identity_with_empty_python_file_ids(registered, monkeypatch):
    import ctypes
    import stat
    import sys
    from types import SimpleNamespace

    class LocalNtfs:
        volume = 47
        inode = 178
        change = 133950197455700000

        def GetDriveTypeW(self, drive):
            return 3

        def GetVolumeInformationByHandleW(self, handle, label, n, serial, maximum, flags, fs, length):
            assert handle.value == 123
            fs.value = "NTFS"
            return 1

        def GetFileInformationByHandleEx(self, handle, kind, pointer, size):
            if kind == 18:  # FileIdInfo
                pointer._obj.volume_serial = self.volume
                pointer._obj.file_id[0] = self.inode
            else:
                assert kind == 0  # FileBasicInfo
                pointer._obj.write = 133950197455600000
                pointer._obj.change = self.change
            return 1

    kernel = LocalNtfs()
    monkeypatch.setattr(sid, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: 123))
    info = SimpleNamespace(st_mode=stat.S_IFREG, st_size=4, st_dev=0, st_ino=0)
    with registered.open("rb") as source:
        first = sid._stamp(source, registered, info)
        assert first[:4] == ("ntfs", 47, "b2" + "00" * 15, 4)
        kernel.change += 1
        assert sid._stamp(source, registered, info) != first
        kernel.change -= 1
        kernel.inode += 1
        assert sid._stamp(source, registered, info) != first
        kernel.inode = 0
        assert sid._stamp(source, registered, info) is None
