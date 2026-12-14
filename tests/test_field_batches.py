"""A long recording and a folder must not become independent model fits."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from validation_studio import field_batches, field_engine, field_jobs
from validation_studio.runtime import write_json


def recording(n=2200, animal="A", session="collar"):
    t = np.arange(n)
    return pd.DataFrame(dict(animal_id=animal, session=session, timestamp=pd.date_range(
        "2026-02-02 00:00:00.010", periods=n, freq="96ms"), label=np.where((t//150) % 2, "Still", "Active"),
        acc_x=np.sin(t/5), acc_y=np.cos(t/7), acc_z=np.sin(t/35)+1, vedba=np.abs(np.sin(t/2))))


def split(frame, cut=533, *, same_file=True):
    for i, (a,b) in enumerate(((0,cut), (cut,len(frame))), 1):
        part = frame.iloc[a:b].copy()
        part["session"] = f"{i}/collar-1"
        part.attrs["source"] = dict(name="data.csv", source_start=a, source_rows=b-a,
            sha256="abc", group_id="abc" if same_file else str(i), full_part=True,
            part_index=i, part_count=2)
        yield part


def streamed(tmp_path, frames, mode="inference", **kwargs):
    tmp_path.mkdir(exist_ok=True)
    stream = field_batches.sections(frames, lambda _: None)
    return field_engine.run_field(stream, tmp_path/"outputs", job=tmp_path,
        mode=mode, model_dir="posture-no-mag-6" if mode=="inference" else None,
        rounds=4, device="cpu", log=lambda _: None, **kwargs)


@pytest.mark.parametrize("same_file", [True, False])
def test_internal_context_overlaps_emit_no_extra_targets_or_bouts(tmp_path, monkeypatch, same_file):
    frame = recording()
    # A stationary, nearly sinusoidal signal can hide a spectral phase
    # shift when a new batch starts off the session's 100 ms FFT grid.
    frame[["acc_x", "acc_y", "acc_z"]] += np.random.default_rng(42).normal(0, .12, (len(frame), 3))
    full = streamed(tmp_path/"full", [frame], threshold=1)
    monkeypatch.setattr(field_batches, "BATCH_ROWS", 370)
    chunked = streamed(tmp_path/"split", split(frame,same_file=same_file), threshold=1)
    assert chunked["batches"] >= 4
    assert full["rows"] == chunked["rows"] == len(frame)
    assert chunked["bout_count"] == (1 if same_file else 2)
    out = tmp_path/"split"/"outputs"
    assert pd.read_csv(out/"time_budgets.csv").seconds.sum() == chunked["windows"]
    assert pd.read_csv(out/"bouts.csv").seconds.sum() == chunked["windows"]
    assert len(pd.read_csv(out/"features.csv.gz")) == chunked["windows"]
    if same_file:
        assert chunked["windows"] == full["windows"] == 211
        original = pd.read_csv(tmp_path/"full"/"outputs"/"predictions.csv")
        current = pd.read_csv(out/"predictions.csv")
        assert current.start.equals(original.start)
        assert current.end.equals(original.end)
        np.testing.assert_allclose(current.filter(regex="^probability_"), original.filter(regex="^probability_"),
                                   atol=1e-6)
        spectral = "periodicity_strength|dominant_frequency"
        expected = pd.read_csv(tmp_path/"full"/"outputs"/"features.csv.gz").filter(regex=spectral)
        actual = pd.read_csv(out/"features.csv.gz").filter(regex=spectral)
        assert expected.shape == (211, 4)
        np.testing.assert_allclose(actual, expected, atol=1e-8, equal_nan=True)
        assert chunked["bouts"][0]["confidence"] == pytest.approx(full["bouts"][0]["confidence"])
        assert json.loads((out/"trace.json").read_text())["seconds"] > 210
    else:
        assert len(chunked["sessions"]) == 2
        offsets = json.loads((tmp_path/"split"/"offsets.json").read_text())
        with (tmp_path/"split"/"sessions.jsonl").open("rb") as f:
            for i, offset in enumerate(offsets):
                f.seek(offset)
                view = json.loads(f.readline())
                assert view["windows"] == chunked["sessions"][i]["windows"]
                assert view["trace"]["session"] == f"{i+1}/collar-1"


def test_one_joint_training_fold_per_animal_regardless_of_batches(tmp_path, monkeypatch):
    frames = [recording(1330, animal, f"{i}/logger") for i, animal in enumerate("ABCA",1)]
    unlabelled = recording(1000, "D").assign(label="")
    full = streamed(tmp_path/"full", frames, "training")
    monkeypatch.setattr(field_batches, "BATCH_ROWS", 400)
    combined = streamed(tmp_path/"split", [*frames, unlabelled], "training")
    assert combined["batches"] > 4
    assert combined["windows"] == full["windows"]
    assert combined["metrics"]["folds"] == full["metrics"]["folds"]
    assert combined["skipped"] and "eligible" in combined["skipped"][0]["reason"]
    assert len(combined["metrics"]["folds"]) == 3
    assert [e["bouts"] for e in combined["metrics"]["per_class"]] == [
        e["bouts"] for e in full["metrics"]["per_class"]]
    out = tmp_path/"split"/"outputs"
    assert (out/"skipped.csv").exists()
    assert pd.read_csv(out/"predictions.csv").shape[0] == full["windows"]
    assert len(field_engine._load(out)["classes"]) == 2
    monkeypatch.setattr(field_batches, "MAX_TRAIN_WINDOWS", 10)
    with pytest.raises(ValueError, match="labelled seconds"):
        streamed(tmp_path/"limit", frames, "training")


def test_many_ranges_accepted_with_overlap_and_storage_guards(tmp_path):
    key = "a"*32
    (tmp_path/key).mkdir()
    write_json(tmp_path/key/"source.json", dict(name="a", sha256="a", source_rows=100_000,
                                              rows=100_000, source_start=0))
    ranges = [dict(source=key, first=1+10*i, last=10*(i+1)) for i in range(250)]
    assert len(field_jobs.selections(tmp_path,ranges)) == 250
    with pytest.raises(ValueError, match="overlap"):
        field_jobs.selections(tmp_path,[*ranges,ranges[-1]])
    with pytest.raises(ValueError, match="recording ranges"):
        field_jobs.selections(tmp_path,ranges*10)


def test_inference_above_50m_rows_still_requires_disk_and_part_memory(tmp_path, monkeypatch):
    # Exercise actual preflight counts without materialising a multi-GB recording.
    ranges = []
    for i in range(51):
        key = f"{i:032x}"
        (tmp_path / key).mkdir()
        write_json(tmp_path / key / "source.json", dict(name="long.csv", sha256="a",
            source_rows=1_000_000, rows=1_000_000, source_start=i*1_000_000))
        ranges.append(dict(source=key, first=1))
    disk = SimpleNamespace(free=20 * 1024**3)
    memory = SimpleNamespace(available=4 * 1024**3)
    monkeypatch.setattr(field_jobs.shutil, "disk_usage", lambda folder: disk)
    monkeypatch.setattr(field_jobs.psutil, "virtual_memory", lambda: memory)
    assert len(field_jobs.selections(tmp_path, ranges, inference=True)) == 51
    with pytest.raises(ValueError, match="prepared samples"):
        field_jobs.selections(tmp_path, ranges)
    with pytest.raises(ValueError, match="overlap"):
        field_jobs.selections(tmp_path, [*ranges, ranges[-1]], inference=True)
    memory.available = 1024**3
    with pytest.raises(ValueError, match="RAM"):
        field_jobs.selections(tmp_path, ranges, inference=True)
    disk.free = 1024**3
    with pytest.raises(ValueError, match="disk"):
        field_jobs.selections(tmp_path, ranges, inference=True)


def test_cuda_profile_can_probe_without_nvidia_smi(monkeypatch, tmp_path):
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cuda")

    def unavailable(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(field_engine.subprocess, "run", unavailable)
    monkeypatch.setattr(field_engine, "_probe", lambda device: 11.)
    assert field_engine.hardware(probe=True)["cuda_ready"]
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cpu")
    monkeypatch.setattr(field_engine, "hardware", lambda **k: pytest.fail("Unexpected CUDA probe"))
    result = field_engine.run_field(recording(100), tmp_path/"outputs", device="auto", model_dir="posture-no-mag-6")
    assert result["device"] == "cpu"


def test_cpu_profile_benchmark_keeps_launcher_reason_and_skips_cuda(monkeypatch):
    monkeypatch.setenv("DEER_STUDIO_PROFILE", "cpu")
    monkeypatch.setenv("DEER_STUDIO_SETUP_DETAIL", "Driver unavailable at startup.")
    monkeypatch.setattr(field_engine.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="NVIDIA V100"))
    calls = []
    monkeypatch.setattr(field_engine, "_probe", lambda device: calls.append(device) or 8.2)
    report = field_engine.hardware(probe=True)
    assert calls == ["cpu"]
    assert report["benchmark_ms"] == {"cpu": 8.2, "cuda": None}
    assert report["setup"] == "Driver unavailable at startup."
    assert report["cuda_ready"] is False and "built without CUDA" not in report["detail"]
