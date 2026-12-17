"""Import provenance, supplied VeDBA and the exact inference interval."""
import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd
import pytest

from validation_studio import field_activity, field_batches, field_engine, recordings

SAMPLE = Path(__file__).resolve().parents[1] / "example_data/revision-dataset/032_DT1_3.txt"


def test_header_preview_and_validated_audit_match_actual_ddmt_fields():
    preview = recordings.preview_mapping(SAMPLE, paper_codes=True)
    assert preview["separator"] == "\t" and preview["has_header"]
    assert preview["fields"]["vedba"] == 12 and preview["ddmt_available"] is None
    data, audit = recordings.load_recording(SAMPLE, paper_codes=True, stop_row=200)
    assert audit["ddmt_available"] and audit["column_mapping"] == preview["column_mapping"]
    fields = {e["target"]: e for e in audit["column_mapping"]}
    assert fields["animal_id"]["source"] == fields["session"]["source"] == "Filename"
    assert fields["vedba_ddmt"]["index"] == 13
    assert fields["vedba"]["index"] is None
    assert fields["label"]["source"] == "Marked event"
    assert fields["acc_x"]["unit"] == "g" and fields["mag_x"]["unit"] == "gauss"
    assert [c["index"] for c in audit["ignored_columns"]] == [10, 11, 12, 14, 15, 16, 17]
    assert data.vedba_ddmt.iat[0] == .052490
    assert data.vedba.iat[0] != data.vedba_ddmt.iat[0]
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("label", ["Walk", ""])
def test_final_mapping_records_precedence_and_ignored_channels(tmp_path, label):
    path = tmp_path / "aliases.tsv"
    path.write_text("Timestamp\tDate\tTime\tAcc X\tAy\tAz\tMx\tMy\tMz\tBehavior\tMarked event\tVeDBA (g)\tVeDBA smoothed\n"
                    + "".join(f"2026-01-01 10:00:00.{i}00\tignored\tignored\t0\t1\t2\t0\t0\t0\t{label}\t2\t0,5\t20\n"
                              for i in range(10)))
    data, audit = recordings.load_recording(path)
    mapped = {item["source"]: item["target"] for item in audit["column_mapping"]}
    ignored = {item["source"] for item in audit["ignored_columns"]}
    assert mapped["Behavior" if label else "Marked event"] == "label"
    assert ("Marked event" if label else "Behavior") in ignored
    assert {"Date", "Time", "Mx", "My", "Mz", "VeDBA smoothed"} <= ignored
    assert set(data.label) == {label or "2"}
    assert data.vedba_ddmt.eq(.5).all() and not audit["has_mag"]


def test_headerless_and_binary_describe_only_active_channels(tmp_path):
    col = tmp_path / "sample.col"
    col.write_text("0\t0\t1\n" * 10)
    preview = recordings.preview_mapping(col)
    assert not preview["has_header"] and preview["fields"]["acc_x"] == 0
    assert any(c["target"] == "timestamp" and c["source"] == "Source Hz" for c in preview["column_mapping"])
    binary = tmp_path / "sample.bin"
    binary.write_bytes(struct.pack("<ii", 20, 10) + np.zeros((20, 10), dtype="<f4").tobytes())
    _, audit = recordings.load_recording(binary, 10)
    mapped = {e["target"]: e["source"] for e in audit["column_mapping"]}
    assert mapped["acc_x"] == "Float32 channel 1"
    assert "mag_x" not in mapped and not audit["ddmt_available"]
    assert any(c["source"] == "Float32 channel 4" for c in audit["ignored_columns"])


@pytest.mark.parametrize("bad", ["", "-1.0", "inf", "missing"])
def test_bad_optional_ddmt_does_not_break_calculated_mode(tmp_path, bad):
    path = tmp_path / "partial.csv"
    path.write_text("Ax,Ay,Az,VeDBA\n" + "0,1,0,0.7\n" * 10 + f"0,1,0,{bad}\n")
    data, audit = recordings.load_recording(path, rate_hz=10)
    assert audit["supplied_vedba"] and not audit["ddmt_available"]
    assert "vedba_ddmt" not in data and np.isfinite(data.vedba).all()
    assert any("row 11" in w for w in audit["warnings"])
    with pytest.raises(ValueError, match="Missing supplied DDMT"):
        field_engine.run_field(data, tmp_path / "fail", model_dir="posture-no-mag-6",
                               device="cpu", vedba_source="ddmt")
    _, subset = recordings.load_recording(path, rate_hz=10, stop_row=10)
    assert subset["ddmt_available"]


def test_resampled_ddmt_keeps_boundaries_and_index_uses_original_clock(tmp_path):
    path = tmp_path / "different-rates.csv"
    chunks = []
    for minute, step, value in [(0, 50, .2), (1, 200, .9)]:
        chunks.append(pd.DataFrame(dict(Animal_ID="A", Session=str(minute), Ax=0., Ay=1., Az=0.,
            Timestamp=pd.date_range(f"2026-01-01 12:0{minute}", periods=51, freq=f"{step}ms"), VeDBA=value)))
    source = pd.concat(chunks, ignore_index=True)
    source.to_csv(path, index=False)
    captured = []
    data, audit = recordings.load_recording(path, clock_sink=lambda t, b: captured.append((t, b)))
    assert audit["ddmt_available"] and audit["resampled_sessions"] == 2
    times, boundaries = captured[0]
    np.testing.assert_array_equal(times, source.Timestamp.astype("int64"))
    np.testing.assert_array_equal(boundaries, [0, 51, 102])
    assert len(data) == 26 + 101
    np.testing.assert_allclose(data.vedba_ddmt[:26], .2)
    np.testing.assert_allclose(data.vedba_ddmt[26:], .9)


def test_streamed_inference_uses_chosen_vedba_in_trace_local_and_context_features(tmp_path):
    frame, _ = recordings.load_recording(SAMPLE, paper_codes=True)
    original = frame.vedba.copy()
    features = {}
    for choice in ("calculated", "ddmt"):
        job = tmp_path / choice
        job.mkdir()
        out = job / "outputs"
        stream = field_batches.sections([frame], lambda _: None, live=True)
        opts = {} if choice == "calculated" else dict(vedba_source=choice)
        result = field_engine.run_field(stream, out, job=job, device="cpu", model_dir="motion-6", **opts)
        assert result["windows"] == 4749 and result["batches"] > 1 and result["vedba_source"] == choice
        if choice == "calculated":
            assert result["bout_count"] == 287
        supplied = choice == "ddmt"
        trace = field_activity.detail(job, 0, stop=1)["trace"]["samples"]
        selected = frame.vedba_ddmt if supplied else frame.vedba
        np.testing.assert_allclose(np.array(trace)[:, 3], selected[:10], atol=1e-6)
        analysis = json.loads((out / "analysis.json").read_text())
        assert analysis["diagnostics"]["supplied_vedba_used"] == supplied
        assert analysis["diagnostics"]["vedba_computed"] != supplied
        definitions = pd.read_csv(out / "feature_definitions.csv")
        vedba = definitions[definitions.family == "VeDBA"]
        assert bool(vedba.derivation.str.contains("DDMT").all()) == supplied
        features[choice] = pd.read_csv(out / "features.csv.gz")
        assert features[choice].vedba__mean.iat[0] == pytest.approx(selected[:10].mean())
    ddmt, calculated = features["ddmt"], features["calculated"]
    # A centred 3 s window at the first target has 2 s of actual coverage.
    dt = (frame.timestamp - frame.timestamp.iat[0]).dt.total_seconds().to_numpy()
    widths = np.diff(np.minimum(dt, 2.))
    expected = np.average(frame.vedba_ddmt.to_numpy()[:-1], weights=widths)
    assert ddmt["ctx_3s__vedba_mean"].iat[0] == pytest.approx(expected)
    assert not ddmt["ctx_3s__vedba_mean"].equals(calculated["ctx_3s__vedba_mean"])
    other = [c for c in ddmt if "vedba" not in c]
    pd.testing.assert_frame_equal(ddmt[other], calculated[other])
    pd.testing.assert_series_equal(frame.vedba, original)


def test_interval_only_emits_whole_targets_and_persists_choice(tmp_path):
    frame, _ = recordings.load_recording(SAMPLE, stop_row=110)
    t0 = int(frame.timestamp.iat[0].value // 1_000_000)
    interval = {"start": t0 + 1, "stop": t0 + 5999}
    out = tmp_path / "interval"
    result = field_engine.run_field(frame, out, device="cpu", model_dir="motion-6",
                                    vedba_source="ddmt", interval=interval)
    assert result["interval"] == interval and result["windows"] == 4
    for file in ("features.csv.gz", "bouts.csv", "predictions.csv"):
        table = pd.read_csv(out / file)
        assert pd.Timestamp(table.start.iat[0]).value == (t0 + 1000) * 1_000_000
        assert pd.Timestamp(table.end.iat[-1]).value == (t0 + 5000) * 1_000_000
    with pytest.raises(ValueError, match="interval"):
        field_engine.run_field(frame, tmp_path / "bad", interval={"start": 2, "stop": 1})
    with pytest.raises(ValueError, match="training"):
        field_engine.run_field(frame, tmp_path / "training", mode="training", vedba_source="ddmt")
