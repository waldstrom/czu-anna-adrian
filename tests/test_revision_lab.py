"""Fixed exploratory design, recoverable queue, and matched scientific evidence."""
from copy import deepcopy
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from validation_studio import engine, revision_data, revision_lab as lab
from validation_studio.features import extract_features
from validation_studio.metrics import evaluate
from validation_studio.runtime import digest, read_json, write_json


@pytest.fixture
def revised_source(tmp_path):
    labels = ["0", *sorted(lab.STUDY_CLASSES), "0"]
    start = pd.Timestamp("2024-08-13T12:00:00.123Z")
    rows = []
    for animal in range(1, 8):
        for index in range(len(labels) * 10):
            rows.append({"Animal_ID": f"DT{animal}", "Recording_ID": f"file_DT{animal}",
                "Timestamp": (start + pd.Timedelta(index * 100, unit="ms")).isoformat(),
                "Category": labels[index // 10], "Acc_x": .1 + np.sin(index / 5),
                "Acc_y": .2 + np.cos(index / 9), "Acc_z": 1., "Mag_x": 20.,
                "Mag_y": 30. + np.sin(index / 11), "Mag_z": 40.})
    source = tmp_path / "continuous.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    config = {"columns": {"animal_id": "Animal_ID", "session": "Recording_ID", "timestamp": "Timestamp",
        "label": "Category", "acc_x": "Acc_x", "acc_y": "Acc_y", "acc_z": "Acc_z",
        "mag_x": "Mag_x", "mag_y": "Mag_y", "mag_z": "Mag_z"}, "timestamp_format": "ISO8601",
        "timestamp_policy": "exact_elapsed", "unlabelled_policy": "context_only", "input_stage": "raw"}
    dataset = {"id": "synthetic-revision", "filename": source.name, "sha256": digest(source),
               "demo": True, "profile": {"recognized": True, "config": config}}
    return source, dataset


@pytest.fixture
def queue(revised_source, tmp_path, monkeypatch):
    source, dataset = revised_source
    plan = lab.build_plan(source, dataset)
    directory = tmp_path / "next-run"
    lab.initialize_run(directory, source, dataset, plan)
    frame, audit = engine._prepare(source, plan["config"])
    assert audit["ok"]
    centers = extract_features(frame, plan["config"])
    folds = [engine._fold_summary(fold, plan["config"]) for fold in engine._folds(frame, plan["config"])]
    calls, publications, plots, resumes = [], [], [], []

    def fit(path, config, out, progress=None, resume=False, **kwargs):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        calls.append(out.name)
        resumes.append((out.name, resume))
        if progress:
            progress({"stage": "features", "message": "Synthetic fold 1", "completed": 0, "total": 7})
        prediction = centers.meta.copy()
        prediction["model"] = "xgboost"
        prediction["fold"] = prediction["animal_id"].str[2:].astype(int)
        prediction["prediction"] = prediction["label"].replace({"Running": "Trotting", "Trotting": "Running", "Vigilance": "Resting"})
        if config.get("label_pooling") == "locomotion":
            prediction[["label", "prediction"]] = prediction[["label", "prediction"]].replace(
                {"Running": "Fast locomotion", "Trotting": "Fast locomotion"})
        prediction.to_csv(out / "predictions_oof.csv", index=False)
        (out / "importance_raw.csv").write_text(
            "model,fold,scope,family,class,repeat,support,recall_drop,f1_drop,macro_f1_drop\n"
            "xgboost,1,sensor_family,acceleration,Running,1,1,0.1,0.1,0.1\n", encoding="utf-8")
        labels = sorted(prediction["label"].unique())
        pooled = evaluate(prediction["label"], prediction["prediction"], None, labels)
        animals = [{"animal_id": animal, **evaluate(rows["label"], rows["prediction"], None, labels)}
                   for animal, rows in prediction.groupby("animal_id")]
        result = {"status": "completed", "summary": {"outer_folds": 7, "input_sha256": digest(path)},
            "folds": deepcopy(folds), "partition_isolation": {"new_processing_checks_passed": True},
            "metrics": {"xgboost": {"pooled": pooled, "per_animal": animals}},
            "artifacts": [{"filename": name, "sha256": digest(out / name)}
                          for name in ("predictions_oof.csv", "importance_raw.csv")]}
        write_json(out / "report.json", result)
        return result

    def publish(result, config, out, *args):
        out = Path(out)
        publications.append(out.name)
        write_json(out / "report.json", {**result, "rendered": True})
        (out / "publication.html").write_text("<h1>Synthetic demonstration</h1>", encoding="utf-8")
        return {**result, "publication": {"report_html": "publication.html"}}

    def plot(path, out, **kwargs):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        plots.append(out.parent.name)
        for extension in ("pdf", "svg"):
            (out / ("importance." + extension)).write_text("Synthetic figure fixture", encoding="utf-8")
        return {"status": "generated", "figures": [{"title": "Signed held-out importance",
            "files": {extension: "importance." + extension for extension in ("pdf", "svg")}}]}

    monkeypatch.setattr(engine, "run_validation", fit)
    monkeypatch.setattr("validation_studio.worker.publish_single", publish)
    monkeypatch.setattr("validation_studio.context_figures.plot_importance_from_csv", plot)
    return {"directory": directory, "source": source, "dataset": dataset, "plan": plan,
            "calls": calls, "publications": publications, "plots": plots, "resumes": resumes,
            "fit": fit, "publish": publish, "plot": plot}


def test_fixed_plan_has_seven_matched_24_trial_experiments(revised_source):
    source, dataset = revised_source
    plan = lab.build_plan(source, dataset, parent_run_id="finished-original")
    assert [stage["id"] for stage in plan["stages"]] == ["local", "context", "motion", "weighted", "rare-phase", "pooled", "raw-motion"]
    assert [stage["features"] for stage in plan["stages"]] == [49, 104, 140, 140, 140, 140, 140]
    assert [stage["classes"] for stage in plan["stages"]] == [7, 7, 7, 7, 7, 6, 7]
    assert plan["workload"]["model_fits"] == 3577
    assert plan["workload"]["trials"] == 24
    assert plan["parent_run_id"] == "finished-original"
    assert set(plan["audit_summary"]["modelled_classes"]) == lab.STUDY_CLASSES
    assert plan["audit_summary"]["unlabelled_context_rows"] == 140
    for stage in plan["stages"]:
        config = stage["config"]
        assert config["models"] == ["xgboost"]
        assert config["tuning"]["trials"] == 24 and config["tuning"]["search_space"] == "expanded"
        assert config["features"]["window_seconds"] == config["features"]["stride_seconds"] == 1
        assert config["validation"]["strategy"] == "leave_one_animal_out"
        assert config["validation"]["inner_splits"] == 3
        assert config["unlabelled_policy"] == "context_only" and config["other_policy"] == "exclude"
        assert config["importance"]["enabled"] and config["importance"]["detail"] == "multiscale"
        assert not config["deployment"]["fit_final"]
    assert [s["config"]["training"]["class_weight"] for s in plan["stages"]] == ["off"] * 3 + ["mild"] * 3 + ["off"]
    assert [s["config"]["training"]["rare_phase_augmentation"] for s in plan["stages"]] == [False] * 4 + [True] * 2 + [False]
    assert [s["config"]["features"]["motion_source"] for s in plan["stages"]] == ["filtered"] * 6 + ["raw"]
    motion = deepcopy(plan["stages"][2]["config"])
    motion["features"]["motion_source"] = "raw"
    assert motion == plan["stages"][-1]["config"]
    assert lab.COMPARISONS[-1] == ("raw-motion", "motion")


@pytest.mark.parametrize("override", [{"timestamp_policy": "exact"}, {"timestamp_policy": "uniform_within_second"}, {"unlabelled_policy": "legacy"}])
def test_next_tests_refuse_legacy_or_annotation_truncated_profiles(revised_source, override):
    source, dataset = revised_source
    dataset["profile"]["config"].update(override)
    with pytest.raises(ValueError, match="precise timestamps and context-only"):
        lab.build_plan(source, dataset)


def test_real_seven_animal_txt_import_builds_plan_and_uses_other_only_as_context(tmp_path):
    from openpyxl import Workbook
    raw = tmp_path / "raw"
    raw.mkdir()
    book = Workbook()
    for code, label in enumerate(revision_data.BEHAVIORS, 1):
        book.active.append([f"{label},{code}.000000"])
    workbook = tmp_path / "mapping.xlsx"
    book.save(workbook)
    header = ["Filename", *revision_data.RAW_AXES, "Date", "Time hh:mm:ss.ddd", "Marked event"]
    for animal in range(1, 8):
        identity = f"032_DT{animal}"
        with (raw / (identity + ".txt")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(header)
            for index in range(90):
                writer.writerow([identity, ".1", ".2", "1", "20", "30", "40", "13/08/2024",
                    f"12:00:{index // 10:02d}.{index % 10 * 100 + 23:03d}", f"{index // 10}.000000"])
    imported = revision_data.import_revision_dataset(raw, tmp_path / "canonical/input.csv", workbook)
    path = Path(imported["csv_path"])
    dataset = {"id": "real-import-fixture", "filename": path.name, "sha256": digest(path), "profile": imported["profile"]}
    plan = lab.build_plan(path, dataset)
    frame, audit = engine._prepare(path, plan["stages"][2]["config"])
    assert audit["ok"], audit["errors"]
    assert len(engine._eligible(frame, plan["config"])) == 630
    batch = extract_features(frame, plan["stages"][2]["config"])
    assert batch.X.shape == (49, 140)
    assert set(batch.y) == lab.STUDY_CLASSES
    assert audit["summary"]["unlabelled_context_rows"] == 140
    assert set(frame["_animal"]) == {f"DT{i}" for i in range(1, 8)}


def test_complete_queue_preserves_plan_and_reuses_verified_models_and_comparisons(queue, monkeypatch):
    directory = queue["directory"]
    originals = {name: (directory / name).read_bytes() for name in ("request.json", "artifacts/next_tests_plan.json")}
    comparisons = []
    original_compare = lab.compare_pair
    def compare(*args):
        comparisons.append(args[0]["id"])
        return original_compare(*args)
    monkeypatch.setattr(lab, "compare_pair", compare)
    assert lab.execute(directory) == 0
    expected = [stage["id"] for stage in queue["plan"]["stages"]]
    assert queue["calls"] == queue["publications"] == queue["plots"] == expected
    result = read_json(directory / "result.json")
    assert result["status"] == "completed"
    assert all(stage["verified"] for stage in result["stages"])
    assert all(comparison["status"] == "completed" for comparison in result["comparisons"])
    assert (directory / "artifacts/next_tests/index.html").is_file()
    assert len(comparisons) == 6
    assert lab.execute(directory) == 0
    # Re-entry re-verifies paired evidence from immutable numerical files, but
    # cache reuse within either session avoids work at every progress save.
    assert queue["calls"] == expected and len(comparisons) == 12
    assert all(stage["reused"] for stage in read_json(directory / "result.json")["stages"])
    assert all((directory / name).read_bytes() == before for name, before in originals.items())


def test_pause_then_resume_keeps_completed_stage_without_refitting(queue, monkeypatch):
    directory = queue["directory"]
    def pause_after_local(result, config, out, *args):
        value = queue["publish"](result, config, out, *args)
        if Path(out).name == "local":
            (directory / "pause.requested").touch()
        return value
    monkeypatch.setattr("validation_studio.worker.publish_single", pause_after_local)
    assert lab.execute(directory) == 2
    assert read_json(directory / "status.json")["status"] == "paused"
    assert queue["calls"] == ["local"]
    assert (directory / "artifacts/next_tests/overall.csv").is_file()
    (directory / "pause.requested").unlink()
    monkeypatch.setattr("validation_studio.worker.publish_single", queue["publish"])
    assert lab.execute(directory) == 0
    assert queue["calls"] == [stage["id"] for stage in queue["plan"]["stages"]]


def test_partial_outer_fold_requests_engine_checkpoint_recovery(queue, monkeypatch):
    directory = queue["directory"]
    def paused_fit(path, config, out, progress=None, **kwargs):
        out = Path(out)
        (out / ".checkpoints").mkdir(parents=True)
        (directory / "pause.requested").touch()
        progress({"stage": "features", "message": "Before outer fold 2", "completed": 1, "total": 7})
        raise AssertionError("Pause must stop before another fold starts")
    monkeypatch.setattr(engine, "run_validation", paused_fit)
    assert lab.execute(directory) == 2
    assert read_json(directory / "result.json")["stages"][0]["status"] == "paused"
    (directory / "pause.requested").unlink()
    monkeypatch.setattr(engine, "run_validation", queue["fit"])
    assert lab.execute(directory) == 0
    assert queue["resumes"][0] == ("local", True)
    assert all(not resumed for _, resumed in queue["resumes"][1:])


def test_failed_stage_is_explicit_later_work_survives_and_retry_fits_only_failure(queue, monkeypatch):
    def fail_motion(path, config, out, **kwargs):
        if Path(out).name == "motion":
            raise RuntimeError("Synthetic memory failure")
        return queue["fit"](path, config, out, **kwargs)
    monkeypatch.setattr(engine, "run_validation", fail_motion)
    assert lab.execute(queue["directory"]) == 2
    result = read_json(queue["directory"] / "result.json")
    assert [stage["status"] for stage in result["stages"]] == ["completed", "completed", "failed", "completed", "completed", "completed", "completed"]
    assert result["status"] == "needs_attention"
    assert "memory failure" in result["stages"][2]["error"]
    monkeypatch.setattr(engine, "run_validation", queue["fit"])
    assert lab.execute(queue["directory"]) == 0
    assert queue["calls"] == ["local", "context", "weighted", "rare-phase", "pooled", "raw-motion", "motion"]


def test_importance_rendering_failure_is_retryable_without_refitting(queue, monkeypatch):
    def fail_plot(*args, **kwargs):
        raise RuntimeError("Synthetic importance rendering failure")
    monkeypatch.setattr("validation_studio.context_figures.plot_importance_from_csv", fail_plot)
    assert lab.execute(queue["directory"]) == 2
    result = read_json(queue["directory"] / "result.json")
    assert all(stage["status"] == "completed" and stage["publication_error"] for stage in result["stages"])
    monkeypatch.setattr("validation_studio.context_figures.plot_importance_from_csv", queue["plot"])
    assert lab.execute(queue["directory"]) == 0
    assert len(queue["calls"]) == 7
    assert all(not stage.get("publication_error") for stage in read_json(queue["directory"] / "result.json")["stages"])


def test_cancellation_during_last_publication_retains_completed_numerical_evidence(queue, monkeypatch):
    directory = queue["directory"]
    last_stage = queue["plan"]["stages"][-1]
    def cancel_during_last_report(result, config, out, *args):
        value = queue["publish"](result, config, out, *args)
        if Path(out).name == last_stage["id"]:
            (directory / "cancel.requested").touch()
        return value
    monkeypatch.setattr("validation_studio.worker.publish_single", cancel_during_last_report)
    assert lab.execute(directory) == 2
    assert read_json(directory / "status.json")["status"] == "cancelled"
    result = read_json(directory / "result.json")
    assert result["status"] == "cancelled"
    assert queue["calls"] == [stage["id"] for stage in queue["plan"]["stages"]]
    assert all(stage["status"] == "completed" and stage["verified"] for stage in result["stages"])
    for stage in result["stages"]:
        folder = directory / "artifacts" / stage["artifacts_path"]
        retained = lab.verify_stage(stage, folder, queue["plan"]["source"]["sha256"])
        assert retained["status"] == "completed"
        assert (folder / "predictions_oof.csv").is_file()
        assert (folder / "importance_raw.csv").is_file()


@pytest.mark.parametrize("filename", ["predictions_oof.csv", "importance_raw.csv"])
def test_corrupt_analysis_is_withheld_and_never_silently_refitted(queue, filename):
    directory = queue["directory"]
    assert lab.execute(directory) == 0
    evidence = directory / "artifacts/stages/context" / filename
    evidence.write_text("CORRUPTED", encoding="utf-8")
    assert lab.execute(directory) == 2
    result = read_json(directory / "result.json")
    failed = result["stages"][1]
    assert failed["status"] == "failed" and not failed["verified"]
    assert "result" not in failed
    assert len(queue["calls"]) == 7 and evidence.read_text() == "CORRUPTED"
    assert "context" not in pd.read_csv(directory / "artifacts/next_tests/overall.csv")["stage"].tolist()
    page = (directory / "artifacts/next_tests/index.html").read_text()
    assert 'href="../stages/context/' not in page
    assert next(row for row in result["comparisons"] if row["stage_id"] == "context")["status"] == "pending"


@pytest.mark.parametrize("kind", ["source", "saved_plan", "numerical_identity"])
def test_changed_source_plan_or_numerical_code_refuses_run_before_fitting(queue, monkeypatch, kind):
    directory = queue["directory"]
    if kind == "source":
        queue["source"].write_text("Changed source", encoding="utf-8")
    elif kind == "saved_plan":
        path = directory / "artifacts/next_tests_plan.json"
        plan = read_json(path)
        plan["stages"][0]["config"]["features"]["window_seconds"] = 2
        write_json(path, plan)
    else:
        monkeypatch.setattr(lab, "analysis_identity", lambda: {"changed": True})
    with pytest.raises(ValueError):
        lab.execute(directory)
    assert queue["calls"] == []


def test_saved_result_design_cannot_override_frozen_stage_settings(queue):
    directory = queue["directory"]
    assert lab.execute(directory) == 0
    result = read_json(directory / "result.json")
    result["stages"][0]["config"]["tuning"]["trials"] = 1
    write_json(directory / "result.json", result)
    with pytest.raises(ValueError, match="frozen plan"):
        lab.execute(directory)
    assert len(queue["calls"]) == 7


@pytest.mark.parametrize("failure", ["wrong_source", "missing_fold"])
def test_incomplete_or_foreign_analysis_cannot_be_declared_complete(queue, monkeypatch, failure):
    def invalid_fit(*args, **kwargs):
        result = queue["fit"](*args, **kwargs)
        if failure == "wrong_source":
            result["summary"]["input_sha256"] = "different-dataset"
        else:
            result["summary"]["outer_folds"] = 6
            result["folds"] = result["folds"][:-1]
        return result
    monkeypatch.setattr(engine, "run_validation", invalid_fit)
    assert lab.execute(queue["directory"]) == 2
    result = read_json(queue["directory"] / "result.json")
    assert all(stage["status"] == "failed" and not stage["verified"] for stage in result["stages"])
    assert not any((queue["directory"] / "artifacts" / stage["artifacts_path"] / "completion.json").exists() for stage in result["stages"])


def paired_stages(queue):
    out = queue["directory"] / "artifacts"
    stages = deepcopy([stage for stage in queue["plan"]["stages"] if stage["id"] in {"rare-phase", "pooled"}])
    for stage in stages:
        stage["result"] = queue["fit"](queue["source"], stage["config"], out / stage["artifacts_path"])
    return stages[1], stages[0], out


def test_pooling_is_compared_to_collapsed_seven_class_predictions_on_identical_targets(queue):
    current, baseline, out = paired_stages(queue)
    comparison = lab.compare_pair(current, baseline, out)
    assert comparison["matched_windows"] == 49
    assert comparison["label_space"] == "six pooled classes"
    assert comparison["comparison"]["pooled_difference"] == {"accuracy": 0., "macro_f1": 0.}
    mapped = comparison["mapped_baseline_metrics"]
    assert len(mapped["per_class"]) == 6
    assert "Fast locomotion" in {row["label"] for row in mapped["per_class"]}
    assert mapped["macro_f1"] > baseline["result"]["metrics"]["xgboost"]["pooled"]["macro_f1"]
    assert "same six labels" in " ".join(queue["plan"]["assumptions"])


@pytest.mark.parametrize("change", ["center", "label", "raw_identity", "duplicate", "partition"])
def test_paired_improvement_refuses_changed_centers_labels_or_raw_partitions(queue, change):
    current, baseline, out = paired_stages(queue)
    path = out / current["artifacts_path"] / "predictions_oof.csv"
    table = pd.read_csv(path)
    if change == "center":
        table.loc[0, "window_start_ns"] += 1
    elif change == "label":
        table.loc[0, "label"] = "Walking"
    elif change == "raw_identity":
        table.loc[0, "raw_start_row"] += 1
    elif change == "duplicate":
        table = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    else:
        current["result"]["folds"][0]["train_row_hash"] = "changed-raw-partition"
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="identities|partitions|windows|labels"):
        lab.compare_pair(current, baseline, out)
