"""Complete animal-level comparisons, target matching and significance resolution."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from validation_studio import paper_results as paper
from validation_studio.metrics import evaluate, cluster_bootstrap
from validation_studio.overnight import fingerprint
from validation_studio.runtime import digest, read_json, write_json


def _stage(out, n):
    key = f"motion-{n}"
    folder = out / "cv" / key
    folder.mkdir(parents=True)
    labels = ["Foraging", "Resting", "Sleeping", "Vigilance", "Walking"]
    labels += ["Running", "Trotting"] if n == 7 else ["Fast locomotion"]
    config = {"validation": {"strategy": "leave_one_animal_out"},
              "models": ["xgboost", "random_forest"], "label_pooling": "off" if n == 7 else "locomotion"}
    predictions, folds = [], []
    animals = [f"DT{i}" for i in range(1, 8)]
    for index, animal in enumerate(animals, 1):
        truth = labels * index
        if index > 2:
            truth = [c for c in truth if c != "Sleeping"]
        folds.append({"test_animals": [animal], "train_animals": sorted(set(animals) - {animal}),
                      "fold": index, "test_windows": len(truth),
                      "train_row_hash": f"train-{index}", "test_row_hash": f"test-{index}"})
        for j, target in enumerate(truth):
            for model in config["models"]:
                incorrect = (j == 0 and model == "xgboost") or (j <= 2 and model == "random_forest")
                predictions.append({"animal_id": animal, "session_id": animal + "_1", "fold": index, "model": model,
                                    "label": target, "prediction": "Walking" if incorrect else target,
                                    "raw_start_row": 10*j, "raw_end_row": 10*j+9,
                                    "window_start_ns": j*10**9, "window_end_ns": (j+1)*10**9})
    source = folder / "predictions_oof.csv"
    pd.DataFrame(predictions).sample(frac=1., random_state=52).to_csv(source, index=False)
    metrics = {name: {"pooled": {"per_class": [{"label": c} for c in labels]}} for name in config["models"]}
    result = {"status": "completed", "summary": {"input_sha256": "abc", "outer_folds": 7},
              "folds": folds, "metrics": metrics}
    write_json(folder / "completion.json", {"phase": "cv", "config_hash": fingerprint(config),
               "files": [{"path": source.name, "sha256": digest(source)}]})
    return {"id": key, "classes": n, "expected_outer_folds": 7, "config": config,
            "cv": {"status": "completed", "verified": True, "artifacts_path": f"cv/{key}", "result": result}}


@pytest.fixture
def study(tmp_path):
    stages = [_stage(tmp_path, k) for k in (7, 6)]
    specs = []
    for stage in stages:
        base = {"label": "Motion", "stage_id": stage["id"], "model": "xgboost", "classes": stage["classes"]}
        specs.append(base)
        specs.append({**base, "label": "Learner <img>", "model": "random_forest",
                      "baseline_id": stage["id"], "baseline_model": "xgboost"})
    return {"stages": stages, "paper_specs": specs, "source": {"sha256": "abc"}, "demo": True}


def _run(study, out):
    packet = paper.write_paper_results(study, out)
    return read_json(out / packet["json"])


def test_consolidated_fully_paired_table(study, tmp_path):
    report = _run(study, tmp_path)
    assert report["completed"] == 4
    assert report["animal_ids"] == [f"DT{i}" for i in range(1, 8)]
    assert _run(study, tmp_path) == report
    assert report["method"]["first_holm_threshold"] == .025
    for row in report["rows"][1::2]:
        assert row["p_raw"] == 2/128 and row["p_holm"] == 4/128
        assert row["threshold"] == "*" and row["significant"] is True
        assert row["animals_improved"] == 0 and row["animals_Sleeping"] == 2
        assert len(row["animal_scores"]) == len(row["paired_differences"]) == 7
        deltas = list(row["paired_differences"].values())
        resamples = np.random.default_rng(42).choice(deltas, (1000, 7))
        assert row["delta_animal_macro_f1"] == pytest.approx(np.mean(deltas))
        assert row["delta_animal_macro_f1_low"] == pytest.approx(np.quantile(resamples.mean(axis=1), .025))
        f = pd.read_csv(tmp_path / "cv" / row["stage_id"] / "predictions_oof.csv")
        f = f.loc[f.model == row["model"]]
        measured = evaluate(f.label, f.prediction, None, sorted(f.label.unique()))
        assert row["pooled_macro_f1"] == pytest.approx(measured["macro_f1"])
        assert row["mcc"] == pytest.approx(measured["mcc"])
        assert row["accuracy"] == pytest.approx(measured["accuracy"])
        interval = cluster_bootstrap(f.label.to_numpy(), f.prediction.to_numpy(), f.animal_id.to_numpy())
        assert row["pooled_macro_f1_high"] == pytest.approx(interval["intervals"]["macro_f1"]["upper"])
        assert row["animal_macro_f1"] != pytest.approx(measured["macro_f1"])
    html = (tmp_path / "paper/index.html").read_text()
    assert html.count("<table>") == 1 and "SYNTHETIC DEMONSTRATION" in html
    assert "Learner &lt;img&gt;" in html and "<img>" not in html
    frame = pd.read_csv(tmp_path / "paper/comparisons.csv")
    assert list(frame.classes) == [7, 7, 6, 6]
    assert frame.iloc[:2]["f1_Fast locomotion"].isna().all()
    assert frame.iloc[2:]["f1_Running"].isna().all()


def test_unsupported_and_unverified_arms_cannot_contribute(study, tmp_path):
    a, b = study["stages"]
    a["cv"].update(integrity_failure=True)
    b["cv"].update(status="running", completed_folds=6, partial_result=b["cv"]["result"])
    study["stages"][0]["screening"] = {"status": "completed", "result": a["cv"]["result"]}
    report = _run(study, tmp_path)
    assert report["completed"] == 0 and report["method"]["tested"] == 0
    assert [r["status"] for r in report["rows"]] == ["unavailable"]*2 + ["running"]*2
    assert all("animal_macro_f1" not in r and r["p_raw"] is None for r in report["rows"])


@pytest.mark.parametrize("difference", ["target", "truth", "split", "label_task", "tamper", "source", "duplicate"])
def test_rejects_unmatched_comparisons_and_invalidates_cache(study, tmp_path, difference):
    _run(study, tmp_path)
    arm = study["stages"][0]
    spec = study["paper_specs"][1]
    folder = tmp_path / "cv/motion-7"
    path = folder / "predictions_oof.csv"
    if difference == "label_task":
        spec["baseline_id"] = "motion-6"
    elif difference == "split":
        other = deepcopy(arm)
        other["id"] = spec["baseline_id"] = "other"
        other["cv"]["result"]["folds"][0]["train_row_hash"] = "different"
        study["stages"].append(other)
    elif difference == "source":
        arm["cv"]["result"]["summary"]["input_sha256"] = "other-source"
    else:
        df = pd.read_csv(path)
        i = df.index[df.model.eq("random_forest")][0]
        if difference == "truth":
            df.loc[i, "label"] = "Sleeping" if df.loc[i, "label"] != "Sleeping" else "Walking"
        elif difference == "duplicate":
            df = pd.concat([df, df.loc[[i]]])
        else:
            df.loc[i, "window_start_ns"] += 1
        df.to_csv(path, index=False)
        if difference != "tamper":
            record = read_json(folder / "completion.json")
            record["files"][0]["sha256"] = digest(path)
            write_json(folder / "completion.json", record)
    ref, contrast, _, other = _run(study, tmp_path)["rows"]
    assert contrast["status"] in {"unavailable", "unmatched"}
    assert contrast["p_raw"] is None and "delta_animal_macro_f1" not in contrast
    assert other["p_holm"] == 4/128 and other["significant"] is None
    if difference == "tamper":
        assert "checksum" in ref["reason"]


def test_sign_resolution_exploration_and_adjustment(study, tmp_path):
    assert paper._exact_p([1, 1, 0, 0]) == .5
    assert paper._exact_p([0]*7) == 1.
    assert paper._exact_p([1, -1]) == 1.
    assert paper._exact_p([0]) is None
    for _ in range(2):
        study["paper_specs"].append(deepcopy(study["paper_specs"][1]))
    study["paper_specs"].append({**study["paper_specs"][1], "exploratory": True})
    report = _run(study, tmp_path)
    assert report["method"]["family_size"] == 4
    assert report["rows"][1]["p_holm"] == .0625
    assert report["rows"][1]["threshold"] == "ns"
    exploratory = report["rows"][-1]
    assert exploratory["p_raw"] is None and "delta_animal_macro_f1" in exploratory
    assert "No contrast can reach" in (tmp_path / "paper/index.html").read_text()
    rows = [{"p_raw": p, "baseline_id": "local", "exploratory": False} for p in [.04, .01, .02, .007]]
    paper._holm(rows)
    assert [r["p_holm"] for r in rows] == pytest.approx([.04, .03, .04, .028])


def test_older_runs_do_not_get_a_retroactive_statistics_plan(tmp_path):
    assert paper.write_paper_results({}, tmp_path) == {}
    assert list(tmp_path.iterdir()) == []


def test_screen_only_rows_are_visible_without_inflating_cv_denominator(study, tmp_path):
    study["stages"].append({"id": "gait", "classes": 7, "expected_outer_folds": 7,
                            "cv": {"status": "screen_only"}})
    study["paper_specs"].append({"stage_id": "gait", "model": "xgboost", "classes": 7,
                                 "baseline_id": "motion-7", "label": "Gait", "exploratory": True})
    packet = paper.write_paper_results(study, tmp_path)
    assert packet["completed"] == packet["total"] == 4 and packet["screen_only"] == 1
    report = read_json(tmp_path / packet["json"])
    assert report["method"]["family_size"] == 2 and report["rows"][-1]["status"] == "screen_only"


def test_workbench_links_to_paper_outputs(study, tmp_path):
    from validation_studio.workbench_reports import write_workbench_report
    for s in study["stages"]:
        s.update(label=s["id"], screening={"status": "pending"})
    packet = write_workbench_report(study, tmp_path)
    assert packet["paper"]["completed"] == 4
    html = (tmp_path / packet["report_html"]).read_text()
    for name in ["report_html", "csv", "json"]:
        path = packet["paper"][name]
        assert (tmp_path / path).is_file() and f'../{path}' in html


@pytest.fixture
def motion_pair(study, tmp_path):
    study["stages"][0]["id"] = "motion"
    for row in study["paper_specs"]:
        for key in ("stage_id", "baseline_id"):
            if row.get(key) == "motion-7":
                row[key] = "motion"
    seven = pd.read_csv(tmp_path / "cv/motion-7/predictions_oof.csv")
    six = seven.copy()
    # Seven-class XGBoost only confuses Running with Trotting. After merging
    # both predictions and truth it is perfect, so direct training gains zero.
    seven["prediction"] = seven.label.replace({"Running": "Trotting", "Trotting": "Running"})
    seven.loc[seven.model.eq("random_forest") & seven.raw_start_row.eq(0), "prediction"] = "Walking"
    six["prediction"] = six["label"] = seven.label.replace({"Running": "Fast locomotion", "Trotting": "Fast locomotion"})
    for k, frame in [(6, six), (7, seven)]:
        folder = tmp_path / f"cv/motion-{k}"
        source = folder / "predictions_oof.csv"
        frame.sample(frac=1, random_state=k).to_csv(source, index=False)
        record = read_json(folder / "completion.json")
        record["files"][0]["sha256"] = digest(source)
        write_json(folder / "completion.json", record)
        for fold in study["stages"][7-k]["cv"]["result"]["folds"]:
            fold["test_windows"] = int((frame.fold == fold["fold"]).sum() // 2)
    return study


def test_exploratory_motion_pooling_is_paired_and_preserves_the_planned_family(motion_pair, tmp_path):
    packet = paper.write_paper_results(motion_pair, tmp_path)
    report = read_json(tmp_path / packet["json"])
    assert packet["completed"] == packet["total"] == 4
    assert report["method"]["family_size"] == report["method"]["tested"] == 2
    seven_xgb, _, xgb, rf = report["rows"]
    assert seven_xgb["pooled_macro_f1"] < 1 and xgb["mapped_reference_pooled_macro_f1"] == 1
    assert xgb["mapped_delta_animal_macro_f1"] == xgb["mapped_delta_pooled_macro_f1"] == 0
    assert rf["mapped_delta_animal_macro_f1"] > 0 and rf["mapped_exploratory"] is True
    assert rf["delta_animal_macro_f1"] == 0 and rf["p_raw"] == 1 and "mapped_p_raw" not in rf
    draws = np.random.default_rng(42).choice(list(rf["mapped_paired_differences"].values()), (1000, 7))
    assert rf["mapped_delta_animal_macro_f1_high"] == pytest.approx(np.quantile(draws.mean(axis=1), .975))
    html = (tmp_path / packet["report_html"]).read_text()
    assert "Pooling · XGBoost" in html and "Pooling · Random Forest" in html
    assert "Six-class fit − mapped seven-class calls" in html
    csv = pd.read_csv(tmp_path / packet["csv"])
    assert len(csv) == 4 and csv.iloc[3].mapped_delta_pooled_macro_f1_low > 0


@pytest.mark.parametrize("problem", ["holdouts", "recording", "truth", "partial"])
def test_pooled_check_withholds_unmatched_motion_scores(motion_pair, tmp_path, problem):
    cv = motion_pair["stages"][0]["cv"]
    if problem == "holdouts":
        cv["result"]["folds"][0]["test_row_hash"] = "different"
    elif problem == "partial":
        cv["status"] = "running"
    else:
        folder = tmp_path / "cv/motion-7"
        source = folder / "predictions_oof.csv"
        frame = pd.read_csv(source)
        mask = frame.raw_start_row.eq(0)
        frame.loc[mask, "session_id" if problem == "recording" else "label"] = "different" if problem == "recording" else "Walking"
        frame.to_csv(source, index=False)
        record = read_json(folder / "completion.json")
        record["files"][0]["sha256"] = digest(source)
        write_json(folder / "completion.json", record)
    for row in _run(motion_pair, tmp_path)["rows"][2:]:
        assert row["status"] == "completed"
        assert row["mapped_status"] in {"waiting", "unmatched"}
        assert "mapped_delta_animal_macro_f1" not in row
