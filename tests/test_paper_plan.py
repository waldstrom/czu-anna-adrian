"""Automatic CV selection must be matched, auditable and overrideable."""
import pytest

from validation_studio import workbench, screening, paper_plan
from validation_studio.runtime import read_json
from test_workbench import source, queue


def test_typical_time_budget_ignores_duration_and_performance():
    # An extreme animal has almost all labelled time in the study.
    # DT3, the centroid, is closest when every animal counts once.
    audit = {"summary": {"modelled_classes": ["Walk", "Rest"]},
             "coverage": [{"animal_id": a, "label": k, "seconds": value}
                          for a, seconds in [("DT1", [10000, 0]), ("DT2", [0, 20]), ("DT3", [10, 10]),
                                             ("DT4", [6, 4]), ("DT5", [4, 6])]
                          for k, value in zip(["Walk", "Rest"], seconds)]}
    chosen, ranking = screening.screening_cohort(audit)
    assert chosen == ["DT3"] and ranking[0]["distance"] == pytest.approx(0)
    audit["coverage"].reverse()
    audit["metrics"] = {"DT1": {"macro_f1": .99}}
    assert screening.select_screening_animals(audit) == chosen
    audit["summary"]["modelled_classes"].append("Rare")
    audit["coverage"].append({"animal_id": "DT3", "label": "Rare", "samples": 1})
    assert "DT3" not in screening.select_screening_animals(audit, 3)


def test_all_contrasts_repeated_on_matching_grids(source):
    plan = workbench.build_plan(*source)
    stages = {s["id"]: s for s in plan["stages"]}
    for name in paper_plan.CORE + paper_plan.CANDIDATES:
        seven, six = stages[name], stages[name + "-6"]
        assert (seven["classes"], six["classes"]) == (7, 6)
        assert seven["config"]["features"]["include_vedba"]
        assert seven["config"]["features"]["window_seconds"] == 1
        assert dict(seven["config"], label_pooling="locomotion") == six["config"]
    assert stages["motion"]["config"]["models"] == ["xgboost", "random_forest"]
    assert stages["motion-short"]["features"] < stages["motion"]["features"]
    assert not stages["motion-no-mag"]["config"]["features"]["include_magnetometer"]
    assert stages["combined"]["features"] > stages["posture"]["features"] > stages["motion"]["features"]
    for withdrawn in ("no-vedba", "axes-only"):
        with pytest.raises(ValueError):
            workbench.checked_options({"experiment_ids": [withdrawn]})


def test_screening_gate_keeps_shared_simple_candidate_and_enforces_guards(source):
    stages = workbench.build_plan(*source)["stages"]
    for stage in stages:
        stage["screening"].update(status="completed", verified=True)
    def compare(stage, reference):
        assert reference["classes"] == stage["classes"]
        assert reference["id"].startswith("motion")
        assert stage["config"]["features"]["include_magnetometer"] == reference["config"]["features"]["include_magnetometer"]
        return {"status": "matched", "macro_f1": {"gait": .05, "combined": .011, "posture": .01, "posture-no-mag": .001}[stage["id"].removesuffix("-6")],
                "accuracy": -.012 if stage["id"] == "gait-6" else 0., "matched_windows": 100}
    selection = paper_plan.select_for_cv(stages, True, compare)
    assert selection["winner"] == "posture"
    for name, item in selection["decisions"].items():
        assert item["promote"] == (name.removesuffix("-6") not in ["gait", "combined", "posture-no-mag"])
    assert all(d["promote"] for d in paper_plan.select_for_cv(stages, False, None)["decisions"].values())
    next(s for s in stages if s["id"] == "motion")["screening"]["verified"] = False
    assert paper_plan.select_for_cv(stages, True, compare)["winner"] is None
    assert paper_plan.select_for_cv(stages, True, lambda *_: {"status":"unmatched"})["winner"] is None


def test_single_unpaired_request_is_never_silently_rejected():
    s = {"id":"gait", "screening":{}}
    assert paper_plan.select_for_cv([s], True, None)["decisions"]["gait"]["promote"]


def test_scheduler_holds_back_only_optional_jobs_and_manual_override_works(queue):
    path, meta = queue["source"], read_json(queue["directory"] / "request.json")["dataset"]
    plan = workbench.build_plan(path, meta, options={"experiment_ids":["motion","gait","motion-6","gait-6"]})
    directory = queue["directory"].parent / "smart"
    workbench.initialize_run(directory, path, meta, plan)
    queue["fake"]._matched = lambda *args: {"status":"matched", "macro_f1":.003, "accuracy":0., "matched_windows":70}
    assert workbench.execute(directory) == 0
    result = read_json(directory / "result.json")
    assert result["status"] == "completed" and result["selection"]["winner"] is None
    assert [s["cv"]["status"] for s in result["stages"]] == ["completed","screen_only"]*2
    assert [name for phase,name in queue["calls"] if phase=="cv"] == ["motion","motion-6"]
    queue["calls"].clear()
    workbench.apply_control(directory, {"action":"queue_cv","stage_id":"gait"})
    assert workbench.execute(directory) == 0
    assert queue["calls"] == [("cv","gait")]


def test_sharing_pure_targets_does_not_pool_before_eligibility(source):
    import numpy as np
    import pandas as pd
    from validation_studio import engine
    path, dataset = source
    plan = workbench.build_plan(path, dataset)
    seven, six = [s["config"] for s in plan["stages"] if s["id"] in {"local", "local-6"}]
    cache = {}
    for c in (six, seven, six):
        frame, audit = screening._prepared(path, c, dataset["sha256"], cache)
        direct, direct_audit = engine._prepare(path, c)
        assert audit == direct_audit
        for train in (True, False):
            current = screening._batch(frame, c, dataset["sha256"], None, train, cache)
            original = screening.extract_features(direct, c, training=train)
            pd.testing.assert_frame_equal(current.X, original.X, check_exact=True)
            pd.testing.assert_frame_equal(current.meta, original.meta, check_exact=True)
            np.testing.assert_array_equal(current.y, original.y)
    assert len(cache["batches"]) == 1


def test_audited_source_reused_across_all_paper_screens(source, monkeypatch):
    import pandas as pd
    from validation_studio import engine

    path, dataset = source
    stages = workbench.build_plan(path, dataset)["stages"]
    original = engine._prepare
    preparations = []

    def counted(*args, **kwargs):
        preparations.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "_prepare", counted)
    cache = {}
    for stage in stages:
        config = stage["config"]
        frame, audit = screening._prepared(path, config, dataset["sha256"], cache)
        direct, fresh_audit = original(path, config)
        assert audit == fresh_audit, stage["id"]
        pd.testing.assert_frame_equal(frame, direct, check_exact=True)
    assert len(preparations) == 1


def test_cached_source_requires_validation_of_newly_enabled_magnetic_inputs(source):
    import pandas as pd
    from validation_studio.runtime import digest

    path, dataset = source
    stages = {s["id"]: s["config"] for s in workbench.build_plan(path, dataset)["stages"]}
    bad = pd.read_csv(path)
    bad["Mag_x"] = "unavailable"
    bad.to_csv(path, index=False)
    sha = digest(path)
    cache = {}
    _, audit = screening._prepared(path, stages["motion-no-mag"], sha, cache)
    assert audit["ok"]
    _, audit = screening._prepared(path, stages["motion"], sha, cache)
    assert not audit["ok"]
    assert any(row["code"] == "invalid_sensor" for row in audit["errors"])


def test_cached_source_and_feature_matrices_follow_input_mapping(source):
    from copy import deepcopy

    path, dataset = source
    config = workbench.build_plan(path, dataset)["stages"][0]["config"]
    cache = {}
    frame, audit = screening._prepared(path, config, dataset["sha256"], cache)
    assert audit["ok"]
    cache["batches"] = {"old_mapping": object()}
    swapped = deepcopy(config)
    swapped["columns"].update(acc_x="Acc_y", acc_y="Acc_x")
    changed, audit = screening._prepared(path, swapped, dataset["sha256"], cache)
    assert audit["ok"] and changed["acc_x"].equals(frame["acc_y"])
    assert "batches" not in cache


def test_cached_source_respects_decimal_parser(source):
    from copy import deepcopy
    import pandas as pd
    from validation_studio.runtime import digest

    path, dataset = source
    config = workbench.build_plan(path, dataset)["stages"][0]["config"]
    raw = pd.read_csv(path)
    raw["Acc_x"] = "1,25"
    raw.to_csv(path, index=False)
    sha = digest(path)
    comma = deepcopy(config)
    comma["metadata"]["decimal_separator"] = ","
    cache = {}
    frame, audit = screening._prepared(path, comma, sha, cache)
    assert audit["ok"] and frame["acc_x"].eq(1.25).all()
    _, audit = screening._prepared(path, config, sha, cache)
    assert any(row["code"] == "invalid_sensor" for row in audit["errors"])
