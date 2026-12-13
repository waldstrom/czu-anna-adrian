"""Publication values, missing-data semantics and offline deliverable integrity.

These tests use explicit synthetic OOF observations; they do not fit models or
claim study performance. Rendering is exercised once and reused across checks.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from validation_studio.engine import default_config
from validation_studio.features import effective_sensor_flags
from validation_studio.metrics import evaluate, cluster_bootstrap, paired_comparison
from validation_studio.publication import (generate_publication_bundle, generate_campaign_publication,
                                         _class_bootstrap, _source_figures, _verified_search_spaces)
from validation_studio.publication_metadata import duration_summary, author_facts_and_stages
from validation_studio.publication_support import DEMO, read_csv, sha


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


@pytest.fixture(scope="module")
def publication_run(tmp_path_factory):
    campaign = tmp_path_factory.mktemp("publication-evidence")
    folder = campaign / "scenarios" / "baseline"
    folder.mkdir(parents=True)
    config = default_config()
    config["input_stage"] = "raw"
    # The automatic excerpt is canonical ISO even when the original CSV used
    # an explicit different input timestamp format.
    config["timestamp_format"] = "%d.%m.%Y %H:%M:%S"
    config["features"].update(window_seconds=1., stride_seconds=1.)
    config["uncertainty"]["bootstrap_repeats"] = 20
    classes = ["foraging", "running", "sleeping"]
    animals = ["001", "NA", "C", "D", "E", "F", "G"]
    predictions = []
    for model in config["models"]:
        for ai, animal in enumerate(animals):
            truth = ["foraging", "foraging", "running", "running"]
            predicted = ["foraging", "foraging", "running", "foraging"] if model == "xgboost" else ["foraging", "running", "running", "foraging"]
            for index, (actual, guess) in enumerate(zip(truth, predicted)):
                probabilities = [.8,.15,.05] if guess == "foraging" else [.15,.8,.05]
                predictions.append({"animal_id":animal,"session_id":"observed-session","segment_id":ai,
                    "timestamp":f"2024-01-01T00:00:0{index}Z","raw_start_row":ai*40+index*10,
                    "raw_end_row":ai*40+index*10+9,"support_start_row":ai*40+index*10,
                    "support_end_row":ai*40+index*10+9,"bout_ids":json.dumps([f"{animal}-{actual}"]),
                    "label":actual,"window_seconds":1.,"samples_per_window":10,"model":model,"fold":ai+1,"prediction":guess,
                    **{f"probability_{j}":value for j,value in enumerate(probabilities)}})
    oof = pd.DataFrame(predictions)
    oof.to_csv(folder / "predictions_oof.csv", index=False)
    records = {}
    fold_metrics = []
    for model, own in oof.groupby("model", sort=False):
        probabilities = own[[f"probability_{i}" for i in range(3)]].to_numpy()
        pooled = evaluate(own["label"], own["prediction"], probabilities, classes, own)
        by_animal = []
        for animal, group in own.groupby("animal_id", sort=False):
            scores = evaluate(group["label"],group["prediction"],group[[f"probability_{i}" for i in range(3)]].to_numpy(),classes,group)
            by_animal.append({"animal_id":animal,**scores})
            fold_metrics.append({"model":model,"fold":int(group["fold"].iloc[0]),"inner_score":.6,"selected_params":{"n_estimators":50},"metrics":scores})
        records[model] = {"pooled":pooled,"per_animal":by_animal,
            "bootstrap":cluster_bootstrap(own["label"],own["prediction"],own["animal_id"],repeats=20)}
    summary = {"animal_count":7,"row_count":280,"labelled_hours":28/3600,"modelling_hours":28/3600,
               "sampling_hz":10.,"classes":classes,"strategy":"leave_one_animal_out","outer_folds":7}
    audit = {"summary":summary,
        "animals":[{"animal_id":animal,"seconds":4.} for animal in animals],
        "classes":[{"label":label,"seconds":14.,"samples":140,"animals":7,"bouts":7} for label in classes[:2]],
        "coverage":[{"animal_id":animal,"label":label,"seconds":2.,"samples":20,"bouts":1} for animal in animals for label in classes[:2]]}
    folds=[{"fold":i+1,"train_rows":240,"test_rows":40,"gap_rows":0,"train_windows":24,"test_windows":4,
            "train_animals":[value for value in animals if value!=animal],"test_animals":[animal],
            "train_classes":classes[:2],"test_classes":classes[:2],"missing_training_classes":["sleeping"],
            "train_class_windows":{"foraging":12,"running":12},"test_class_windows":{"foraging":2,"running":2}}
           for i,animal in enumerate(animals)]
    comparison=paired_comparison(oof.loc[oof["model"]=="xgboost"],oof.loc[oof["model"]=="random_forest"],"xgboost","random_forest",repeats=20)
    result={"status":"completed","summary":summary,"metrics":records,"folds":folds,
            "paired_comparisons":[comparison],"limitations":["Synthetic fixed-prediction test fixture."],"demo":True}
    for name,value in [("config.json",config),("audit.json",audit),("metrics_summary.json",records),
                       ("split_summary.json",folds),("metrics_folds.json",fold_metrics),
                       ("paired_comparisons.json",[comparison]),("probability_columns.json",{f"probability_{i}":label for i,label in enumerate(classes)}),
                       ("environment.json",{"python":"fixture","processor":"synthetic fixture host"})]:_json(folder/name,value)
    import validation_studio.engine as engine
    _json(folder/"software_manifest.json",{"files":{"validation_studio/engine.py":sha(engine.__file__)}})
    timing_rows=[{"model":model,"fold":i+1,"preprocessing_seconds_shared":.1,"tuning_seconds":.2,"fit_seconds":.3,"inference_seconds":.02,"test_windows":4}
                 for model in config["models"] for i in range(7)]
    pd.DataFrame(timing_rows).to_csv(folder/"timings.csv",index=False)
    pd.DataFrame([{"model":model,"outer_fold":1,"trial":0,"value":.6,"phase":"evaluation"} for model in config["models"]]).to_csv(folder/"tuning_trials.csv",index=False)
    pd.DataFrame([{"feature":"acc_x_mean","family":"acceleration","definition":"Observed mean","samples":10}]).to_csv(folder/"feature_definitions.csv",index=False)
    importance=[{"model":"random_forest","fold":1,"family":family,"class":label,
                 "mean_recall_drop":drop,"positive_share_percent":share}
                for label in ["foraging","running"]
                for family,drop,share in ([("acceleration",-.05,0.),("magnetometry",.1,100.)] if label=="foraging" else [("acceleration",0.,None),("magnetometry",0.,None)])]
    pd.DataFrame(importance).to_csv(folder/"importance_normalised.csv",index=False)
    pd.DataFrame(importance).rename(columns={"mean_recall_drop":"recall_drop"}).to_csv(folder/"importance_raw.csv",index=False)
    stamps=pd.date_range("2024-01-01",periods=40,freq="100ms",tz="UTC")
    excerpt=pd.DataFrame({"row_id":range(40),"animal_id":"001","session_id":"observed-session","timestamp":stamps.astype(str),
        "behavior":["foraging"]*20+["running"]*20,**{axis:np.sin(np.arange(40)/10+i) for i,axis in enumerate(["acc_x","acc_y","acc_z","mag_x","mag_y","mag_z"])}})
    excerpt.to_csv(folder/"sensor_excerpt.csv",index=False)
    (folder/"author_metadata").mkdir()
    collar=folder/"author_metadata/collar_orientation_source.jpg"
    shutil.copyfile(Path(__file__).parents[1]/"validation_studio/assets/collar_orientation_source.jpg",collar)
    metadata={"study":{},"animals":[{"animal_id":"001"},{"animal_id":"NA"}],"annotations":[],"source_files":[],
              "collar_image_path":str(collar),
              "collar_image_source":"Original manuscript Figure 1; fixture provenance."}
    manifest=generate_publication_bundle(result,config,folder,demo=True,metadata=metadata)
    return {"root":campaign,"folder":folder,"result":result,"config":config,"manifest":manifest,"oof":oof,"timings":timing_rows}


def test_confusion_and_accuracy_are_exact(publication_run):
    folder=publication_run["folder"]
    table=read_csv(folder/"publication/tables/ST15.csv")
    own=table.loc[table["model"]=="xgboost"]
    assert own["count"].astype(int).sum()==28
    foraging=own.loc[(own["true_class"]=="foraging") & (own["predicted_class"]=="foraging")].iloc[0]
    assert int(foraging["count"])==14 and float(foraging["row_percent"])==100
    running=own.loc[(own["true_class"]=="running") & (own["predicted_class"]=="foraging")].iloc[0]
    assert int(running["count"])==7 and float(running["row_percent"])==50
    table=read_csv(folder/"publication/tables/T01.csv")
    assert float(table.loc[table["model"]=="xgboost","accuracy"].iloc[0])==.75
    assert float(table.loc[table["model"]=="random_forest","accuracy"].iloc[0])==.5


def test_undefined_rates_are_blank_and_identifiers_survive(publication_run):
    folder=publication_run["folder"]
    table=read_csv(folder/"publication/tables/ST06.csv")
    absent=table.loc[table["label"]=="sleeping"]
    assert len(absent)==2
    for column in ["precision","recall","f1","precision_ci_lower","f1_ci_upper"]:
        assert set(absent[column])=={""}
    confusion=read_csv(folder/"publication/tables/ST15.csv")
    assert set(confusion.loc[confusion["true_class"]=="sleeping","row_percent"])=={""}
    animal=read_csv(folder/"publication/tables/ST07.csv")
    assert {"001","NA"}.issubset(set(animal["animal_id"]))
    importance=read_csv(folder/"publication/tables/ST10c.csv")
    assert -.05 in importance["mean_recall_drop"].astype(float).tolist()
    assert set(importance.loc[importance["class"]=="running","positive_share_percent"])=={""}


def test_class_bootstrap_uses_whole_animals_and_omits_empty_class(publication_run):
    own=publication_run["oof"].query("model == 'xgboost'")
    result=_class_bootstrap(own,["foraging","running","sleeping"],40,42)
    assert result[("foraging","recall")]["lower"]==1.
    assert result[("running","recall")]["lower"]==.5
    assert result[("running","recall")]["upper"]==.5
    assert result[("sleeping","recall")]["eligible_draws"]==0
    assert result[("sleeping","recall")]["lower"] is None


def test_metadata_missing_is_pending_not_a_historical_total(publication_run):
    folder=publication_run["folder"]
    table=read_csv(folder/"publication/tables/ST01b.csv")
    available=table.loc[table["stage"]=="Available video"].iloc[0]
    assert available["hours"]==available["known_subtotal_hours"]==""
    assert "pending" in available["status"]
    annotated=table.loc[table["stage"]=="Annotated observations"].iloc[0]
    assert annotated["hours"]=="" and "Includes Other: unknown" in annotated["detail"]
    actual=table.loc[table["stage"]=="Imported sensor labels"].iloc[0]
    assert float(actual["hours"])==pytest.approx(28/3600)


def test_all_exports_exist_and_are_offline_and_watermarked(publication_run):
    folder=publication_run["folder"];manifest=publication_run["manifest"]
    assert len(manifest["reviewer_evidence"])==32
    assert {row["reviewer_id"] for row in manifest["reviewer_evidence"]}=={f"R{i:02}" for i in range(1,33)}
    assert all(row["decision"]=="pending author review" for row in manifest["reviewer_evidence"])
    collar=next(item for item in manifest["figures"] if item["id"]=="F01")
    assert collar["source_files"]==["author_metadata/collar_orientation_source.jpg"]
    assert (folder/collar["source_files"][0]).is_file()
    assert next(item for item in manifest["figures"] if item["id"]=="F02")["status"]=="generated"
    for item in manifest["figures"]+manifest["tables"]:
        assert DEMO in item["caption"]
        for path in item["files"].values():assert (folder/path).is_file()
        if item["category"]=="table":
            assert {"csv","md","tex","html"}.issubset(item["files"])
            assert set(read_csv(folder/item["files"]["csv"])["evidence_status"])=={"synthetic demonstration"}
            assert DEMO in (folder/item["files"]["html"]).read_text()
        elif item["status"]=="generated":
            assert {"png","svg","pdf"}.issubset(item["files"])
            with Image.open(folder/item["files"]["png"]) as im:assert im.info["dpi"][0]==pytest.approx(300,abs=.1)
            assert "SYNTHETIC DEMONSTRATION" in (folder/item["files"]["svg"]).read_text()
    report=(folder/manifest["report_html"]).read_text()
    assert DEMO in report and "data:image/svg+xml;base64," in report
    assert '<script src="http' not in report and '<img src="http' not in report
    from pypdf import PdfReader
    pdf=PdfReader(folder/manifest["figure_atlas_pdf"])
    assert len(pdf.pages)>=20
    assert "SYNTHETIC DEMONSTRATION" in (pdf.pages[0].extract_text() or "")
    captions="\n".join(page.extract_text() or "" for page in pdf.pages)
    assert "Out-of-fold confusion matrices" in captions
    assert "Original manuscript Figure 1" in captions
    assert "conditional" in captions.lower()


def test_search_spaces_require_matching_analysis_source(publication_run,tmp_path):
    rows,status,reason,_=_verified_search_spaces(publication_run["folder"],["random_forest"])
    assert status=="generated" and rows
    _json(tmp_path/"software_manifest.json",{"files":{"validation_studio/engine.py":"wrong-version"}})
    rows,status,reason,_=_verified_search_spaces(tmp_path,["random_forest"])
    assert status=="pending" and "reference only" in reason


def test_camera_and_focal_totals_deduplicate_without_double_counting():
    records=[
        {"record_type":"recording_summary","video_id":"v1","animal_id":"001","video_duration_hours":2,"video_duration_unit":"camera_hours","annotated_hours":.5},
        {"record_type":"recording_summary","video_id":"v1","animal_id":"NA","video_duration_hours":2,"video_duration_unit":"camera_hours","annotated_hours":.25},
        {"record_type":"recording_summary","video_id":"v2","animal_id":"001","video_duration_hours":3,"video_duration_unit":"camera_hours","annotated_hours":1.},
        {"record_type":"behavior_summary","video_id":"v1","animal_id":"001","video_duration_hours":999,"video_duration_unit":"camera_hours","annotated_hours":999}]
    assert duration_summary(records,"video_duration_hours","camera_hours",filter_video_unit=True)["hours"]==5
    assert duration_summary(records,"annotated_hours","focal_animal_hours")["hours"]==1.75
    duplicate=dict(records[0]);records.append(duplicate)
    assert duration_summary(records,"annotated_hours","focal_animal_hours")["hours"]==1.75
    _,stages=author_facts_and_stages({"annotations":records},{},{})
    assert next(row for row in stages if row["stage"]=="Available video")["hours"]==5
    assert next(row for row in stages if row["stage"]=="Annotated observations")["hours"]==1.75


def test_conflicting_partial_and_unqualified_records_keep_pending_totals():
    records=[{"record_type":"recording_summary","video_id":"v1","animal_id":"001","video_duration_hours":2,"video_duration_unit":"camera_hours"},
             {"record_type":"recording_summary","video_id":"v2","animal_id":"NA","video_duration_hours":3,"video_duration_unit":"camera_hours"},
             {"record_type":"recording_summary","video_id":"v2","animal_id":"NA","video_duration_hours":4,"video_duration_unit":"camera_hours"}]
    value=duration_summary(records,"video_duration_hours","camera_hours",filter_video_unit=True)
    assert value["hours"] is None and value["known_subtotal_hours"]==2 and "Conflicting" in value["detail"]
    records[2]["video_id"]="v3";records[2]["video_duration_hours"]=None
    value=duration_summary(records,"video_duration_hours","camera_hours",filter_video_unit=True)
    assert value["hours"] is None and value["known_subtotal_hours"]==5
    facts,stages=author_facts_and_stages({"study":{"video_hours":185,"labelled_hours":30.4,"annotators":"two named observers","time_sync_error":"not measured","labelled_hours_includes_other":"no"}},{},{})
    row=next(row for row in stages if row["stage"]=="Available video")
    assert row["hours"] is None and row["known_subtotal_hours"]==185
    assert "pending" in row["denominator"]
    assert next(row for row in facts if row["field"]=="time_sync_error")["value"]=="not measured"
    assert "Includes Other: no" in next(row for row in stages if row["stage"]=="Annotated observations")["detail"]


def test_configuration_paths_are_not_read_as_sources(tmp_path):
    private=tmp_path/"unapproved.txt";private.write_text("not an image or sensor CSV")
    class FakeBundle:
        base=tmp_path/"output"
        def __init__(self):self.items=[]
        def pending_figure(self,*args,**kwargs):self.items.append(args)
    bundle=FakeBundle();bundle.base.mkdir()
    _source_figures(bundle,{"study":{"collar_image_path":str(private),"sensor_excerpt_csv":str(private)}},{})
    assert {row[0] for row in bundle.items}=={"F01","F02"}


@pytest.fixture(scope="module")
def campaign_run(publication_run):
    root=publication_run["root"];config=publication_run["config"]
    scenarios=[{"id":"baseline","label":"Prespecified baseline","groups":["baseline","windows","sensors"],"status":"completed","config":deepcopy(config),"artifacts_path":"scenarios/baseline","publication":publication_run["manifest"]}]
    for ident,label,group,window,feature,status in [("window-2s","2 s window","windows",2.,"combined","completed"),("sensors-acceleration","Acceleration only","sensors",1.,"acceleration","completed"),("rate-1hz","1 Hz raw sensitivity","raw_acquisition",1.,"combined","invalid")]:
        c=deepcopy(config);c["features"].update(window_seconds=window,stride_seconds=window,feature_set=feature)
        if group=="raw_acquisition":c["features"]["target_hz"]=1.
        groups = [group, "sensor_ablation"] if ident == "sensors-acceleration" else [group]
        scenarios.append({"id":ident,"label":label,"groups":groups,"status":status,"config":c,"errors":["Insufficient feature support"] if status=="invalid" else [],"artifacts_path":"scenarios/"+ident})
    native=[];class_rows=[];coverage=[];timings=[];common=[];effects=[];support=[];class_effects=[]
    for scenario in scenarios:
        if scenario["status"]!="completed":continue
        sid=scenario["id"];fields={"scenario_id":sid,"scenario_label":scenario["label"],"groups":";".join(scenario["groups"]),"status":"completed","window_seconds":scenario["config"]["features"]["window_seconds"],"target_hz":10.,"input_stage":"raw","feature_set":scenario["config"]["features"]["feature_set"],**effective_sensor_flags(scenario["config"])}
        for model in config["models"]:
            value=.75 if sid=="baseline" else .875 if sid=="window-2s" else .625
            native.append({**fields,"model":model,"n_windows":28,"n_animals":7,"accuracy":value,"macro_f1":value,"mcc":.3,"kappa":.3,"auc_ovr_macro":.8,"average_precision_macro":.8,"accuracy_ci_lower":value-.1,"accuracy_ci_upper":value+.05,"macro_f1_ci_lower":value-.1,"macro_f1_ci_upper":value+.05})
            class_rows.extend({**fields,"model":model,"class":label,"support":14 if label!="sleeping" else 0,"support_seconds":14,"precision":value if label!="sleeping" else None,"recall":value if label!="sleeping" else None,"f1":value if label!="sleeping" else None} for label in ["foraging","running","sleeping"])
            coverage.append({**fields,"model":model,"source_samples":280,"covered_samples":280 if sid=="baseline" else 240,"covered_seconds":28 if sid=="baseline" else 24,"fraction_of_source":1. if sid=="baseline" else 24/28})
            timings.extend({**fields,**row,"model":model,"phase":"evaluation"} for row in publication_run["timings"] if row["model"]==model)
            if sid=="baseline":continue
            base_value=.5 if sid=="window-2s" else .4
            delta=.2 if sid=="window-2s" else -.2
            shared={"comparison_id":sid+"-baseline","baseline_id":"baseline","scenario_id":sid,"model":model,"family":scenario["groups"][0]}
            common.extend({**shared,"side":side,"evaluated_scenario_id":evaluated,"accuracy":score,"macro_f1":score,"mcc":score,"kappa":score,"n_samples":200,"n_animals":7} for side,evaluated,score in [("baseline","baseline",base_value),("scenario",sid,base_value+delta)])
            effects.extend({**shared,"metric":metric,"estimate":delta,"lower":delta-.1,"upper":delta+.1,"valid_bootstrap_draws":20} for metric in ["accuracy","macro_f1","mcc","kappa"])
            support.append({**shared,"common_samples":200,"common_seconds":20.,"paired_eligible":True,"same_test_groups":True,"common_raw_row_sha256":"fixture"})
            class_effects.append({**shared,"class":"running","metric":"f1","estimate":delta,"lower":delta-.1,"upper":delta+.1,"valid_bootstrap_draws":20})
    for filename,rows in [("scenario_metrics.csv",native),("scenario_class_metrics.csv",class_rows),("scenario_coverage.csv",coverage),("campaign_timings.csv",timings),("common_support_metrics.csv",common),("paired_effects.csv",effects),("support_comparisons.csv",support),("paired_class_effects.csv",class_effects)]:pd.DataFrame(rows).to_csv(root/filename,index=False)
    result={"kind":"campaign","demo":True,"status":"completed","baseline_id":"baseline","scenarios":scenarios,"baseline_result":publication_run["result"],"limitations":[]}
    _json(root/"experiment_plan.json",{"scenarios":scenarios,"plan":{"temporal_windows":[1,2],"skip_invalid":True}})
    manifest=generate_campaign_publication(result,root)
    return {"folder":root,"manifest":manifest}


def test_campaign_keeps_pair_specific_baselines_and_invalid_settings(campaign_run):
    folder=campaign_run["folder"];manifest=campaign_run["manifest"]
    rows=read_csv(folder/"campaign_publication/tables/CT07.csv")
    own=rows.loc[(rows["side"]=="baseline") & (rows["model"]=="random_forest")]
    assert set(own["accuracy"].astype(float))=={.4,.5}
    effects=read_csv(folder/"campaign_publication/tables/CT10.csv")
    assert set(effects["estimate"].astype(float))=={-.2,.2}
    native=read_csv(folder/"campaign_publication/tables/CT02.csv")
    assert "rate-1hz" not in set(native["scenario_id"])
    status=read_csv(folder/"campaign_publication/tables/CT01.csv")
    assert status.loc[status["scenario_id"]=="rate-1hz","status"].iloc[0]=="invalid"
    figures={item["id"]:item for item in manifest["figures"]}
    assert figures["S13"]["status"]==figures["S17"]["status"]=="generated"
    assert figures["S15"]["status"]==figures["S18"]["status"]=="pending"
    assert "paired_eligible" in figures["S19"]["caption"]


def test_campaign_merges_baseline_paths_and_preserves_watermarks(campaign_run):
    folder=campaign_run["folder"];manifest=campaign_run["manifest"]
    figures={item["id"]:item for item in manifest["figures"]}
    assert figures["F04"]["files"]["png"].startswith("scenarios/baseline/publication/")
    assert figures["F01"]["source_files"]==["scenarios/baseline/author_metadata/collar_orientation_source.jpg"]
    assert (folder/figures["F01"]["source_files"][0]).is_file()
    assert figures["S13"]["files"]["svg"].startswith("campaign_publication/")
    assert len(manifest["reviewer_evidence"])==32
    assert len([item for item in manifest["tables"] if item["id"]=="ST99"])==1
    for item in manifest["figures"]+manifest["tables"]:
        assert DEMO in item["caption"]
        for path in item["files"].values():assert (folder/path).is_file()
    report=(folder/manifest["report_html"]).read_text()
    assert "../scenarios/baseline/publication/figures/F04.svg" in report
    assert "S13" in report and "data:image/svg+xml;base64," in report
    assert "Table 1: performance across completed prespecified configurations" in report
    from pypdf import PdfReader
    pdf=PdfReader(folder/manifest["figure_atlas_pdf"])
    assert len(pdf.pages)>len(PdfReader(folder/"scenarios/baseline/publication/figure_atlas.pdf").pages)
    content="\n".join(page.extract_text() or "" for page in pdf.pages)
    assert "Temporal-window sensitivity" in content and DEMO in content


def test_sensor_removal_tables_keep_exact_flags_effects_and_pairing(campaign_run):
    folder = campaign_run["folder"]
    native = read_csv(folder / "campaign_publication/tables/CT17.csv")
    assert set(native["scenario_id"]) == {"baseline", "sensors-acceleration"}
    reference = native.loc[native["scenario_id"] == "baseline"].iloc[0]
    removal = native.loc[native["scenario_id"] == "sensors-acceleration"].iloc[0]
    assert str(reference["include_magnetometer"]).lower() == "true"
    assert str(removal["include_magnetometer"]).lower() == "false"
    assert str(removal["include_vedba"]).lower() == "true"
    assert float(removal["accuracy"]) == .625
    effects = read_csv(folder / "campaign_publication/tables/CT18.csv")
    assert set(effects["scenario_id"]) == {"sensors-acceleration"}
    assert set(effects["estimate"].astype(float)) == {-.2}
    assert set(effects["common_raw_row_sha256"]) == {"fixture"}
    assert set(effects["common_samples"].astype(int)) == {200}
    assert all(str(value).lower() == "true" for value in effects["paired_eligible"])
    figures = {item["id"]: item for item in campaign_run["manifest"]["figures"]}
    assert all(figures[key]["status"] == "generated" for key in ["S25", "S26"])
    assert figures["S25"]["title"] == "Magnetometer removal"
    assert "CT18" in figures["S26"]["data_tables"]


def test_campaign_timing_totals_do_not_double_count_shared_work(campaign_run):
    folder=campaign_run["folder"]
    totals=read_csv(folder/"campaign_publication/tables/CT15.csv")
    own=totals.loc[(totals["scenario_id"]=="baseline") & (totals["model"]=="random_forest")].iloc[0]
    assert float(own["tuning_seconds"])==pytest.approx(1.4)
    assert float(own["fit_seconds"])==pytest.approx(2.1)
    shared=read_csv(folder/"campaign_publication/tables/CT16.csv")
    baseline=shared.loc[shared["scenario_id"]=="baseline"]
    assert len(baseline)==7
    assert baseline["preprocessing_seconds_shared"].astype(float).sum()==pytest.approx(.7)
