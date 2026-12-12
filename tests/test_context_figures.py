"""Figure counts retain meaning; importance uses recorded, signed fold values."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from validation_studio.context_figures import compact_count, plot_importance_from_csv, summarize_importance
from validation_studio.publication import _heatmap, _importance_outputs


@pytest.mark.parametrize("value,label", [
    (0,"0"),(36,"36"),(999,"999"),(1000,"1.0K"),(41236,"41.2K"),
    (999999,"1.0M"),(1234567,"1.2M"),(2000000000,"2.0B"),
    (-41236,"-41.2K"),(None,"NA"),(np.nan,"NA"),(np.inf,"NA"),
])
def test_human_count_labels(value,label):
    assert compact_count(value)==label


def test_confusion_annotation_does_not_modify_values_or_use_exponents():
    counts=np.asarray([[41236,17],[999,2000000]],dtype=np.int64)
    original=counts.copy()
    fig,axes=plt.subplots(1,2)
    try:
        _heatmap(axes[0],counts,["A","B"],["A","B"],"Counts",counts=True)
        assert [item.get_text() for item in axes[0].texts]==["41.2K","17","999","2.0M"]
        percentages=np.asarray([[99.96,.04],[np.nan,100.]])
        _heatmap(axes[1],percentages,["A","B"],["A","B"],"Row percent",percent=True)
        assert [item.get_text() for item in axes[1].texts]==["100.0","0.0","NA","100.0"]
        np.testing.assert_array_equal(counts,original)
    finally:
        plt.close(fig)


def test_signed_importance_deduplicates_macro_rows_before_fold_average():
    records=[]
    for fold,drops in [(1,[.2,-.1]),(2,[-.3,-.1])]:
        for repeat,drop in enumerate(drops):
            for label,support in [("Running",3),("Resting",3000)]:
                records.append({"model":"xgboost","fold":fold,"scope":"context_scale","family":"3s",
                                "class":label,"repeat":repeat,"macro_f1_drop":drop,"recall_drop":drop,
                                "f1_drop":drop/2,"support":support,"n_evaluated":3003})
    macro,classes=summarize_importance(records)
    assert len(macro)==2
    assert macro["repeats"].tolist()==[2,2]
    np.testing.assert_allclose(macro["mean_macro_f1_drop"],[.05,-.2])
    assert classes.loc[classes["class"]=="Running","support"].tolist()==[3,3]
    assert classes["mean_recall_drop"].min()<0


def test_importance_export_requires_actual_results(tmp_path):
    result=plot_importance_from_csv(tmp_path/"missing.csv",tmp_path)
    assert result["status"]=="unavailable"
    assert result["figures"]==[]
    assert not list(tmp_path.glob("*.png"))


def test_importance_export_preserves_negative_signed_values(tmp_path):
    rows=[]
    for fold in [1,2]:
        for scope,family in [("sensor_family","acceleration"),("context_scale","3s"),("feature","ctx_3s__vedba_mean")]:
            for label in ["Running","Vigilance"]:
                rows.append({"model":"xgboost","fold":fold,"scope":scope,"family":family,"class":label,
                             "repeat":0,"macro_f1_drop":-.02*fold,"recall_drop":-.03*fold,
                             "f1_drop":-.01*fold,"support":11,"n_evaluated":100,
                             "sampling":"full held-out"})
    csv_path=tmp_path/"importance_raw.csv"
    pd.DataFrame(rows).to_csv(csv_path,index=False)
    result=plot_importance_from_csv(csv_path,tmp_path)
    assert result["status"]=="generated"
    assert len(result["figures"])==3
    saved=pd.read_csv(tmp_path/"context_importance_fold_macro_f1.csv")
    assert (saved["mean_macro_f1_drop"]<0).all()
    for record in result["figures"]:
        for filename in record["files"].values():
            assert (tmp_path/filename).stat().st_size>1000
    assert json.loads((tmp_path/"context_importance_manifest.json").read_text())["status"]=="generated"


def test_publication_importance_tables_distinguish_scopes_and_keep_raw_values():
    class Capture:
        def __init__(self): self.tables={}
        def table(self,identifier,title,data,caption,**kwargs):
            self.tables[identifier]={"data":pd.DataFrame(data),"caption":caption}
        def pending_figure(self,*args,**kwargs): pass
    raw=pd.DataFrame([
        {"scope":"sensor_family","family":"acceleration","recall_drop":-.02},
        {"scope":"context_scale","family":"ctx_3s","recall_drop":.11},
        {"scope":"feature","family":"ctx_3s__vedba_mean","recall_drop":-.04},
    ])
    saved=raw.copy(deep=True);capture=Capture()
    _importance_outputs(capture,raw,pd.DataFrame())
    assert capture.tables["ST10"]["data"]["scope"].tolist()==["sensor_family"]
    assert capture.tables["ST10d"]["data"]["scope"].tolist()==["context_scale","feature"]
    assert capture.tables["ST10d"]["data"]["recall_drop"].tolist()==[.11,-.04]
    assert "uniform held-out subsample" in capture.tables["ST10d"]["caption"]
    pd.testing.assert_frame_equal(raw,saved)
    legacy=Capture();_importance_outputs(legacy,raw.iloc[:1].drop(columns="scope"),pd.DataFrame())
    assert len(legacy.tables["ST10"]["data"])==1
    assert "ST10d" not in legacy.tables
