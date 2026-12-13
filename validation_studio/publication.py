"""Publication-ready reviewer figures and exact tables from completed runs.

No model is fitted here. Scores, intervals and timings are read from recorded
artifacts; optional class intervals resample animals' fixed OOF confusion counts.
Author facts, source photographs and signal excerpts are never fabricated.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import math
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .publication_support import (COLORS, STYLE, UNCERTAINTY, PublicationBundle,
    clean, display, number, numeric, read_csv, read_json, sha)
from .context_figures import compact_count


def _flatten(value, prefix=""):
    rows = []
    if isinstance(value, dict):
        for key, item in value.items():
            rows.extend(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            rows.extend(_flatten(item, f"{prefix}[{index}]"))
    else:
        rows.append({"field": prefix, "value": value})
    return rows


def _records(value):
    return value if isinstance(value, list) else []


def _reconstructed_clock(audit, config=None):
    return ((config or {}).get("timestamp_policy") == "uniform_within_second" or
            audit.get("config", {}).get("timestamp_policy") == "uniform_within_second" or
            audit.get("summary", {}).get("timestamp_policy") == "uniform_within_second")


def _duration_basis_note(audit, config=None):
    return ("Sensor durations sum each retained source row's 1/n-second share of its animal/session/source-second bucket. These are reconstructed durations under an assumed within-second clock, not measured elapsed or video-observation hours."
            if _reconstructed_clock(audit, config) else
            "Sensor durations derive from recorded sample counts and the declared sampling rate; they are not equivalent video-observation hours.")


def _classes(result):
    output = []
    for record in result.get("models", result.get("metrics", {})).values():
        for item in record.get("pooled", {}).get("per_class", []):
            if item["label"] not in output:
                output.append(item["label"])
    return output


def _heatmap(ax, matrix, rows, columns, title, *, percent=False, counts=False, cmap="Blues", annotate=True):
    data = np.asarray([[number(x) for x in row] for row in matrix], dtype=float)
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad("#e7e9eb")
    extent = max(float(np.nanmax(np.abs(data))), 1e-12) if cmap == "RdBu_r" and np.isfinite(data).any() else None
    view = ax.imshow(np.ma.masked_invalid(data), aspect="auto", interpolation="nearest", cmap=palette,
                     vmin=-extent if extent is not None else 0 if percent else None,
                     vmax=extent if extent is not None else 100 if percent else None)
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title(title)
    if annotate and data.size <= 200:
        finite = data[np.isfinite(data)]
        threshold = (finite.max() + finite.min()) / 2 if finite.size else 0
        for i in range(len(rows)):
            for j in range(len(columns)):
                value = data[i, j]
                label = ("NA" if not np.isfinite(value) else f"{value:.1f}" if percent
                         else compact_count(value) if counts else f"{value:.3g}")
                ax.text(j, i, label, ha="center", va="center", fontsize=7,
                        color="white" if np.isfinite(value) and value > threshold and cmap == "Blues" else "#243b45")
    return view


def _class_bootstrap(oof, labels, repeats, seed):
    """Fast cluster resampling using per-animal confusion tensors, no refitting."""
    if oof.empty or repeats < 2:
        return {}
    animals = sorted(oof["animal_id"].unique())
    if len(animals) < 2:
        return {}
    label_index, animal_index = {v:i for i,v in enumerate(labels)}, {v:i for i,v in enumerate(animals)}
    cube = np.zeros((len(animals), len(labels), len(labels)), dtype=np.int64)
    for animal, actual, predicted in oof[["animal_id", "label", "prediction"]].itertuples(index=False, name=None):
        if actual in label_index and predicted in label_index:
            cube[animal_index[animal], label_index[actual], label_index[predicted]] += 1
    rng = np.random.default_rng(seed)
    weights = np.zeros((repeats, len(animals)), dtype=np.int64)
    for i in range(repeats):
        weights[i] = np.bincount(rng.integers(0, len(animals), len(animals)), minlength=len(animals))
    samples = (weights @ cube.reshape(len(animals), -1)).reshape(repeats, len(labels), len(labels))
    true = samples.sum(axis=2).astype(float)
    called = samples.sum(axis=1).astype(float)
    tp = np.diagonal(samples, axis1=1, axis2=2).astype(float)
    output = {}
    for metric, numerator, denominator in [("precision", tp, called), ("recall", tp, true), ("f1", 2*tp, true+called)]:
        values = np.divide(numerator, denominator, out=np.full_like(tp, np.nan), where=(denominator > 0) & (true > 0))
        for i, label in enumerate(labels):
            finite = values[:, i][np.isfinite(values[:, i])]
            output[(label, metric)] = {"lower": float(np.quantile(finite, .025)) if len(finite) >= 2 else None,
                "upper": float(np.quantile(finite, .975)) if len(finite) >= 2 else None,
                "eligible_draws": len(finite), "requested_draws": repeats}
    return output


def _search_spaces(models):
    from .engine import _suggest_params
    class Recorder:
        def __init__(self): self.rows = []
        def suggest_int(self, name, low, high, **kw):
            self.rows.append({"parameter": name, "distribution": "integer", "low": low, "high": high, **kw}); return low
        def suggest_float(self, name, low, high, **kw):
            self.rows.append({"parameter": name, "distribution": "float", "low": low, "high": high, **kw}); return low
        def suggest_categorical(self, name, choices):
            self.rows.append({"parameter": name, "distribution": "categorical", "choices": list(choices)}); return choices[0]
    rows = []
    for model in models:
        trial = Recorder()
        _suggest_params(trial, model)
        rows.extend({"model": model, **item} for item in trial.rows)
    return rows


def _verified_search_spaces(root, models):
    """Do not relabel today's search function as an unverified historical fact."""
    candidates = [root / "software_manifest.json"]
    if root.parent.name == "scenarios":
        candidates.append(root.parent.parent / "software_manifest.json")
    expected = None
    source = "software_manifest.json"
    for path in candidates:
        expected = read_json(path, {}).get("files", {}).get("validation_studio/engine.py")
        if expected:
            source = str(path.relative_to(root)) if path.is_relative_to(root) else "../../software_manifest.json"
            break
    matched = expected == sha(Path(__file__).with_name("engine.py")) if expected else False
    scope = "Run engine checksum verified against recorded source manifest" if matched else "Current engine reference only; original run engine checksum absent or different"
    rows = [{**row, "provenance": scope} for row in _search_spaces(models)]
    return rows, ("generated" if matched else "pending"), scope, source


def _workflow(bundle, config, result):
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
    boxes = {
        "input": (3.5, 6.65, 3, .85, f"Identified sensor records\n{result.get('summary',{}).get('animal_count','?')} animals / input: {config.get('input_stage','unknown')}"),
        "train": (.5, 4.9, 3.7, .9, "Outer training animals / blocks\nPartition-local signal processing"),
        "test": (5.8, 4.9, 3.7, .9, "Held-out animals / blocks\nPartition-local signal processing"),
        "inner": (.5, 3.1, 3.7, 1.1, f"Grouped inner validation\n{config.get('tuning',{}).get('trials','?')} trials per selected algorithm\nNo outer scores in tuning"),
        "fit": (.5, 1.5, 3.7, .85, "Refit on outer training data\nTraining-only feature transforms"),
        "predict": (5.8, 1.5, 3.7, .85, "Predict held-out records once\nKeep labels and IDs for evaluation"),
        "report": (3.5, .05, 3, .8, "OOF metrics and support\nConditional animal uncertainty")}
    for key, (x,y,w,h,label) in boxes.items():
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.10", facecolor="#e6f0f2" if key != "test" else "#fff1df", edgecolor="#6e939f"))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=9)
    for a,b in [("input","train"),("input","test"),("train","inner"),("inner","fit"),("test","predict"),("fit","predict"),("fit","report"),("predict","report")]:
        x,y,w,h,_=boxes[a]; X,Y,W,H,_=boxes[b]
        start=(x+w/2,y) if a != "fit" or b != "predict" else (x+w,y+h/2)
        end=(X+W/2,Y+H) if b != "predict" or a != "fit" else (X,Y+H/2)
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=12,color="#577683",connectionstyle="arc3,rad=0"))
    fig.suptitle("Validation and model-selection workflow", weight="bold", y=.98)
    bundle.figure("F05", "Validation workflow", fig,
        "Recorded workflow for this run. Animal identifiers and labels are excluded from predictors. Signal processing and learned transformations respect evaluation partitions. Outer test scores do not select hyperparameters; choosing temporal configurations after seeing these scores would still require a new independent test. Blocked-time mode evaluates new periods within represented animals, not necessarily new animals.",
        reviewers=[2,3,4,8,9,28], category="main", sources=["config.json","split_manifest.csv"], tables=["ST05","ST13"])


def _author_outputs(bundle, metadata, audit, config):
    from .publication_metadata import author_facts_and_stages
    animals, annotations = _records(metadata.get("animals")), _records(metadata.get("annotations"))
    facts, rows = author_facts_and_stages(metadata, audit, config)
    bundle.table("ST01", "Observation selection, annotation and synchronization facts", facts,
        "Author facts are separate from computed sensor coverage. Camera-hours and focal-animal hours can have different denominators. Missing entries are not inferred from the historical 185-h/30.4-h statements.",
        reviewers=[12,14,20,32], sources=metadata.get("source_files", []), status="pending" if any(r["status"].startswith("pending") for r in facts) else "generated",
        reason="Complete source observation and annotation records where pending.")
    bundle.table("ST03", "Individual, cohort and deployment metadata", animals,
        "One row per supplied animal/deployment record. Metadata do not become predictors. Empty records remain pending; no site, sex, date or collar assignment is invented.", reviewers=[12,13,15,17,32], sources=metadata.get("source_files", []), status="generated" if animals else "pending")
    bundle.table("ST19", "Annotation metadata and measured observer agreement", annotations,
        "Supplied annotation records, including record type and explicit duration denominator. Do not sum repeated recording-level hours across behavior-summary rows. Agreement and timing uncertainty require actual measurement.", reviewers=[12,13,20], sources=metadata.get("source_files", []), status="generated" if annotations else "pending")
    bundle.table("ST01b", "Coverage stages and their distinct denominators", rows,
        "These stages do not imply a subtractable loss funnel. Only recording_summary rows contribute author-record totals: camera-hours are deduplicated by video_id and focal-animal hours by (video_id, animal_id). Conflicting or partial records retain a known subtotal and a pending total. Behavior-summary rows are never added again. " + _duration_basis_note(audit, config) + " Transition-window exclusions occur later.", reviewers=[12,18,20], sources=["audit.json"] + metadata.get("source_files", []))
    fig, ax = plt.subplots(figsize=(11,max(6.8,len(rows)*.95))); ax.axis("off")
    height=.85/max(1,len(rows))
    for i,row in enumerate(rows):
        y=.94-(i+1)*height; value=row["hours"]; name=row["stage"]; unit=row["denominator"]
        ax.add_patch(FancyBboxPatch((.04,y),.92,height*.77,transform=ax.transAxes,boxstyle="round,pad=.012",facecolor="#e8f0f2" if np.isfinite(number(value)) else "#fff2dd",edgecolor="#b5c8cd"))
        text = f"{name}: {number(value):.4g} h" if np.isfinite(number(value)) else f"{name}: total pending"
        if not np.isfinite(number(value)) and np.isfinite(number(row.get("known_subtotal_hours"))):
            text += f" (known subtotal {number(row['known_subtotal_hours']):.4g} h)"
        ax.text(.065,y+height*.48,text,transform=ax.transAxes,fontsize=11,weight="bold")
        ax.text(.065,y+height*.15,str(unit).replace("_"," "),transform=ax.transAxes,fontsize=9,color="#536975")
    ax.set_title("Observation and analysis coverage",pad=12,weight="bold")
    bundle.figure("S01", "Coverage stages with explicit pending facts", fig,
        "Available author facts and computed sensor coverage are shown without inventing an exclusion rate. " + _duration_basis_note(audit, config) + " Different denominators must be reconciled by the author team. This diagram is a reporting checklist, not a demonstrated flow of equivalent observation units.", reviewers=[12,14,18,20], sources=["audit.json"], tables=["ST01","ST01b","ST19"])


def _source_figures(bundle, metadata, config):
    study = metadata.get("study", {}) or {}
    def source_name(value):
        path=Path(value).resolve()
        return path.relative_to(bundle.base).as_posix() if path.is_relative_to(bundle.base) else str(path)
    # Paths inside imported study configuration are documentary text, never file-read instructions.
    image_path = metadata.get("collar_image_path")
    if image_path and Path(image_path).is_file():
        fig, ax = plt.subplots(figsize=(10,6)); ax.imshow(plt.imread(image_path)); ax.axis("off")
        caption = str(metadata.get("collar_image_source") or "Author-supplied collar image.") + " " + str(study.get("collar_image_caption") or "Verify sensor position and axis labels against calibration records and every deployment before submission.")
        bundle.figure("F01", "Collar mounting and sensor orientation", fig, caption, category="main", reviewers=[15,17,32], sources=[source_name(image_path)])
    else:
        bundle.pending_figure("F01", "Collar mounting and sensor orientation (original Fig. 1)",
            "Requires an author-approved photograph or drawing with verified sensor mounting and axis convention. No generic collar geometry is substituted for the study equipment.", category="main", reviewers=[15,17,32])
    automatic = bundle.base / "sensor_excerpt.csv"
    csv_path = metadata.get("sensor_excerpt_csv") or (str(automatic) if automatic.is_file() else None)
    if not csv_path or not Path(csv_path).is_file():
        bundle.pending_figure("F02", "Labeled signal example (original Fig. 2)", "Requires a source sensor excerpt and its synchronized behavior labels. The out-of-fold feature table cannot reconstruct raw signals.", category="main", reviewers=[5,12,17,20,28]); return
    reconstructed_excerpt = config.get("timestamp_policy") == "uniform_within_second" and Path(csv_path).resolve() == automatic.resolve()
    timing_note = ("The plotted subsecond times are user-authorized t+rank/n reconstructions using actual source-second row counts and original within-bucket order; the horizontal scale is an assumed clock, not measured acquisition timing. Repeated source records and labels are retained. "
                   if reconstructed_excerpt else
                   "This run uses within-second reconstruction; the timing provenance of this separately supplied excerpt requires author verification. " if config.get("timestamp_policy") == "uniform_within_second" else "")
    from .engine import _csv_info
    info = _csv_info(csv_path)
    frame = pd.read_csv(csv_path, sep=info["delimiter"], encoding=info["encoding"], dtype=str, keep_default_na=False, nrows=5000)
    m = ({"animal_id":"animal_id","session":"session_id","timestamp":"timestamp","label":"behavior",
          **{key:key for key in ["acc_x","acc_y","acc_z","mag_x","mag_y","mag_z"]}} if Path(csv_path).resolve()==automatic.resolve() else config.get("columns", {}))
    for field in ["animal_id", "session"]:
        column=m.get(field)
        if column in frame and not frame.empty:
            frame=frame.loc[frame[column] == frame[column].iloc[0]]
    frame=frame.head(600).copy()
    if frame.empty:
        bundle.pending_figure("F02", "Labeled signal example", "The provided excerpt has no usable records.", category="main", reviewers=[5,20]); return
    if m.get("timestamp") in frame:
        stamp = frame[m["timestamp"]]
    elif m.get("date") in frame and m.get("time") in frame:
        stamp = frame[m["date"]] + " " + frame[m["time"]]
    else:
        bundle.pending_figure("F02", "Labeled signal example", "No mapped timestamp or Date + Time fields are available in the excerpt.", category="main", reviewers=[5,20]); return
    ts = pd.to_datetime(stamp, errors="coerce", utc=True, dayfirst=True, format="mixed" if Path(csv_path).resolve()==automatic.resolve() else config.get("timestamp_format") or "mixed")
    elapsed=(ts-ts.iloc[0]).dt.total_seconds()
    if ts.isna().any() or elapsed.duplicated().any():
        # Do not silently manufacture subsecond timing for an illustrative plot.
        bundle.pending_figure("F02", "Labeled signal example", "The excerpt needs verified subsecond timestamps before plotting; no timing was invented.", category="main", reviewers=[5,20]); return
    selected=[m.get(k) for k in ["acc_x","acc_y","acc_z","mag_x","mag_y","mag_z"] if m.get(k) in frame]
    table=frame[[c for c in [m.get("animal_id"),m.get("session"),m.get("label")]+selected if c in frame]].copy()
    table.insert(0,"timestamp",ts.astype(str).to_numpy());table.insert(1,"elapsed_seconds",elapsed.to_numpy())
    bundle.table("ST18", "Exact plotted signal excerpt", table, "First identified animal/session excerpt, limited to 600 imported records. " + timing_note + "Input processing stage is retained; these signals are not described as raw unless provenance supports that.", reviewers=[5,17,20], sources=[source_name(csv_path)])
    fig,axes=plt.subplots(3,1,figsize=(12,7),sharex=True,gridspec_kw={"height_ratios":[2,2,1]})
    for axis,keys,title in [(axes[0],["acc_x","acc_y","acc_z"],"Acceleration input"),(axes[1],["mag_x","mag_y","mag_z"],"Magnetometer input")]:
        for i,key in enumerate(keys):
            if m.get(key) in frame:
                axis.plot(elapsed,pd.to_numeric(frame[m[key]],errors="coerce"),lw=.9,label=m[key],color=COLORS[i])
        axis.set_ylabel(title)
        if axis.lines:axis.legend(fontsize=8,loc="upper right")
        else:axis.text(.5,.5,"Channels unavailable in this input",transform=axis.transAxes,ha="center",color="#65757e")
        axis.grid(alpha=.15)
    if m.get("label") in frame:
        labels=list(dict.fromkeys(frame[m["label"]]));codes=[labels.index(v) for v in frame[m["label"]]]
        axes[2].step(elapsed,codes,where="post",color=COLORS[0]);axes[2].set_yticks(range(len(labels)),labels)
    else: axes[2].text(.5,.5,"Behavior labels unavailable",transform=axes[2].transAxes,ha="center")
    axes[2].set_xlabel("Reconstructed elapsed time (s)" if reconstructed_excerpt else "Elapsed time (s)");axes[2].set_ylabel("Observed label");fig.tight_layout(rect=(0,.06,1,.95))
    fig.suptitle("Input signal and annotation example",weight="bold")
    bundle.figure("F02", "Labeled signal example", fig, "Imported input excerpt from one animal/session. " + timing_note + "Sensor units and upstream processing require the supplied acquisition metadata. The label trace illustrates synchronization inputs; it does not measure annotation agreement or model accuracy. The historical DDMT screenshot and its VeDBA trace are not reconstructed from this excerpt.",category="main",reviewers=[5,12,17,20,28],sources=[source_name(csv_path)],tables=["ST18"])


def _support_outputs(bundle, audit, folds, fold_metrics, predictions):
    reconstructed = _reconstructed_clock(audit)
    duration_note = _duration_basis_note(audit)
    coverage=pd.DataFrame(audit.get("coverage", []))
    if not coverage.empty:
        coverage["hours"]=numeric(coverage,"seconds")/3600
        bundle.table("ST04", "Sensor duration, animal and annotation-run support by class", coverage,
            "Input sample counts and durations before feature-window exclusion. " + duration_note + " 'Bouts' are contiguous annotation label runs, not verified independent biological episodes.", reviewers=[12,13,14,18],sources=["audit.json"])
        matrix=coverage.pivot(index="animal_id",columns="label",values="hours")
        # A missing animal/class combination is an observed zero only when the audit covers that animal.
        matrix=matrix.fillna(0)
        fig,ax=plt.subplots(figsize=(max(9,len(matrix.columns)*1.1),max(4.5,len(matrix)*.5)))
        im=_heatmap(ax,matrix.to_numpy(),matrix.index.tolist(),matrix.columns.tolist(),"Labeled sensor duration by animal and class")
        fig.colorbar(im,ax=ax,label="Reconstructed label duration (h)" if reconstructed else "Configured-rate label duration (h)",fraction=.03);fig.tight_layout(rect=(0,.05,1,1))
        bundle.figure("S02", "Animal-by-class coverage",fig,"Complete audit counts of imported labeled sensor observations. " + duration_note + " Zero denotes an observed absence in the audited input, not missing author metadata. This is annotation coverage, not an unbiased natural activity budget.",reviewers=[12,13,14],sources=["audit.json"],tables=["ST04"])
    else:
        bundle.table("ST04","Animal-by-class sensor support",[],"Coverage audit is unavailable.",reviewers=[12,13,14],status="pending")
        bundle.pending_figure("S02","Animal-by-class coverage","Requires the dataset coverage audit.",reviewers=[12,13])
    cls=pd.DataFrame(audit.get("classes", []))
    if not cls.empty:
        fig,axes=plt.subplots(1,3,figsize=(13,5.5),sharey=True)
        order=cls["label"].tolist()
        for ax,column,label,scale in [(axes[0],"seconds","Reconstructed labeled hours" if reconstructed else "Configured-rate labeled hours",1/3600),(axes[1],"animals","Contributing animals",1),(axes[2],"bouts","Annotation label runs",1)]:
            ax.barh(order,numeric(cls,column)*scale,color=COLORS[0]);ax.set_xlabel(label);ax.grid(axis="x",alpha=.15)
        axes[0].invert_yaxis();fig.suptitle("Class support in the imported data",weight="bold");fig.tight_layout(rect=(0,.06,1,.95))
        bundle.figure("S03","Class duration and replication",fig,duration_note + " Animal counts and contiguous annotation runs describe observed support; label-run counts are not proof of statistical independence.",reviewers=[12,13,14,18],sources=["audit.json"],tables=["ST04"])
    fold_rows=[]
    for f in folds:
        base={k:f.get(k) for k in ["fold","train_rows","test_rows","gap_rows","train_windows","test_windows","train_animals","test_animals","train_classes","test_classes","missing_training_classes"]}
        fold_rows.append({**base,"train_class_windows":f.get("train_class_windows"),"test_class_windows":f.get("test_class_windows"),
                          "retained_train_seconds":f.get("retained_train_seconds"),"retained_test_seconds":f.get("retained_test_seconds")})
    bundle.table("ST05","Outer training and test support",fold_rows,"Raw partition counts and recorded feature-window counts. Class-window counts remain missing when they were not recorded; they are never reconstructed from an incompatible validation split.",reviewers=[2,3,4,8,13],sources=["split_summary.json","split_manifest.csv"])
    if fold_rows:
        frame=pd.DataFrame(fold_rows);fig,ax=plt.subplots(figsize=(10,5))
        x=np.arange(len(frame))
        for j,(key,label) in enumerate([("train_rows","Training rows"),("test_rows","Test rows"),("gap_rows","Embargo rows")]):
            ax.bar(x+(j-1)*.25,numeric(frame,key),width=.25,label=label,color=COLORS[j])
        ax.set_xticks(x,[str(v) for v in frame["fold"]]);ax.set_xlabel("Outer fold");ax.set_ylabel("Recorded sensor rows");ax.legend();ax.grid(axis="y",alpha=.15);fig.tight_layout(rect=(0,.05,1,1))
        bundle.figure("S04","Fold support and boundary exclusions",fig,"Counts are taken from the actual split manifests/summaries. Training partitions overlap across outer folds; these bars do not represent independent replicate datasets.",reviewers=[2,3,4,13],sources=["split_summary.json"],tables=["ST05"])
    fm=[];fc=[]
    for item in fold_metrics:
        metrics=item.get("metrics",{})
        fm.append({"model":item.get("model"),"fold":item.get("fold"),"inner_selection_score":item.get("inner_score"),"selected_params":item.get("selected_params"),**{k:v for k,v in metrics.items() if not isinstance(v,(dict,list))}})
        fc.extend({"model":item.get("model"),"fold":item.get("fold"),**row} for row in metrics.get("per_class",[]))
    bundle.table("ST08","Outer-fold metrics and selected parameters",fm,"Outer test estimates are separate from the inner model-selection score. Missing metrics are undefined, not zero.",reviewers=[2,3,8,13,22],sources=["metrics_folds.json"])
    bundle.table("ST08b","Behavior-specific support and performance in each outer fold",fc,"Per-class metrics for every recorded outer model/fold. Rare classes absent from a test fold have undefined class-specific rates.",reviewers=[2,13,22],sources=["metrics_folds.json"])


def _metric_outputs(bundle, result, config, predictions):
    models=result.get("models",result.get("metrics",{}))
    summary=[];classes=[];animals=[];animal_classes=[];confusion=[]
    for mi,(model,record) in enumerate(models.items()):
        pooled=record.get("pooled",{})
        row={"model":model,"window_seconds":config.get("features",{}).get("window_seconds"),"target_hz":config.get("features",{}).get("target_hz"),
             **{k:v for k,v in pooled.items() if not isinstance(v,(list,dict))}}
        for metric,interval in record.get("bootstrap",{}).get("intervals",{}).items():
            row[metric+"_ci_lower"]=interval.get("lower");row[metric+"_ci_upper"]=interval.get("upper")
        summary.append(row)
        own=predictions.loc[predictions["model"]==model] if not predictions.empty and "model" in predictions else pd.DataFrame()
        labels=[v["label"] for v in pooled.get("per_class",[])]
        intervals=_class_bootstrap(own,labels,int(config.get("uncertainty",{}).get("bootstrap_repeats",0)),int(config.get("validation",{}).get("seed",42))+mi)
        for item in pooled.get("per_class",[]):
            row={"model":model,**item}
            for metric in ["precision","recall","f1"]:
                ci=intervals.get((item["label"],metric),{})
                row[metric+"_ci_lower"]=ci.get("lower") if item.get(metric) is not None else None;row[metric+"_ci_upper"]=ci.get("upper") if item.get(metric) is not None else None
                row[metric+"_eligible_bootstrap_draws"]=ci.get("eligible_draws")
            classes.append(row)
        for item in record.get("per_animal",[]):
            animals.append({"model":model,**{k:v for k,v in item.items() if not isinstance(v,(list,dict))}})
            animal_classes.extend({"model":model,"animal_id":item.get("animal_id"),**r} for r in item.get("per_class",[]))
        cm=pooled.get("confusion_matrix",{});names=cm.get("labels",[])
        for i,actual in enumerate(names):
            for j,predicted in enumerate(names):
                count=cm.get("matrix",[])[i][j]
                rowtotal=sum(cm["matrix"][i])
                confusion.append({"model":model,"true_class":actual,"predicted_class":predicted,"count":count,"row_percent":count/rowtotal*100 if rowtotal else None,"true_class_support":rowtotal})
    bundle.table("T01","Overall model performance and accuracy intervals (Table 1 constituent)",summary,
        "Current configuration only. A complete duration/rate comparison requires the planned campaign. Accuracy is correct predictions divided by all retained test windows; pooled results weight animals by their window counts. "+UNCERTAINTY,
        reviewers=[8,9,10,14,21,22,26,27],sources=["metrics_summary.json","config.json"])
    class_frame=pd.DataFrame(classes)
    bundle.table("ST06","Held-out class metrics, support and conditional intervals",class_frame,
        "Precision, recall, F1, one-versus-rest AUC and average precision are reported with actual test support. Class intervals use animal-cluster resampling of fixed OOF confusion counts; draws with undefined denominators are omitted and eligible draw counts are given. They are descriptive, unadjusted intervals, not simultaneous inference. "+UNCERTAINTY,
        reviewers=[10,13,18,22,26],sources=["metrics_summary.json","predictions_oof.csv"])
    bundle.table("ST07","Performance for each held-out animal",animals,"Animal-specific estimates show heterogeneity; these observations do not become seven independent site replicates.",reviewers=[2,10,13,15,22],sources=["metrics_summary.json"])
    bundle.table("ST07b","Animal-by-class performance and support",animal_classes,"Class rates are undefined when a class is not observed or no positive predictions support precision. Inspect rare-class contributions rather than only pooled accuracy.",reviewers=[10,13,15,22],sources=["metrics_summary.json"])
    bundle.table("ST15","Confusion matrices: exact counts and row percentages",confusion,"Rows are true labels; columns are model predictions. Row percentages use the true-class count as denominator. Empty true classes have undefined percentages.",reviewers=[10,13,18,21,22,26],sources=["metrics_summary.json"])
    available=[(m,r) for m,r in models.items() if r.get("pooled",{}).get("confusion_matrix",{}).get("labels")]
    if available:
        fig,axes=plt.subplots(len(available),2,figsize=(13,5.2*len(available)),squeeze=False)
        for i,(model,record) in enumerate(available):
            cm=record["pooled"]["confusion_matrix"];counts=np.asarray(cm["matrix"],float);den=counts.sum(axis=1,keepdims=True)
            pct=np.divide(counts*100,den,out=np.full_like(counts,np.nan),where=den>0)
            _heatmap(axes[i,0],counts,cm["labels"],cm["labels"],f"{model}: counts",counts=True)
            _heatmap(axes[i,1],pct,cm["labels"],cm["labels"],f"{model}: row percent",percent=True)
            for ax in axes[i]: ax.set_xlabel("Predicted class");ax.set_ylabel("True class")
        fig.tight_layout(rect=(0,.04,1,1))
        bundle.figure("F04","Out-of-fold confusion matrices",fig,"Count and row-normalized confusion matrices for the selected models on their held-out observations. Figure counts use compact one-decimal K/M labels at 1,000 and above; exact numeric counts remain in ST15. Row percentages use one decimal and are not precision. Scores are conditional on the recorded Other and transition-window policies.",category="main",reviewers=[10,13,18,21,22,26],sources=["metrics_summary.json"],tables=["ST15"])
    if not class_frame.empty:
        labels=list(dict.fromkeys(class_frame["label"]));fig,axes=plt.subplots(1,3,figsize=(14,max(5,len(labels)*.42)),sharey=True)
        for ax,metric in zip(axes,["precision","recall","f1"]):
            for mi,model in enumerate(models):
                sub=class_frame.loc[class_frame["model"]==model].set_index("label").reindex(labels)
                y=np.arange(len(labels))+(mi-(len(models)-1)/2)*.15
                values=numeric(sub,metric).to_numpy();ax.scatter(values,y,label=model,s=28,color=COLORS[mi])
                for yy,lo,hi in zip(y,numeric(sub,metric+"_ci_lower"),numeric(sub,metric+"_ci_upper")):
                    if np.isfinite(lo) and np.isfinite(hi):ax.hlines(yy,lo,hi,color=COLORS[mi],alpha=.65,lw=1.2)
            ax.set_xlim(-.03,1.03);ax.set_xlabel(metric.replace("f1","F1").title());ax.grid(axis="x",alpha=.2)
        axes[0].set_yticks(range(len(labels)),labels);axes[0].invert_yaxis();axes[-1].legend(fontsize=8);fig.tight_layout(rect=(0,.06,1,.95));fig.suptitle("Class-specific held-out performance",weight="bold")
        bundle.figure("F06","Class-specific precision, recall and F1",fig,"Points are pooled OOF class metrics; lines, where available, are conditional 95% animal-cluster bootstrap intervals. Missing points/intervals remain undefined, not zero. "+UNCERTAINTY,category="main",reviewers=[10,13,18,22,26],sources=["metrics_summary.json","predictions_oof.csv"],tables=["ST06"])
        rare=class_frame.loc[class_frame["label"].str.casefold().isin(["running","trotting","sleeping"])].copy()
        if not rare.empty:
            fig,ax=plt.subplots(figsize=(10,max(4,len(rare)*.55)))
            for j,metric in enumerate(["precision","recall","f1"]):
                y=np.arange(len(rare))+(j-1)*.17;ax.scatter(numeric(rare,metric),y,color=COLORS[j],label=metric,s=28)
                for yy,lo,hi in zip(y,numeric(rare,metric+"_ci_lower"),numeric(rare,metric+"_ci_upper")):
                    if np.isfinite(lo) and np.isfinite(hi):ax.hlines(yy,lo,hi,color=COLORS[j],alpha=.6)
            ax.set_yticks(range(len(rare)),[f"{r.model} / {r.label} (n={r.support})" for r in rare.itertuples()]);ax.invert_yaxis();ax.set_xlim(-.03,1.03);ax.set_xlabel("Held-out score");ax.legend();ax.grid(axis="x",alpha=.2);fig.tight_layout(rect=(0,.06,1,1))
            bundle.figure("S06","Rare behavior performance and uncertainty",fig,"Running, trotting and sleeping are shown when present in the actual retained label set. Support n counts test windows, not independent animals. Intervals are conditional on fixed predictions and omit undefined resamples. "+UNCERTAINTY,reviewers=[10,13,18,22],sources=["metrics_summary.json","predictions_oof.csv"],tables=["ST06","ST07b"])
        else:bundle.pending_figure("S06","Rare behavior performance","No running, trotting or sleeping class occurs in the recorded model output.",reviewers=[10,13])
    animal_frame=pd.DataFrame(animals)
    if not animal_frame.empty:
        ids=list(dict.fromkeys(animal_frame["animal_id"]));fig,axes=plt.subplots(1,2,figsize=(12,max(4,len(ids)*.45)),sharey=True)
        for ax,metric in zip(axes,["accuracy","macro_f1"]):
            for mi,model in enumerate(models):
                sub=animal_frame.loc[animal_frame["model"]==model].set_index("animal_id").reindex(ids)
                ax.scatter(numeric(sub,metric),np.arange(len(ids))+(mi-(len(models)-1)/2)*.14,label=model,color=COLORS[mi])
            ax.set_xlim(-.03,1.03);ax.set_xlabel(metric.replace("_"," "));ax.grid(axis="x",alpha=.2)
        axes[0].set_yticks(range(len(ids)),ids);axes[0].invert_yaxis();axes[1].legend(fontsize=8);fig.tight_layout(rect=(0,.06,1,1))
        bundle.figure("S05","Variation among held-out animals",fig,"Each point describes observed held-out predictions for one animal. No per-animal confidence interval is manufactured from correlated windows. Cohort/site metadata are needed to interpret differences.",reviewers=[2,10,13,15,22],sources=["metrics_summary.json"],tables=["ST07"])
    return class_frame


def _probability_outputs(bundle, predictions, probability_columns):
    if predictions.empty or not probability_columns:
        for ident,title in [("S07","One-versus-rest ROC curves"),("S08","Precision-recall curves")]:bundle.pending_figure(ident,title,"Requires held-out class probabilities and their exact class mapping.",reviewers=[10,22])
        return
    models=list(dict.fromkeys(predictions["model"]));roc_rows=[];pr_rows=[]
    fig_roc,axes_r=plt.subplots(1,len(models),figsize=(6*len(models),5),squeeze=False)
    fig_pr,axes_p=plt.subplots(1,len(models),figsize=(6*len(models),5),squeeze=False)
    for mi,model in enumerate(models):
        sub=predictions.loc[predictions["model"]==model]
        for ci,(column,label) in enumerate(probability_columns.items()):
            if column not in sub:continue
            y=(sub["label"]==label).to_numpy();scores=numeric(sub,column).to_numpy();mask=np.isfinite(scores)
            if mask.sum()==0 or len(np.unique(y[mask]))<2:continue
            fpr,tpr,threshold=roc_curve(y[mask],scores[mask],drop_intermediate=False)
            precision,recall,pr_threshold=precision_recall_curve(y[mask],scores[mask])
            ix=np.unique(np.linspace(0,len(fpr)-1,min(len(fpr),2000)).astype(int))
            roc_rows.extend({"model":model,"class":label,"false_positive_rate":fpr[j],"true_positive_rate":tpr[j],"threshold":threshold[j] if np.isfinite(threshold[j]) else None,"full_curve_index":j,"full_curve_point_count":len(fpr)} for j in ix)
            axes_r[0,mi].plot(fpr[ix],tpr[ix],label=label,color=COLORS[ci%len(COLORS)],lw=1.2)
            ix=np.unique(np.linspace(0,len(recall)-1,min(len(recall),2000)).astype(int))
            pr_rows.extend({"model":model,"class":label,"precision":precision[j],"recall":recall[j],"threshold":pr_threshold[j] if j<len(pr_threshold) else None,"prevalence":float(y[mask].mean()),"full_curve_index":j,"full_curve_point_count":len(recall)} for j in ix)
            axes_p[0,mi].plot(recall[ix],precision[ix],label=label,color=COLORS[ci%len(COLORS)],lw=1.2)
        for ax in [axes_r[0,mi],axes_p[0,mi]]:ax.set_xlim(0,1.02);ax.set_ylim(0,1.03);ax.set_title(model);ax.grid(alpha=.15);ax.legend(fontsize=7,loc="lower left")
        axes_r[0,mi].plot([0,1],[0,1],"--",color="#999",lw=.8);axes_r[0,mi].set_xlabel("False-positive rate");axes_r[0,mi].set_ylabel("True-positive rate")
        axes_p[0,mi].set_xlabel("Recall");axes_p[0,mi].set_ylabel("Precision")
    for fig in [fig_roc,fig_pr]:fig.tight_layout(rect=(0,.06,1,1))
    caption="Pooled out-of-fold probabilities, with one-versus-rest class definitions. Classes without both positive and negative observations are omitted, not assigned a zero curve. Curves are descriptive; class imbalance and cluster dependence remain. Rendering and the exact plotted-coordinate tables retain at most 2,000 observed vertices per curve, including endpoints; the full OOF probabilities remain available to reconstruct every threshold. AUC/AP in the performance tables use all probabilities, not the thinned display."
    bundle.table("ST16","Exact plotted ROC coordinates and thresholds",roc_rows,caption,reviewers=[22],sources=["predictions_oof.csv","probability_columns.json"])
    bundle.table("ST17","Exact plotted precision-recall coordinates and thresholds",pr_rows,caption,reviewers=[10,13,22],sources=["predictions_oof.csv","probability_columns.json"])
    if roc_rows:bundle.figure("S07","One-versus-rest ROC curves",fig_roc,caption,reviewers=[22],sources=["predictions_oof.csv","probability_columns.json"],tables=["ST16"])
    else:plt.close(fig_roc);bundle.pending_figure("S07","ROC curves","No class has both positive and negative test observations.",reviewers=[22])
    if pr_rows:bundle.figure("S08","Precision-recall curves",fig_pr,caption+" Precision-recall behavior depends on observed class prevalence, which is included in the table.",reviewers=[10,13,22],sources=["predictions_oof.csv","probability_columns.json"],tables=["ST17"])
    else:plt.close(fig_pr);bundle.pending_figure("S08","Precision-recall curves","No class has eligible held-out probability data.",reviewers=[10,22])


def _paired_outputs(bundle, comparisons):
    rows=[]
    for record in comparisons:
        for metric,value in record.get("pooled_difference",{}).items():
            interval=record.get("conditional_bootstrap_intervals",{}).get(metric,{})
            rows.append({"model_a":record.get("model_a"),"model_b":record.get("model_b"),"scope":"pooled","animal_id":None,"metric":metric,"difference":value,"ci_lower":interval.get("lower"),"ci_upper":interval.get("upper")})
        for animal in record.get("per_animal",[]):
            for metric in ["accuracy","macro_f1"]:
                rows.append({"model_a":record.get("model_a"),"model_b":record.get("model_b"),"scope":"animal","animal_id":animal.get("animal_id"),"metric":metric,"difference":animal.get(metric),"ci_lower":None,"ci_upper":None})
    frame=pd.DataFrame(rows)
    caption="Paired differences are model A minus model B on matched held-out observations. Accuracy differences are proportions (multiply by 100 for percentage points). No p-value or independent-fold t-test is inferred. "+UNCERTAINTY
    bundle.table("ST09","Matched classifier effect sizes",frame,caption,reviewers=[8,9,10,11],sources=["paired_comparisons.json"],status="generated" if rows else "pending",reason="Both models must be evaluated on matching observations.")
    if not rows:
        bundle.pending_figure("S09","Matched XGBoost / Random Forest comparison","Both models with matching held-out observations are required.",reviewers=[8,9,10,11]);return
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),sharey=True)
    for ax,metric in zip(axes,["accuracy","macro_f1"]):
        sub=frame.loc[frame["metric"]==metric].copy();labels=["Pooled" if r.scope=="pooled" else str(r.animal_id) for r in sub.itertuples()]
        ax.axvline(0,color="#999",ls="--",lw=1);ax.scatter(numeric(sub,"difference"),range(len(sub)),color=COLORS[0])
        for y,lo,hi in zip(range(len(sub)),numeric(sub,"ci_lower"),numeric(sub,"ci_upper")):
            if np.isfinite(lo) and np.isfinite(hi):ax.hlines(y,lo,hi,color=COLORS[0],lw=2)
        ax.set_yticks(range(len(sub)),labels);ax.set_xlabel(metric+" difference (A minus B)");ax.grid(axis="x",alpha=.15)
    axes[0].invert_yaxis();fig.suptitle(f"{comparisons[0].get('model_a')} minus {comparisons[0].get('model_b')}",weight="bold");fig.tight_layout(rect=(0,.06,1,.95))
    bundle.figure("S09","Matched classifier differences",fig,caption,reviewers=[8,9,10,11],sources=["paired_comparisons.json"],tables=["ST09"])


def _importance_outputs(bundle, raw, normalized):
    caption="Joint sensor-family permutation on held-out feature rows; the score is the signed drop in class recall. The normalized display clips negative mean drops to zero before dividing by the positive within-fold/class total; all-zero totals remain undefined. This is the new documented permutation analysis, not a verified reconstruction of the historical SHAP figure."
    sensor_raw=raw.loc[raw["scope"].fillna("").isin(["sensor_family", ""])].copy() if "scope" in raw else raw
    multiscale_raw=raw.loc[~raw["scope"].fillna("").isin(["sensor_family", ""])].copy() if "scope" in raw else pd.DataFrame()
    bundle.table("ST10","Signed sensor-family permutation results",sensor_raw,caption,reviewers=[16,23,24],sources=["importance_raw.csv"],status="generated" if not sensor_raw.empty else "pending",reason="Enable and complete importance analysis to obtain measured results.")
    if not multiscale_raw.empty:
        bundle.table("ST10d","Signed temporal-scale and individual-feature permutation effects",multiscale_raw,
            "Recorded held-out permutations with their explicit scope. Temporal-scale groups jointly permute their columns on all held-out observations. Individual features use the recorded fixed uniform held-out subsample, capped by configuration. Signed Macro F1, class recall and class F1 decreases retain negative values. Actual n_evaluated, sampling, support and full_heldout_class_support distinguish sample coverage; undefined class rates remain missing. Repeated Macro F1 values on class rows describe the same perturbation, not separate experiments. Group definitions overlap and effects must not be summed. Correlated substitutes and disrupted temporal structure limit interpretation; these are model-reliance measurements, not causal effects.",
            reviewers=[16,23,24],sources=["importance_raw.csv"])
    bundle.table("ST10b","Per-fold normalized importance shares",normalized,caption,reviewers=[16,23,24],sources=["importance_normalised.csv"],status="generated" if not normalized.empty else "pending")
    if normalized.empty or not {"model","family","class","mean_recall_drop","positive_share_percent"}.issubset(normalized):
        bundle.pending_figure("F03","Sensor-family importance (replacement for original Fig. 3)","No completed importance analysis is available. Importance is optional and cannot be inferred from model accuracy.",category="main",reviewers=[16,23,24]);return
    data=normalized.copy()
    for key in ["mean_recall_drop","positive_share_percent"]:data[key]=numeric(data,key)
    avg=data.groupby(["model","class","family"],sort=False,as_index=False).agg(mean_recall_drop=("mean_recall_drop","mean"),positive_share_percent=("positive_share_percent","mean"),defined_folds=("positive_share_percent","count"))
    bundle.table("ST10c","Descriptive mean of fold importance values",avg,caption+" The plotted aggregate is an equal-fold descriptive mean over available values, not a new pooled importance experiment or a confidence interval.",reviewers=[16,23,24],sources=["importance_normalised.csv"])
    models=list(dict.fromkeys(avg["model"]));fig,axes=plt.subplots(len(models),2,figsize=(12,4.8*len(models)),squeeze=False)
    for i,model in enumerate(models):
        sub=avg.loc[avg["model"]==model]
        for j,(field,title) in enumerate([("mean_recall_drop","Signed recall decrease"),("positive_share_percent","Mean positive-only share (%)")]):
            matrix=sub.pivot(index="class",columns="family",values=field)
            im=_heatmap(axes[i,j],matrix.to_numpy(),matrix.index.tolist(),matrix.columns.tolist(),model+": "+title,cmap="RdBu_r" if j==0 else "Blues",percent=j==1)
            fig.colorbar(im,ax=axes[i,j],fraction=.035)
    fig.tight_layout(rect=(0,.05,1,1))
    bundle.figure("F03","Signed and normalized sensor-family importance",fig,caption+" Panels average recorded fold values equally over available folds; negative scores are retained in the signed panel. Correlations and perturbed combinations outside the data distribution limit interpretation.",category="main",reviewers=[16,23,24],sources=["importance_normalised.csv","importance_raw.csv"],tables=["ST10","ST10b","ST10c"])


def _timing_outputs(bundle, timings, trials):
    bundle.table("ST11","Measured computational workloads and timings",timings,
        "Wall-clock measurements from the recorded host. Shared preprocessing is repeated in model rows for reference and must not be summed twice. Tuning, final fitting and inference are distinct workloads; final-deployment rows are separate from outer evaluation. No battery-life or 100-fold speedup claim is inferred.",reviewers=[7,8,25],sources=["timings.csv","environment.json"])
    if not timings.empty and "model" in timings:
        outer=timings.loc[timings["fold"]!="final"].copy() if "fold" in timings else timings.copy()
        models=list(dict.fromkeys(outer["model"]));fig,ax=plt.subplots(figsize=(10,5))
        for j,(field,label) in enumerate([("tuning_seconds","Inner tuning"),("fit_seconds","Outer refit"),("inference_seconds","Held-out inference")]):
            values=[numeric(outer.loc[outer["model"]==model],field).sum(min_count=1) for model in models]
            ax.bar(np.arange(len(models))+(j-1)*.24,values,width=.24,label=label,color=COLORS[j])
        ax.set_xticks(range(len(models)),models);ax.set_ylabel("Measured seconds summed across outer folds");ax.legend();ax.grid(axis="y",alpha=.15);fig.tight_layout(rect=(0,.05,1,1))
        bundle.figure("S10","Measured model computation",fig,"Measured totals for the completed outer evaluation on the recorded hardware. Shared signal processing and optional final deployment fits are excluded from these model bars and remain in the exact timing table. A single measured run does not establish a general hardware requirement.",reviewers=[8,25],sources=["timings.csv","environment.json"],tables=["ST11"])
    else:bundle.pending_figure("S10","Measured computational workload","No timing records are available.",reviewers=[25])
    bundle.table("ST14","Complete hyperparameter trial history",trials,"Inner-validation objective values and candidate parameters. These are selection scores, not independent final test scores.",reviewers=[3,8],sources=["tuning_trials.csv"])
    if not trials.empty and {"model","trial","value"}.issubset(trials):
        data=trials.loc[trials["phase"]=="evaluation"] if "phase" in trials else trials
        models=list(dict.fromkeys(data["model"]));fig,axes=plt.subplots(1,max(1,len(models)),figsize=(6*max(1,len(models)),4.5),squeeze=False)
        for mi,model in enumerate(models):
            sub=data.loc[data["model"]==model]
            for fold,group in sub.groupby("outer_fold",sort=False):
                group=group.assign(_trial=numeric(group,"trial"),_value=numeric(group,"value")).sort_values("_trial")
                axes[0,mi].plot(group["_trial"]+1,group["_value"],marker=".",lw=.8,label="outer "+str(fold))
            axes[0,mi].set_title(model);axes[0,mi].set_xlabel("Optuna trial");axes[0,mi].set_ylabel("Inner selection objective");axes[0,mi].legend(fontsize=7);axes[0,mi].grid(alpha=.15)
        fig.tight_layout(rect=(0,.05,1,1));bundle.figure("S12","Inner model-selection history",fig,"All displayed trial scores come from inner grouped validation. Differences among trials are not independent experiments or outer-test effects. Search spaces and actual budgets are reported separately.",reviewers=[3,8],sources=["tuning_trials.csv"],tables=["ST13","ST14"])


def _retained_coverage(bundle, audit, predictions, diagnostics):
    rows=[]
    if not predictions.empty and {"model","animal_id","window_seconds"}.issubset(predictions):
        model=predictions["model"].iloc[0];own=predictions.loc[predictions["model"]==model]
        original={a["animal_id"]:number(a.get("seconds")) for a in audit.get("animals",[])}
        for animal,group in own.groupby("animal_id",sort=False):
            retained=numeric(group,"window_seconds").sum(min_count=1);total=original.get(animal,np.nan)
            rows.append({"animal_id":animal,"model_reference":model,"imported_labeled_seconds":total,"retained_test_window_seconds":retained,"retained_fraction":retained/total if np.isfinite(total) and total>0 else None,"retained_test_windows":len(group)})
    bundle.table("ST20","Retained window coverage by animal",rows,"The denominator is imported labeled sensor time, not camera time. " + _duration_basis_note(audit) + " The numerator sums retained feature-window widths on that run's timing scale. Removed Other observations, transitions, short runs and strides can reduce coverage. Only one model's shared test windows are counted, avoiding double counting.",reviewers=[2,6,12,13,18,28],sources=["audit.json","predictions_oof.csv","feature_diagnostics.json"])
    if rows:
        frame=pd.DataFrame(rows);fig,ax=plt.subplots(figsize=(10,max(4,len(rows)*.45)))
        ax.barh(frame["animal_id"],numeric(frame,"retained_fraction")*100,color=COLORS[0]);ax.set_xlabel("Retained test-window time / imported labeled sensor time (%)");ax.set_xlim(0,105);ax.invert_yaxis();ax.grid(axis="x",alpha=.2);fig.tight_layout(rect=(0,.05,1,1))
        bundle.figure("S11","Evaluation coverage after window selection",fig,"Coverage sums recorded held-out window widths under the run's timing policy. " + _duration_basis_note(audit) + " Pure-window metrics do not measure every moment in deployment. Comparisons among window lengths must consider differences in eligibility and coverage.",reviewers=[6,12,13,18,28],sources=["audit.json","predictions_oof.csv"],tables=["ST20"])
    bundle.table("ST20b","Feature construction and exclusion diagnostics",_flatten(diagnostics),"Recorded diagnostic counts for each training/test/inner partition. These are workflow counts, not independent observations.",reviewers=[4,5,6,18,28],sources=["feature_diagnostics.json"])


def generate_publication_bundle(result, config, artifacts_dir, *, demo=False, metadata=None):
    """Return an export manifest with paths relative to ``artifacts_dir``.

    Metadata: {study: author facts, animals: CSV records, annotations: CSV
    records, validation: metadata audit, source_files: names}; optional top-level
    collar_image_path and sensor_excerpt_csv enable the original source figures.
    """
    root=Path(artifacts_dir);metadata=metadata or {};effective_demo=bool(demo or result.get("demo"))
    bundle=PublicationBundle(root,demo=effective_demo)
    try:
        with plt.rc_context(STYLE):
            audit=read_json(root/"audit.json",{})
            folds=read_json(root/"split_summary.json",result.get("folds",[]))
            fold_metrics=read_json(root/"metrics_folds.json",[])
            predictions=read_csv(root/"predictions_oof.csv")
            _author_outputs(bundle,metadata,audit,config)
            _source_figures(bundle,metadata,config)
            _workflow(bundle,config,result)
            _support_outputs(bundle,audit,folds,fold_metrics,predictions)
            _metric_outputs(bundle,result,config,predictions)
            _probability_outputs(bundle,predictions,read_json(root/"probability_columns.json",{}))
            _paired_outputs(bundle,read_json(root/"paired_comparisons.json",result.get("paired_comparisons",[])))
            _importance_outputs(bundle,read_csv(root/"importance_raw.csv"),read_csv(root/"importance_normalised.csv"))
            _timing_outputs(bundle,read_csv(root/"timings.csv"),read_csv(root/"tuning_trials.csv"))
            _retained_coverage(bundle,audit,predictions,read_json(root/"feature_diagnostics.json",[]))
            bundle.table("ST02","Feature definitions, filtering and temporal support",read_csv(root/"feature_definitions.csv"),
                "Candidate feature definitions for this configuration. Actual per-window sample counts determine statistic availability; columns entirely missing in training are removed within that partition. Acquisition, retained sampling, smoothing support, feature width and stride are distinct. Under within-second reconstruction, Hz settings are nominal row-thinning parameters, windows/static estimates use assumed elapsed time, and sample-index SG has variable physical duration. Sensor-frame pose requires calibration and axis interpretation.",reviewers=[4,5,7,16,17,19,28],sources=["feature_definitions.csv","config.json"])
            isolation = read_json(root / "partition_isolation.json", {})
            bundle.table("ST22", "Outer and inner partition-isolation evidence", _flatten(isolation),
                "Executable checks for raw-row and validation-group separation, feature-window and filter-support membership, and recorded temporal gaps in outer and inner folds. Fixed intervals are not verified biological bouts; 15 seconds is the prospective starting configuration. Passing these checks establishes isolation of this pipeline's new processing only, not the absence of upstream smoothing or residual animal/herd/behavior dependence.",
                reviewers=[2,3,4,19,28], sources=["partition_isolation.json", "split_manifest.csv"],
                status="generated" if isolation else "pending", reason=None if isolation else "This older or incomplete run has no recorded partition-isolation evidence; a report refresh cannot recreate unrecorded validation checks.")
            additional = read_json(root / "additional_review_readiness.json", {}).get("items", [])
            extra_rows = [{"id": item["id"], "title": item["title"], "summary": item.get("easy_summary"),
                "classification": item.get("classification"), "document": item.get("source", {}).get("filename"),
                "comment_id": item.get("source", {}).get("comment_id"),
                "word_paragraph_ids": ", ".join(str(anchor.get("word_para_id") or anchor.get("paragraph_id")) for anchor in item.get("source", {}).get("anchors", [])),
                "related_editor_items": ", ".join(item.get("related_review_ids", [])),
                "paragraph_edit_ids": ", ".join(item.get("editIds", [])),
                "decision": item.get("decision", "pending"), "state": item.get("state"),
                "pending_author_facts": "; ".join(item.get("pending_author_facts", []))} for item in additional]
            bundle.table("ST23", "Additional Reviewer 1 comments and manuscript decisions", extra_rows,
                "The 22 additional Reviewer 1 comments are distinct from the 32 editor comments and four author replies. Stable Word paragraph IDs connect each request to the frozen source audit and shared before/after edits. Proposed text, generated evidence and acceptance are separate states; no comment is automatically resolved.",
                sources=["additional_review_readiness.json", "additional_review_findings.json"],
                status="generated" if additional else "pending", reason=None if additional else "No additional-document audit was frozen with this report.")
            source_findings = read_json(root / "additional_review_findings.json", {}).get("supplement_findings", [])
            supplement_rows = [{"id": item["id"], "title": item["title"], "classification": item.get("classification"),
                "finding": item.get("finding"), "remaining": item.get("remaining"),
                "sources": "; ".join(dict.fromkeys(f"{anchor.get('filename')} / {anchor.get('cell_id') or anchor.get('word_para_id') or anchor.get('paragraph_id')}" for anchor in item.get("source_locators", []))),
                "related_editor_items": ", ".join(item.get("related_review_ids", [])),
                "paragraph_edit_ids": ", ".join(item.get("editIds", [])), "decision": "pending"} for item in source_findings]
            bundle.table("ST24", "Supplement and manuscript-version reconciliation", supplement_rows,
                "Documentary findings from the supplied Word files, including contradictory smoothing specifications, the VeDBA definition, tracked revisions and historical score provenance. These source findings are not new fitted-model results. Confirm the processing stage and actual executed configuration before replacing manuscript numbers.",
                reviewers=[3,4,5,16,19,21,22,31], sources=["additional_review_findings.json"],
                status="generated" if source_findings else "pending", reason=None if source_findings else "The supplied-document reconciliation is not recorded in this report.")
            env={"environment":read_json(root/"environment.json",{}),"software":read_json(root/"software_manifest.json",{}),"configuration":config}
            bundle.table("ST12","Environment, source provenance and analysis configuration",_flatten(env),"Recorded values only. Missing source fingerprints or hardware fields must be completed for reproducibility; no software version or release DOI is inferred.",reviewers=[1,3,7,8,19,25],sources=["environment.json","software_manifest.json","config.json"])
            spaces, space_status, space_reason, space_source=_verified_search_spaces(root,list(result.get("models",result.get("metrics",{}))))
            bundle.table("ST13","Hyperparameter search spaces and source verification",spaces,"Bounds and categorical choices come from the engine suggestion function, not the extrema of completed trials. They are confirmed as this run's bounds only when its saved engine checksum matches; otherwise the table is a pending current-code reference for author verification. Actual trial counts and values remain in ST14.",reviewers=[1,3,8],sources=["validation_studio.engine._suggest_params",space_source,"tuning_trials.csv"],status=space_status,reason=None if space_status=="generated" else space_reason)
            release=read_json(root/"pipeline_manifest.json",{})
            bundle.table("ST21","Release, model and manuscript provenance checklist",_flatten({"pipeline":release,"author_metadata_validation":metadata.get("validation",{}),"archive_doi":(metadata.get("study",{}) or {}).get("archive_doi"),"manuscript_status":"Author integration required; no paper is automatically revised."}),
                "Reproducibility and editorial facts must be verified. A local model/report is not a public archive or proof of a DOI. Original citation-style and HMM/novelty edits remain editorial decisions.",reviewers=[1,11,15,29,30,31,32],sources=["pipeline_manifest.json"])
            bundle.manifest["limitations"]=list(result.get("limitations",[]))+[UNCERTAINTY,
                "Figures and tables are generated only from recorded run artifacts or supplied author metadata. Original collar and signal illustrations require actual source assets.",
                "Tables and figures do not make the 32 editor comments or 22 additional Reviewer 1 comments automatically resolved. Four author replies are not additional review requests. Video selection, observer agreement, synchronization and public archive access still require evidence.",
                "Performance applies to retained observations under the configured Other and transition-window policies. Annotation label runs are not verified independent biological bouts.",
                "Single-run Table 1 contains one configuration. Complete duration, raw-rate and sensor/pose comparisons require the planned campaign; picking its best outer score does not produce untouched confirmatory validation."]
            notes={1:"Verify reviewer access, data rights, versioned public archive and actual DOI.",12:"Supply and reconcile camera-hours, focal-animal hours, selection and exclusion records.",20:"Supply actual observer agreement, night visibility and synchronization uncertainty.",29:"Revise the scientific gap and verify the cited primary comparisons.",30:"Correct HMM terminology in the actual manuscript.",31:"Audit the actual Word bibliography and supplements; outputs cannot verify missing references.",32:"Verify animal/cohort identities and recollaring records."}
            return bundle.finish(introduction="Complete run-derived figure and table pack for the reviewer revision. Main-figure IDs preserve the original Fig. 1/2/3/4/6 roles; Fig. 5 is a proposed validation workflow. Supplement IDs are proposed publication numbering and remain subject to author/editorial approval.",reviewer_notes=notes)
    except BaseException:
        bundle.abort();raise


def generate_campaign_publication(campaign_result, artifacts_dir):
    """Implemented in the campaign module to keep the run exporter readable."""
    from .publication_campaign import build_campaign_publication
    return build_campaign_publication(campaign_result, artifacts_dir)
