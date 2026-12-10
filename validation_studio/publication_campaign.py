"""Campaign publication tables and plots from the frozen comparison artifacts.

Native-window scores and common-annotated-time effects are intentionally kept
distinct. Every comparison has its own intersection and baseline estimate; the
exporter never pools those pair-specific baselines or selects a winning setting.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import effective_sensor_flags
from .publication_support import (COLORS, STYLE, UNCERTAINTY, PublicationBundle,
                                  number, numeric, read_csv, read_json)


NATIVE = ("Native retained-window estimates. Window duration, transition exclusions, stride and label policy "
          "can change the observations being scored. Compare retained coverage and the separate paired "
          "common-time effects before attributing differences to a configuration.")
COMMON = ("Each scenario is compared with the prespecified baseline on that pair's intersection of "
          "covered original annotated sensor samples. The paired_eligible and same_test_groups fields identify "
          "comparisons with matched held-out groups; a changed holdout strategy is a descriptive comparison of "
          "different prediction targets and has no paired interval. Predictions are projected "
          "from their non-overlapping windows onto those original source rows; the original sample annotation "
          "is the ground truth. Timing and duration follow the recorded timestamp policy. Under authorized uniform-within-second reconstruction, each original row has weight 1/n second within its source bucket, and physical subsecond timing remains unverified. Effects are scenario minus baseline. Different pairs have different intersections "
          "and baseline estimates; they must not be collapsed into one common-support baseline. No p-values, "
          "winner selection or multiplicity-adjusted inference are produced.")
RATE = ("Subsampling is performed before new feature processing when raw input is available. This is a "
        "software sensitivity experiment, not a measurement of a different sensor's physical response or battery "
        "life. Point decimation can alias; firmware filtering and unavailable high-rate history are not reconstructed. "
        "Filter duration is approximated by the declared policy; low rates may require fewer polynomial degrees "
        "or no smoothing. Inspect exact sample counts and physical filter support.")


def _family(frame, family, baseline):
    if frame.empty or "scenario_id" not in frame:
        return frame.iloc[0:0].copy()
    names = {family} if isinstance(family, str) else set(family)
    groups = frame.get("groups", pd.Series("", index=frame.index)).fillna("").astype(str)
    mask = groups.map(lambda value: bool(names.intersection(value.split(";")))) | (frame["scenario_id"] == baseline)
    return frame.loc[mask].copy()


def _has_comparison(frame):
    return not frame.empty and "scenario_id" in frame and frame["scenario_id"].nunique() > 1


def _scenario_labels(scenarios):
    return {item["id"]: item.get("label", item["id"]) for item in scenarios}


def _overall_curve(bundle, frame, identifier, title, xcolumn, xlabel, reviewers, caption):
    if not _has_comparison(frame) or xcolumn not in frame:
        bundle.pending_figure(identifier, title, "At least two completed eligible configurations in this experiment family are required. Invalid, skipped and unrequested settings are not assigned a result.", reviewers=reviewers, sources=["configuration_matrix.csv", "scenario_metrics.csv"])
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    models = list(dict.fromkeys(frame["model"]))
    for ax, metric, ylabel in zip(axes, ["accuracy", "macro_f1"], ["Accuracy (%)", "Macro F1"]):
        factor = 100 if metric == "accuracy" else 1
        for i, model in enumerate(models):
            sub = frame.loc[frame["model"] == model].copy()
            sub["_x"] = numeric(sub, xcolumn)
            sub = sub.sort_values("_x")
            values = numeric(sub, metric) * factor
            ax.plot(sub["_x"], values, marker="o", markersize=5, lw=1.2, label=model, color=COLORS[i % len(COLORS)])
            for x, lo, hi in zip(sub["_x"], numeric(sub, metric + "_ci_lower") * factor, numeric(sub, metric + "_ci_upper") * factor):
                if np.isfinite(x) and np.isfinite(lo) and np.isfinite(hi):
                    ax.vlines(x, lo, hi, lw=1.5, alpha=.7, color=COLORS[i % len(COLORS)])
        ticks = sorted(set(numeric(frame, xcolumn).dropna()))
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks]); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_ylim(-2 if factor == 100 else -.02, 102 if factor == 100 else 1.02)
        ax.grid(alpha=.18); ax.legend(fontsize=8)
    fig.suptitle(title, weight="bold"); fig.tight_layout(rect=(0, .07, 1, .95))
    bundle.figure(identifier, title, fig, caption + " " + NATIVE + " " + UNCERTAINTY,
                   reviewers=reviewers, sources=["scenario_metrics.csv"], tables=["CT02", "CT05", "CT06", "CT10"])


def _class_curves(bundle, frame, identifier, title, xcolumn, xlabel, reviewers, caption):
    if not _has_comparison(frame) or "class" not in frame or xcolumn not in frame:
        bundle.pending_figure(identifier, title, "Completed class-specific metrics for at least two eligible configurations are required.", reviewers=reviewers, sources=["scenario_class_metrics.csv"])
        return
    classes = list(dict.fromkeys(frame["class"]))
    models = list(dict.fromkeys(frame["model"]))
    columns = min(3, len(classes)); rows = math.ceil(len(classes) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.7*columns, 3.3*rows), squeeze=False)
    for ax, label in zip(axes.flat, classes):
        for i, model in enumerate(models):
            sub = frame.loc[(frame["class"] == label) & (frame["model"] == model)].copy()
            sub["_x"] = numeric(sub, xcolumn); sub = sub.sort_values("_x")
            ax.plot(sub["_x"], numeric(sub, "f1"), marker="o", markersize=4, lw=1.1, label=model, color=COLORS[i % len(COLORS)])
        ticks = sorted(set(numeric(frame, xcolumn).dropna()))
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks]); ax.set_xlabel(xlabel); ax.set_ylabel("Class F1")
        ax.set_ylim(-.03, 1.03); ax.set_title(label); ax.grid(alpha=.18)
    for ax in list(axes.flat)[len(classes):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(title, weight="bold"); fig.tight_layout(rect=(0, .055, 1, .95))
    bundle.figure(identifier, title, fig, caption + " " + NATIVE + " Missing/undefined class scores are gaps, never zero. Exact support, precision, recall, AUC and average precision accompany the curves. No class-curve uncertainty is invented; paired class-effect intervals are reported separately.",
                   reviewers=reviewers, sources=["scenario_class_metrics.csv"], tables=["CT03", "CT11", "CT12"])


def _ablation(bundle, frame, identifier, title, reviewers, caption, labels):
    if not _has_comparison(frame):
        bundle.pending_figure(identifier, title, "A completed baseline and the requested ablation configuration are required. Missing analyses are not reconstructed from feature importance.", reviewers=reviewers, sources=["configuration_matrix.csv", "scenario_metrics.csv"])
        return
    ids = list(dict.fromkeys(frame["scenario_id"]))
    models = list(dict.fromkeys(frame["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.5, len(ids)*.65)), sharey=True)
    for ax, metric in zip(axes, ["accuracy", "macro_f1"]):
        for mi, model in enumerate(models):
            sub = frame.loc[frame["model"] == model].set_index("scenario_id").reindex(ids)
            y = np.arange(len(ids)) + (mi-(len(models)-1)/2)*.15
            ax.scatter(numeric(sub, metric), y, color=COLORS[mi % len(COLORS)], label=model, s=32)
            for yy, lo, hi in zip(y, numeric(sub, metric+"_ci_lower"), numeric(sub, metric+"_ci_upper")):
                if np.isfinite(lo) and np.isfinite(hi):ax.hlines(yy, lo, hi, color=COLORS[mi % len(COLORS)], lw=1.5)
        ax.set_xlim(-.025, 1.025); ax.set_xlabel(metric.replace("_", " ")); ax.grid(axis="x", alpha=.18)
    axes[0].set_yticks(range(len(ids)), [labels.get(value, value) for value in ids]); axes[0].invert_yaxis(); axes[1].legend(fontsize=8)
    fig.suptitle(title, weight="bold"); fig.tight_layout(rect=(0, .06, 1, .95))
    bundle.figure(identifier, title, fig, caption + " " + NATIVE + " " + UNCERTAINTY,
                   reviewers=reviewers, sources=["scenario_metrics.csv", "configuration_matrix.csv"], tables=["CT01", "CT02", "CT10"])


def _effect_plot(bundle, effects, labels):
    eligible = effects.loc[np.isfinite(numeric(effects, "estimate"))].copy()
    if eligible.empty or not {"scenario_id", "model", "metric"}.issubset(eligible):
        bundle.pending_figure("S19", "Paired effects on common annotated times", "No eligible completed comparison with a defined matched-time effect is available.", reviewers=[6,7,9,10,11,17,18], sources=["paired_effects.csv", "support_comparisons.csv"])
        return
    keys = list(dict.fromkeys(zip(eligible["scenario_id"], eligible["model"])))
    fig, axes = plt.subplots(1, 4, figsize=(17, max(5, len(keys)*.42)), sharey=True)
    for ax, metric in zip(axes, ["accuracy", "macro_f1", "mcc", "kappa"]):
        sub = eligible.loc[eligible["metric"] == metric]
        ax.axvline(0, color="#929ba0", lw=.9, ls="--")
        for row in sub.to_dict("records"):
            y = keys.index((row["scenario_id"], row["model"])); factor = 100 if metric == "accuracy" else 1
            ax.scatter(number(row.get("estimate"))*factor, y, color=COLORS[0], s=28)
            lo, hi = number(row.get("lower"))*factor, number(row.get("upper"))*factor
            if np.isfinite(lo) and np.isfinite(hi):ax.hlines(y, lo, hi, color=COLORS[0], lw=1.4)
        ax.set_xlabel("Accuracy difference (pp)" if metric == "accuracy" else metric + " difference")
        ax.grid(axis="x", alpha=.15)
    axes[0].set_yticks(range(len(keys)), [labels.get(s, s)+" / "+m for s,m in keys], fontsize=8); axes[0].invert_yaxis()
    fig.suptitle("Scenario minus baseline on each pair's matched annotated time", weight="bold"); fig.tight_layout(rect=(0, .06, 1, .95))
    bundle.figure("S19", "Paired effects on common annotated times", fig, COMMON + " " + UNCERTAINTY + " The accuracy panel uses percentage points; other panels use their original metric scale. Each interval is marginal and exploratory.",
                   reviewers=[6,7,9,10,11,17,18], sources=["paired_effects.csv", "support_comparisons.csv"], tables=["CT06", "CT07", "CT10"])


def _rare_effects(bundle, effects, labels):
    if effects.empty or not {"class", "metric", "model", "scenario_id"}.issubset(effects):
        bundle.pending_figure("S22", "Rare-class effects on common annotated times", "Completed class-specific paired effects are required.", reviewers=[6,10,13,18], sources=["paired_class_effects.csv"]); return
    classes = [v for v in dict.fromkeys(effects["class"]) if str(v).casefold() in {"running", "trotting", "sleeping"}]
    sub = effects.loc[(effects["metric"] == "f1") & effects["class"].isin(classes)].copy()
    if sub.empty:
        bundle.pending_figure("S22", "Rare-class effects on common annotated times", "No completed running, trotting or sleeping paired F1 effects occur in this campaign.", reviewers=[6,10,13,18], sources=["paired_class_effects.csv"]); return
    keys = list(dict.fromkeys(zip(sub["scenario_id"], sub["model"])))
    fig, axes = plt.subplots(1, len(classes), figsize=(5*len(classes)+2, max(4.5,len(keys)*.4)), squeeze=False, sharey=True)
    for ax, label in zip(axes[0], classes):
        ax.axvline(0, color="#929ba0", ls="--", lw=.8)
        for row in sub.loc[sub["class"] == label].to_dict("records"):
            y = keys.index((row["scenario_id"],row["model"])); value = number(row.get("estimate"))
            if np.isfinite(value):ax.scatter(value, y, color=COLORS[0], s=25)
            lo,hi=number(row.get("lower")),number(row.get("upper"))
            if np.isfinite(lo) and np.isfinite(hi):ax.hlines(y,lo,hi,color=COLORS[0],lw=1.3)
        ax.set_title(label); ax.set_xlabel("Class F1 difference"); ax.grid(axis="x",alpha=.15)
    axes[0,0].set_yticks(range(len(keys)),[labels.get(s,s)+" / "+m for s,m in keys],fontsize=8);axes[0,0].invert_yaxis()
    fig.suptitle("Rare-behavior sensitivity on paired observation support",weight="bold");fig.tight_layout(rect=(0,.06,1,.95))
    bundle.figure("S22", "Rare-class effects on common annotated times", fig, COMMON + " Class F1 is undefined when the required class denominator is absent; those points and intervals remain missing. Native labels and common-time class support are reported separately. " + UNCERTAINTY,
                   reviewers=[6,10,13,18],sources=["paired_class_effects.csv","common_support_class_coverage.csv"],tables=["CT08","CT11","CT12"])


def _coverage(bundle, coverage, labels):
    if coverage.empty or not {"scenario_id", "model"}.issubset(coverage):
        bundle.pending_figure("S20", "Observed evaluation coverage across configurations", "Completed coverage projections are required.", reviewers=[6,7,12,13,18], sources=["scenario_coverage.csv"]); return
    fig,axes=plt.subplots(1,2,figsize=(13,max(5,len(coverage)*.38)),sharey=True)
    ticks=[labels.get(row["scenario_id"],row["scenario_id"])+" / "+row["model"] for row in coverage.to_dict("records")]
    axes[0].barh(range(len(coverage)),numeric(coverage,"fraction_of_source")*100,color=COLORS[0]);axes[0].set_xlabel("Covered original sensor samples (%)");axes[0].set_xlim(0,105)
    axes[1].barh(range(len(coverage)),numeric(coverage,"covered_seconds")/3600,color=COLORS[1]);axes[1].set_xlabel("Covered sensor time under recorded timing policy (h)")
    axes[0].set_yticks(range(len(coverage)),ticks,fontsize=8);axes[0].invert_yaxis()
    for ax in axes:ax.grid(axis="x",alpha=.15)
    fig.suptitle("Coverage retained for evaluation",weight="bold");fig.tight_layout(rect=(0,.06,1,.95))
    bundle.figure("S20", "Observed evaluation coverage across configurations", fig,
                   "Coverage is the union of original annotated sensor samples covered by actual held-out windows, divided by all imported samples. Time follows the recorded duration_basis: sample counts at a configured uniform rate, or 1/n-second weights under disclosed within-second reconstruction. Reconstructed times are not measured acquisition timing. Each scenario/model row is descriptive; rows must not be added together. Other/transition exclusions and changed duration/stride can change this denominator's retained fraction. Camera and focal-video hours are different quantities. Paired intersections and class losses are available in the exact tables.",
                   reviewers=[6,7,12,13,18], sources=["scenario_coverage.csv","support_comparisons.csv"],tables=["CT05","CT06","CT12"])


def _runtime(bundle, timings, labels):
    aggregate=[];shared=[]
    if not timings.empty and {"scenario_id","model","phase"}.issubset(timings):
        for (scenario,model,phase),frame in timings.groupby(["scenario_id","model","phase"],sort=False):
            aggregate.append({"scenario_id":scenario,"model":model,"phase":phase,"recorded_folds":len(frame),
                **{field:numeric(frame,field).sum(min_count=1) for field in ["tuning_seconds","fit_seconds","inference_seconds","test_windows"]},
                "scope":"One completed measured workload; no timing interval inferred."})
        # Shared preprocessing is recorded in both model rows, so retain it once per scenario/fold.
        for (scenario,fold,phase),frame in timings.groupby(["scenario_id","fold","phase"],sort=False):
            values=numeric(frame,"preprocessing_seconds_shared").dropna()
            consistent=len(values)>0 and np.isclose(values.min(),values.max(),rtol=1e-9,atol=1e-9)
            shared.append({"scenario_id":scenario,"fold":fold,"phase":phase,
                "preprocessing_seconds_shared":float(values.iloc[0]) if consistent else None,
                "status":"deduplicated shared workload" if consistent else "pending: missing or inconsistent duplicate timings"})
    bundle.table("CT15","Aggregated measured model workloads",aggregate,"Model-specific time summed over the recorded folds, with evaluation and deployment fitting separate. Shared preprocessing is excluded and deduplicated in CT16. Missing durations remain missing.",reviewers=[7,8,25],sources=["campaign_timings.csv"])
    bundle.table("CT16","Shared preprocessing counted once per scenario/fold",shared,"Repeated model rows refer to the same preprocessing measurement. A disagreement among these copies yields a pending value rather than an arbitrary average or a double count.",reviewers=[7,8,25],sources=["campaign_timings.csv"])
    data=pd.DataFrame([row for row in aggregate if row["phase"]=="evaluation"])
    if data.empty:
        bundle.pending_figure("S21","Measured computation across configurations","Completed evaluation timing records are required.",reviewers=[7,8,25],sources=["campaign_timings.csv"]);return
    fig,axes=plt.subplots(1,3,figsize=(16,max(5,len(data)*.36)),sharey=True)
    for ax,field,title,color in zip(axes,["tuning_seconds","fit_seconds","inference_seconds"],["Inner tuning","Outer refits","Held-out inference"],COLORS):
        ax.barh(range(len(data)),numeric(data,field),color=color);ax.set_xlabel("Measured seconds");ax.set_title(title);ax.grid(axis="x",alpha=.15)
    axes[0].set_yticks(range(len(data)),[labels.get(r.scenario_id,r.scenario_id)+" / "+r.model for r in data.itertuples()],fontsize=8);axes[0].invert_yaxis()
    fig.suptitle("Recorded model workloads on this host",weight="bold");fig.tight_layout(rect=(0,.06,1,.95))
    bundle.figure("S21","Measured computation across configurations",fig,"Totals cover actual completed evaluation folds and the recorded tuning budget. Different window/rate configurations can change workload size; inspect test-window counts and shared preprocessing. Optional final-deployment fitting remains a separate phase. Measurements from one host/run do not establish a generic speedup, minimum hardware requirement or battery saving.",reviewers=[7,8,25],sources=["campaign_timings.csv","scenarios/*/environment.json"],tables=["CT13","CT15","CT16"])


def _configuration_rows(scenarios):
    rows=[]
    for scenario in scenarios:
        config=scenario.get("config",{});features=config.get("features",{})
        rows.append({"scenario_id":scenario.get("id"),"scenario_label":scenario.get("label"),"status":scenario.get("status"),
            "groups":";".join(scenario.get("groups",[])),"errors":scenario.get("errors",[]),"warnings":scenario.get("warnings",[]),
            "input_stage":config.get("input_stage"),"sampling_hz":config.get("sampling_hz"),
            "timestamp_policy":config.get("timestamp_policy","exact"),
            "timing_basis":"reconstructed within-second offsets; rate is nominal" if config.get("timestamp_policy")=="uniform_within_second" else "configured native-rate timeline",
            **{key:features.get(key) for key in ["target_hz","window_seconds","stride_seconds","smoothing_samples","smoothing_polyorder","static_window_seconds","feature_set","include_pose","transition_policy"]},
            **(effective_sensor_flags(config) if "feature_set" in features else {"include_magnetometer": None, "include_vedba": None}),
            "other_policy":config.get("other_policy"),"validation_strategy":config.get("validation",{}).get("strategy"),
            "block_seconds":config.get("validation",{}).get("block_seconds"),"gap_seconds":config.get("validation",{}).get("gap_seconds"),
            "trials_per_model_fold":config.get("tuning",{}).get("trials"),"filter_policy":scenario.get("filter_policy"),
            "artifacts_path":scenario.get("artifacts_path"),"aliases":scenario.get("aliases",[])})
    return rows


def _sensor_removal_outputs(bundle, frames, scenarios, baseline_id, labels):
    requested = [s for s in scenarios if "sensor_ablation" in s.get("groups", [])]
    if not requested:
        return
    ids = {baseline_id, *[s["id"] for s in requested]}
    native = frames["scenario_metrics.csv"]
    selected = native.loc[native["scenario_id"].isin(ids)].copy() if "scenario_id" in native else pd.DataFrame()
    caption = ("Prespecified full baseline and removal of magnetometer, derived VeDBA, or both. "
        "Effective inclusion flags and generated candidate-feature counts identify each fitted condition; "
        "per-fold removal of entirely missing columns is recorded in feature diagnostics. Acceleration inputs, "
        "representation, timing, held-out groups and tuning budgets are held fixed. VeDBA is derived "
        "from acceleration, so removing it tests a feature representation rather than an independent sensor. "
        "The combined removal changes two families; no additive or causal effect is assumed. "
        "Only completed conditions are shown; requested but uncompleted arms remain visible in CT01.")
    observed_ids = set(selected["scenario_id"]) if "scenario_id" in selected else set()
    has_comparison = baseline_id in observed_ids and bool(observed_ids - {baseline_id})
    bundle.table("CT17", "Magnetometer and VeDBA removal: design and native performance", selected,
        caption + " " + NATIVE, reviewers=[8,9,10,16,23], sources=["scenario_metrics.csv", "configuration_matrix.csv"],
        status="generated" if has_comparison else "pending", reason=None if has_comparison else "Complete the reference and a requested removal condition before interpreting their effects.")
    if has_comparison:
        _ablation(bundle, selected, "S25", "Magnetometer and VeDBA removal", [8,9,10,16,23], caption, labels)
    else:
        bundle.pending_figure("S25", "Magnetometer and VeDBA removal", "No completed reference/removal comparison is available.", reviewers=[8,9,10,16,23])
    for item in bundle.manifest["figures"]:
        if item["id"] == "S25":
            item.setdefault("data_tables", []).append("CT17")
    effects = frames["paired_class_effects.csv"]
    effects = effects.loc[effects["scenario_id"].isin(ids - {baseline_id}) & effects["metric"].eq("f1")].copy() if {"scenario_id", "metric"}.issubset(effects) else pd.DataFrame()
    support = frames["support_comparisons.csv"]
    keys = ["comparison_id", "scenario_id", "model"]
    if not effects.empty and set(keys).issubset(support) and set(keys).issubset(effects):
        evidence_columns = keys + [name for name in support.columns if name not in effects.columns]
        effects = effects.merge(support[evidence_columns], on=keys, how="left", validate="many_to_one")
    bundle.table("CT18", "Class F1 effects of magnetometer and VeDBA removal", effects,
        caption + " " + COMMON + " " + UNCERTAINTY, reviewers=[9,10,13,16,23], sources=["paired_class_effects.csv", "support_comparisons.csv"],
        status="generated" if not effects.empty else "pending", reason="No eligible paired class-F1 effects are available.")
    if effects.empty:
        bundle.pending_figure("S26", "Behavior-specific effects of sensor-family removal", "No eligible paired class-F1 effects are available.", reviewers=[9,10,13,16,23]); return
    effects["_label"] = [labels.get(s, s) + " / " + m for s, m in zip(effects["scenario_id"], effects["model"])]
    effects["_value"] = numeric(effects, "estimate")
    matrix = effects.pivot(index="_label", columns="class", values="_value")
    values = matrix.to_numpy(dtype=float)
    limit = max(.05, float(np.nanmax(np.abs(values)))) if np.isfinite(values).any() else .05
    fig, ax = plt.subplots(figsize=(max(10, len(matrix.columns)*1.1), max(4.5, len(matrix)*.7)))
    plotted = ax.imshow(np.ma.masked_invalid(values), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(matrix)), matrix.index, fontsize=8)
    for row in range(len(matrix)):
        for col in range(len(matrix.columns)):
            value = values[row, col]
            ax.text(col, row, f"{value:+.3f}" if np.isfinite(value) else "NA", ha="center", va="center", fontsize=8,
                color="white" if np.isfinite(value) and abs(value) > .65*limit else "#172c36")
    fig.colorbar(plotted, ax=ax, label="Class F1: removal minus full baseline", fraction=.035)
    ax.set_title("Class-specific effects on the same annotated times", weight="bold")
    fig.tight_layout(rect=(0, .06, 1, 1))
    bundle.figure("S26", "Behavior-specific effects of sensor-family removal", fig,
        caption + " " + COMMON + " Cells show paired F1 point differences. Exact conditional intervals and eligible resample counts are in CT18; color is not a significance test. Undefined classes are NA.",
        reviewers=[9,10,13,16,23], sources=["paired_class_effects.csv", "support_comparisons.csv"], tables=["CT18", "CT06", "CT12"])


def build_campaign_publication(campaign_result, artifacts_dir):
    """Generate a combined baseline/campaign manifest with run-relative paths."""
    root=Path(artifacts_dir);scenarios=campaign_result.get("scenarios",[])
    baseline_id=campaign_result.get("baseline_id","baseline");labels=_scenario_labels(scenarios)
    demo=bool(campaign_result.get("demo") or campaign_result.get("baseline_result",{}).get("demo"))
    bundle=PublicationBundle(root,prefix="campaign_publication",demo=demo,kind="campaign",title="Red deer validation: complete campaign figures and tables")
    try:
        with plt.rc_context(STYLE):
            baseline=next((s for s in scenarios if s.get("id")==baseline_id),{})
            relative=baseline.get("artifacts_path") or f"scenarios/{baseline_id}"
            manifest=baseline.get("publication") or campaign_result.get("baseline_result",{}).get("publication")
            if not manifest:
                target=(root/relative/"publication/manifest.json").resolve()
                if not target.is_relative_to(root.resolve()):raise ValueError("Invalid baseline publication location")
                manifest=read_json(target,{})
            if manifest:
                bundle.adopt(manifest,relative)
                bundle.manifest["baseline_report_html"]=str(Path(relative)/manifest["report_html"])
            else:
                bundle.pending_figure("F01-F06", "Primary baseline publication pack", "The baseline has no completed publication bundle. Its raw analysis may exist; generate the baseline figures before treating this campaign pack as complete.", category="main",reviewers=range(1,33))
            bundle.table("CT01","Frozen requested configurations and actual completion status",_configuration_rows(scenarios),
                "Every requested/deduplicated scenario remains visible, including invalid, skipped, failed and unrequested comparisons. Only completed analyses supply plotted scores. Search budgets and validation grouping remain explicit; a campaign does not select an independently validated winner.",reviewers=[1,2,3,4,5,6,7,8,9,17,18,28],sources=["experiment_plan.json","campaign_report.json","configuration_matrix.csv"])
            definitions=[
                ("CT02","Native-window model metrics and conditional intervals","scenario_metrics.csv",[6,7,8,9,10,11,17,18,21,22,25],NATIVE+" "+UNCERTAINTY),
                ("CT03","Native-window behavior metrics and support","scenario_class_metrics.csv",[6,7,10,13,17,18,22],NATIVE+" Undefined precision, recall or F1 remains blank; class support counts retained windows."),
                ("CT04","Native-window performance by animal and configuration","scenario_animal_metrics.csv",[2,6,10,13,15],NATIVE+" Animal IDs retain their exact string representation."),
                ("CT05","Projected original-time coverage by configuration","scenario_coverage.csv",[6,7,12,13,18],"Counts are original source rows covered by OOF windows. Duration follows the recorded timing policy, including 1/n-second weights under explicit within-second reconstruction. Percentages use the recorded eligible or full-source sample denominator; video time is not substituted."),
                ("CT06","Pairwise common support and excluded time","support_comparisons.csv",[4,6,7,9,10,11,13,18],COMMON),
                ("CT07","Performance on each pair's common annotated times","common_support_metrics.csv",[6,7,9,10,11,17,18],COMMON),
                ("CT08","Behavior metrics on each pair's common annotated times","common_support_class_metrics.csv",[6,7,10,13,17,18],COMMON+" These counts concern original samples and annotation label runs, not native feature-window counts or verified independent biological bouts."),
                ("CT09","Animal metrics on each pair's common annotated times","common_support_animal_metrics.csv",[2,6,10,13,15],COMMON),
                ("CT10","Paired scenario effects and conditional intervals","paired_effects.csv",[6,7,9,10,11,17,18],COMMON+" "+UNCERTAINTY),
                ("CT11","Behavior-specific paired effects and conditional intervals","paired_class_effects.csv",[6,7,10,13,17,18],COMMON+" Undefined resamples are omitted and eligible draw counts are retained. Intervals are marginal, not simultaneous. "+UNCERTAINTY),
                ("CT12","Rare-class and other class coverage within each intersection","common_support_class_coverage.csv",[6,7,10,13,18],"Baseline, scenario and common counts refer to the same original annotated samples. Disappearing classes and differences in retained time remain visible."),
                ("CT13","Measured campaign timings and workload dimensions","campaign_timings.csv",[6,7,8,25],"Raw measured timing rows, with evaluation versus deployment phases, actual window counts, host fields and tuning budgets. Shared preprocessing is repeated across models for reference and must not be summed twice."),
            ]
            frames={}
            for identifier,title,filename,reviewers,caption in definitions:
                frame=read_csv(root/filename);frames[filename]=frame
                bundle.table(identifier,title,frame,caption,reviewers=reviewers,sources=[filename],status="generated" if not frame.empty else "pending",reason=None if not frame.empty else "This campaign has no completed rows for this output; inspect requested scenario/comparison status.")
            from .publication import _flatten
            bundle.table("CT14","Campaign plan, input fingerprint and comparison rules",_flatten({"plan":read_json(root/"experiment_plan.json",{}),"comparisons":read_json(root/"comparison_manifest.json",{})}),"Recorded plan and source provenance. Time intersections and class labels are defined before interpreting effects. No public archive or manuscript change is implied.",reviewers=[1,2,3,4,6,7,8,9,11,18],sources=["experiment_plan.json","comparison_manifest.json"])
            native=frames["scenario_metrics.csv"];classes=frames["scenario_class_metrics.csv"]
            overall=native.copy();overall["row_type"]="overall";overall["class"]="OVERALL"
            class_table=classes.copy();class_table["row_type"]="class"
            full=pd.concat([overall,class_table],ignore_index=True,sort=False)
            bundle.table("T01_full","Table 1: performance across completed prespecified configurations (long form)",full,
                "Complete recorded overall and class-specific performance across the completed campaign scenarios. Overall rows report accuracy with conditional intervals, macro F1, MCC, kappa, AUC and average precision; class rows report precision, recall, F1, class AUC/AP and support. Unrun requested scenarios remain pending in CT01. Native-window and paired common-time results are separate because their observational support differs. "+UNCERTAINTY,
                reviewers=[6,7,8,9,10,13,14,17,18,21,22,26,27],sources=["scenario_metrics.csv","scenario_class_metrics.csv"])
            windows=_family(native,"windows",baseline_id);window_classes=_family(classes,"windows",baseline_id)
            _overall_curve(bundle,windows,"S13","Temporal-window sensitivity: overall performance","window_seconds","Feature window (s)",[4,5,6,10,14,27,28],"Variant window configurations set stride equal to window duration; the prespecified baseline retains its recorded stride, which can differ. Inspect CT01. Vertical intervals, when available, are conditional animal resamples.")
            _class_curves(bundle,window_classes,"S14","Temporal-window sensitivity: behavior F1","window_seconds","Feature window (s)",[5,6,10,13,18,27,28],"Behavior-level sensitivity at the actual completed feature durations. Variant windows set stride equal to window duration; the prespecified baseline retains its recorded stride. Inspect CT01.")
            rates=_family(native,{"raw_acquisition","acquisition","processed_rate","reconstructed_rate"},baseline_id)
            rate_classes=_family(classes,{"raw_acquisition","acquisition","processed_rate","reconstructed_rate"},baseline_id)
            processed=any("processed_rate" in str(v).split(";") for v in rates.get("groups",[]))
            reconstructed=any(s.get("config",{}).get("timestamp_policy")=="uniform_within_second" for s in scenarios)
            rate_title="Reconstructed-time row-thinning diagnostic" if reconstructed else "Processed-input sampling diagnostic" if processed else "Raw-input rate sensitivity"
            qualifier=("The source seconds were divided evenly by their observed row counts. Rate settings define nominal row-thinning ratios, not measured acquisition Hz; physical sample-index smoothing spans vary. Repetitions and label conflicts remain in the source audit. " if reconstructed else "")+("This is explicitly a processed-input diagnostic and does not resolve the raw-acquisition reviewer requirement (R07). Upstream high-rate processing cannot be undone. " if processed else "")+RATE
            rate_axis="Nominal rate setting (Hz); row-thinning ratio" if reconstructed else "Retained input sampling rate (Hz)"
            _overall_curve(bundle,rates,"S15",rate_title+": overall performance","target_hz",rate_axis,[5,7,10,25],qualifier)
            _class_curves(bundle,rate_classes,"S16",rate_title+": behavior F1","target_hz",rate_axis,[5,7,10,13,18],qualifier)
            _ablation(bundle,_family(native,"sensors",baseline_id),"S17","Sensor-feature ablation",[9,15,16,17],"The actual feature families and definitions are recorded. Rotation-invariant summaries and acceleration-only features are separate tested configurations, not inferred from permutation importance.",labels)
            _ablation(bundle,_family(native,"pose",baseline_id),"S18","Sensor-frame pitch/roll ablation",[16,17],"Pitch and roll are gravity-derived sensor-frame features. They do not establish anatomical head or neck orientation without collar-axis calibration. The configuration comparison measures the actual added features only.",labels)
            _effect_plot(bundle,frames["paired_effects.csv"],labels)
            _coverage(bundle,frames["scenario_coverage.csv"],labels)
            _runtime(bundle,frames["campaign_timings.csv"],labels)
            _rare_effects(bundle,frames["paired_class_effects.csv"],labels)
            _sensor_removal_outputs(bundle,frames,scenarios,baseline_id,labels)
            # Optional reviewer policies receive their own plots only when requested.
            for family,identifier,title,reviewers,caption in [
                ("other_policy","S23","Other-label policy sensitivity",[18],"Changing the retained class set changes the problem and denominator. Treat the comparison as a label-policy sensitivity analysis."),
                ("temporal_holdout","S24","Validation-target comparison",[2,4,15],"Blocked-time and new-animal evaluation answer different prediction questions. Their estimates are descriptive and are not treated as a matched effect unless the actual held-out support permits it.")]:
                if any(family in item.get("groups",[]) for item in scenarios):
                    _ablation(bundle,_family(native,family,baseline_id),identifier,title,reviewers,caption,labels)
            bundle.manifest["limitations"]=list(campaign_result.get("limitations",[]))+[NATIVE,COMMON,UNCERTAINTY,RATE,
                "Generated evidence is not automatic reviewer acceptance. Author annotation/synchronization records, physical calibration, manuscript edits and a versioned external release still require verification.",
                "The combined figure atlas embeds baseline PNG panels for portability; separate baseline PDF/SVG downloads preserve their vector graphics.",
                "Invalid, skipped or failed settings have no imputed metric. A curve cannot establish optimal deployment settings without independent validation after selection."]
            return bundle.finish(introduction="Combined primary baseline figures, prespecified sensitivity analyses and exact supplementary tables. Original Fig. 1/2/3/4/6 roles are retained; F05 and all S/CT identifiers are proposed revision numbering. The long-form T01_full replaces the original duration comparison only after author review. Every value is traced to a frozen run artifact; documentary gaps remain pending.",reviewer_notes={
                1:"Verify reviewer access, a versioned public archive and an actual DOI; local exports are not a public release.",
                6:"Review native-window coverage and each pair's common-time effect together; do not select a best setting and call it untouched validation.",
                7:"Only verified raw-input sampling experiments address acquisition-rate sensitivity. Processed-input diagnostics and runtime plots do not prove hardware or battery savings.",
                12:"Reconcile supplied recording summaries, video denominators, annotation selection and excluded observations.",
                15:"Animal/site transfer remains limited by the sampled animals, cohorts, sites and calibration evidence.",
                17:"Review calibration and physical sensor-axis meaning before interpreting added pitch/roll or cross-collar transfer.",
                20:"Provide actual synchronization uncertainty, night-observation methods and measured observer agreement.",
                29:"Revise the scientific-gap and comparative-citation claims in the actual manuscript.",
                30:"Correct HMM terminology in the actual manuscript.",
                31:"Verify the Word bibliography, supplement availability and figure/table numbering.",
                32:"Verify cohort/animal identities and collar deployment records."})
    except BaseException:
        bundle.abort();raise
