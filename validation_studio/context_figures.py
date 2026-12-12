"""Reproducible, publication-style context figures without fitting a model.

Study figures consume an explicit evidence JSON. Mechanism figures are labelled
illustrations. Importance plots accept recorded held-out permutation results and
never infer importance from model scores, feature names, or synthetic numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd


INK = "#20333D"
TEAL = "#007D88"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GOLD = "#E69F00"
GREY = "#7A858B"
LIGHT = "#E8EEF0"
STYLE = {"font.family": "DejaVu Sans", "font.size": 9,
         "axes.titlesize": 11, "axes.labelsize": 9,
         "text.color": INK, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK,
         "axes.edgecolor": "#A5B2B7", "axes.linewidth": .65,
         "axes.spines.top": False, "axes.spines.right": False,
         "figure.facecolor": "white", "axes.facecolor": "white",
         "savefig.facecolor": "white", "pdf.fonttype": 42,
         "ps.fonttype": 42, "svg.fonttype": "none"}


def compact_count(value):
    """Human-readable figure annotations; exact counts remain in data exports.

    Counts below 1,000 are exact integers. Larger values use one decimal and
    K/M/B/T suffixes. A rounding boundary such as 999,999 becomes 1.0M rather
    than 1000.0K. Missing values remain NA. Scientific notation is never used.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not math.isfinite(number):
        return "NA"
    magnitude = abs(number)
    if magnitude < 1000:
        return str(int(number)) if number.is_integer() else f"{number:.1f}"
    units = [(1e3, "K"), (1e6, "M"), (1e9, "B"), (1e12, "T")]
    index = max(i for i, (base, _) in enumerate(units) if magnitude >= base)
    while index < len(units) - 1 and round(magnitude / units[index][0], 1) >= 1000:
        index += 1
    base, suffix = units[index]
    return f"{number / base:.1f}{suffix}"


def _finish(fig, output_dir, stem, title, caption, sources):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for suffix in ("pdf", "svg", "png"):
        path = folder / f"{stem}.{suffix}"
        kwargs = {"dpi": 300} if suffix == "png" else {}
        fig.savefig(path, bbox_inches="tight", pad_inches=.12, **kwargs)
        paths[suffix] = path.name
    plt.close(fig)
    return {"id": stem, "title": title, "caption": caption,
            "sources": sources, "files": paths}


def _panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", pad=12)


def _clean_axis(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=LIGHT, linewidth=.7)
    ax.set_axisbelow(True)


def _group_label(value):
    labels={"acceleration":"Acceleration", "magnetometry":"Magnetometer",
            "posture":"Sensor direction", "VeDBA":"VeDBA", "local_1s":"Local · 1 s"}
    value=str(value)
    if value in labels:
        return labels[value]
    match=re.fullmatch(r"ctx_(\d+)s_minus_(\d+)s",value)
    if match:
        return f"Contrast · {match[1]} − {match[2]} s"
    match=re.fullmatch(r"(ctx|motion)_(\d+)s",value)
    if match:
        return f"{'Context' if match[1]=='ctx' else 'Movement'} · {match[2]} s"
    return value.replace("_"," ")


def _mechanism(output_dir):
    fig = plt.figure(figsize=(8.5, 6.8))
    grid = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.35, 1.25], hspace=.78)
    ax = fig.add_subplot(grid[0])
    t = np.linspace(-16, 16, 1281)
    activity = .13 + .11 * np.sin(t * .45)**2 + .72 * np.exp(-((t + .1)/2.3)**2)
    trace = activity * (np.sin(2 * np.pi * 1.7 * t) + .27 * np.sin(2 * np.pi * 3.4 * t))
    for width, color in [(30, LIGHT), (10, "#D5E9F0"), (3, "#B5DBDC")]:
        ax.axvspan(-width/2, width/2, color=color, zorder=0)
    ax.axvspan(-.5, .5, color=ORANGE, alpha=.17, zorder=1)
    ax.plot(t, trace, color=INK, lw=.8)
    ax.axvline(0, color=ORANGE, lw=1.1)
    ax.set_xlim(-16, 16)
    ax.set_ylim(-1.5, 1.5)
    ax.set_yticks([])
    ax.set_xticks([-15, -5, 0, 5, 15])
    ax.set_xlabel("Time relative to target midpoint (s)")
    ax.set_ylabel("Illustrative signal\n(arbitrary units)")
    ax.text(.99, .98, "ILLUSTRATION — NOT A RECORDED SENSOR TRACE", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color=GREY)
    _panel(ax, "A", "One target, several temporal scales")
    ax.spines[["left", "right", "top"]].set_visible(False)

    ax = fig.add_subplot(grid[1])
    for y, width, color, label in [(3, 1, ORANGE, "1 s target · original local features"),
                                  (2, 3, TEAL, "3 s context"),
                                  (1, 10, BLUE, "10 s context"),
                                  (0, 30, GREY, "30 s context")]:
        ax.plot([-width/2, width/2], [y, y], color=color, lw=8, solid_capstyle="butt")
        ax.plot([-width/2, width/2], [y, y], "|", color=color, ms=14)
        ax.text(17, y, label, va="center", fontsize=9)
    ax.axvline(0, color=INK, lw=.6, ls=":")
    ax.set_xlim(-16, 36)
    ax.set_ylim(-.55, 3.5)
    ax.axis("off")
    _panel(ax, "B", "Centered context describes before and after the target")

    ax = fig.add_subplot(grid[2])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    boxes = [(.00, .31, "49 local features", "Seven statistics × seven channels", ORANGE),
             (.365, .37, "55 context features", "15 summaries × 3 widths\n+ 10 short–long contrasts", TEAL),
             (.79, .21, "104 features", "XGBoost\n1 s prediction", INK)]
    for left, width, headline, body, color in boxes:
        ax.add_patch(Rectangle((left, .13), width, .73, facecolor=color, alpha=.07, edgecolor=color, lw=.9))
        ax.text(left+width/2, .67, headline, ha="center", va="center", weight="bold", color=color, fontsize=11)
        ax.text(left+width/2, .36, body, ha="center", va="center", fontsize=8.5, linespacing=1.5)
    ax.text(.338, .5, "+", ha="center", va="center", fontsize=19)
    ax.annotate("", xy=(.781, .5), xytext=(.744, .5), arrowprops={"arrowstyle": "->", "color": INK})
    fig.text(.125, .005, "Fixed 3/10/30 s widths · labels define targets, not sensor summaries · centered context is for offline analysis",
             fontsize=8, color=GREY)
    return _finish(fig, output_dir, "CM01_multitemporal_mechanism", "A multiscale representation for one-second predictions",
        "Illustrative mechanism of the completed context_v1 representation: the original 49 local statistics plus 15 context summaries at each of 3, 10 and 30 seconds and ten short–long contrasts, giving 104 candidate features. The one-second target is unchanged. Colored widths are total centered durations. The trace is an illustration, not a recorded animal signal. Actual context is bounded by recording and validation partitions; neither behavioral class nor bout identity is a predictor. Future-facing context makes this an offline representation.",
        ["docs/multitemporal-features.md", "docs/multitemporal-feature-definitions.csv"])


def _context_policy(output_dir):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.5), gridspec_kw={"height_ratios": [1.2, 1]}, constrained_layout=True)
    ax = axes[0]
    t = np.linspace(-17, 17, 1400)
    trace = .18*np.sin(t*4.1) + .07*np.cos(t*8.3) + .33*np.exp(-(t/3.1)**2)*np.sin(t*11)
    ax.plot(t, trace+1.05, color=INK, lw=.7)
    ax.axvspan(-15, 15, color=TEAL, alpha=.075)
    for start, end, label, color in [(-17,-4,"Unlabelled (0)",LIGHT), (-4,3,"Labelled behavior", "#C6E3E4"), (3,17,"Unlabelled (0)",LIGHT)]:
        ax.add_patch(Rectangle((start, .05), end-start, .42, color=color, ec="white", lw=1))
        ax.text((start+end)/2, .26, label, ha="center", va="center", fontsize=8)
    ax.add_patch(Rectangle((-.5, .02), 1, 1.65, facecolor=ORANGE, alpha=.18, edgecolor=ORANGE, lw=1.2))
    ax.annotate("Labelled 1 s target", xy=(0, 1.35), xytext=(3.5, 1.78), fontsize=9,
                color=ORANGE, arrowprops={"arrowstyle":"->", "color":ORANGE})
    ax.annotate("", xy=(-15, .72), xytext=(15, .72), arrowprops={"arrowstyle":"|-|", "color":TEAL, "lw":1.3})
    ax.text(-10, .8, "Sensor context includes unlabelled observations", color=TEAL, fontsize=9)
    ax.set_xlim(-17, 17); ax.set_ylim(-.05, 2.1)
    ax.set_xticks([-15, -5, 0, 5, 15]); ax.set_yticks([])
    ax.set_xlabel("Time relative to target midpoint (s)")
    ax.spines[["left","top","right"]].set_visible(False)
    ax.text(.99,.98,"ILLUSTRATIVE SIGNAL AND ANNOTATIONS",transform=ax.transAxes,
            ha="right",va="top",fontsize=7,color=GREY)
    _panel(ax, "A", "Revised continuous input: keep context, supervise labelled centers")

    ax = axes[1]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _panel(ax, "B", "A held-out animal never contributes to model fitting")
    blocks = [(.0, .60, .43, .28, "Training animals", "Features → inner tuning → fit", TEAL),
              (.56, .60, .44, .28, "Held-out animal", "Same feature rules → score once", BLUE)]
    for x,y,w,h,title,body,color in blocks:
        ax.add_patch(Rectangle((x,y),w,h, facecolor=color, alpha=.08, edgecolor=color, lw=1))
        ax.text(x+w/2,y+h*.70,title,ha="center",va="center",weight="bold",color=color)
        ax.text(x+w/2,y+h*.26,body,ha="center",va="center",fontsize=8)
    ax.plot([.495,.495],[.52,.95], ls="--", color=GREY, lw=1)
    ax.text(.495,.45,"Separate sensor streams; preprocessing is fitted on training data",ha="center",fontsize=8.5)
    ax.text(.02,.22,"Context boundaries",weight="bold",fontsize=9)
    ax.text(.27,.22,"Animal · session · true recording gap · validation partition",fontsize=9)
    ax.text(.02,.07,"No boundary at",weight="bold",fontsize=9)
    ax.text(.27,.07,"A class change or a labelled / unlabelled transition",fontsize=9)
    return _finish(fig, output_dir, "CM02_continuous_context_policy", "Continuous context with independent animal validation",
        "Proposed revised-input policy, shown schematically. Label 0, including Other, contributes valid neighboring sensor observations to features but never supplies a supervised target class. The trace and annotation positions are illustrative. Context crosses annotation transitions, while animal, session, recording-gap and validation boundaries remain intact. The entire held-out animal is excluded from model fitting and hyperparameter selection; its own sensor stream supplies its test features. Every inner training/validation partition applies the same separation. This figure describes the revised pipeline, not the older result set plotted in CM03–CM05.",
        ["docs/context-next-tests.md"])


def _observed_comparison(evidence, output_dir):
    current = evidence["current_overall"]; old = evidence["previous_report_values"]["primary_1s"]
    classes = [r["label"] for r in evidence["per_class"]]
    latest = {r["label"]:float(r["recall"])*100 for r in evidence["per_class"]}
    previous = evidence["previous_pdf_recall_percent_rounded"]["primary_1s"]
    fig = plt.figure(figsize=(9.1, 4.9))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.85], wspace=.6, hspace=.65)
    legend_handles=[]
    for i,(metric,title,multiplier,fmt,limits) in enumerate([
            ("accuracy","A   Overall accuracy",100,"{:.1f}%",(0,100)),
            ("macro_f1","B   Macro F1",1,"{:.3f}",(0,1))]):
        ax = fig.add_subplot(grid[i,0])
        values=[float(old[metric])*multiplier, float(current[metric])*multiplier]
        ax.hlines([1,0],0,values,color=LIGHT,lw=8)
        for y,value,color,marker in [(1,values[0],GREY,"o"),(0,values[1],TEAL,"D")]:
            ax.scatter(value,y,s=55,color=color,marker=marker,zorder=3)
            ax.text(value+(limits[1]*.045),y,fmt.format(value),va="center",weight="bold",color=color,fontsize=10)
        ax.set_yticks([1,0],["Local (49)","Context (104)"])
        ax.set_xlim(*limits);ax.set_ylim(-.6,1.6)
        ax.set_title(title,loc="left",weight="bold",pad=11)
        _clean_axis(ax)
        if metric=="accuracy":ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax=fig.add_subplot(grid[:,1])
    for y,label in enumerate(classes):
        a,b=previous[label],latest[label]
        ax.plot([a,b],[y,y],color="#ADB8BD",lw=2,zorder=1)
        h1=ax.scatter(a,y,s=40,color=GREY,marker="o",zorder=3)
        h2=ax.scatter(b,y,s=46,color=TEAL,marker="D",zorder=3)
        ax.text(104,y,f"{b:.1f}%",va="center",fontsize=9,color=TEAL)
        if not legend_handles:legend_handles=[h1,h2]
    ax.set_yticks(range(len(classes)),classes);ax.invert_yaxis()
    ax.set_xlim(0,119);ax.set_xticks([0,25,50,75,100])
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xlabel("Recall of the true behavior")
    _panel(ax,"C","Which behaviors changed?")
    _clean_axis(ax)
    fig.legend(legend_handles,["Earlier local report","Latest context report"],loc="upper left",bbox_to_anchor=(.53,.13),frameon=False,ncol=2,fontsize=8,handletextpad=.3,columnspacing=1)
    fig.subplots_adjust(bottom=.23,top=.88)
    fig.suptitle("Observed performance with additional temporal context",x=.125,y=.99,ha="left",weight="bold",fontsize=13)
    fig.text(.125,.015,"Descriptive comparison of supplied reports · animal holdouts · 107,014 evaluated 1 s windows\nNo paired effect interval is available; earlier recall values are rounded to one decimal.",fontsize=8,color=GREY,linespacing=1.5)
    return _finish(fig,output_dir,"CM03_observed_context_comparison","Observed changes in aggregate and class performance",
        "The supplied local-feature report (49 candidates) and later context report (104 candidates) show accuracy 0.640813 and 0.741239, and Macro F1 0.565641 and 0.630756, respectively. Points in panel C show class recall; context recall is annotated. The earlier PDF gives class recalls rounded to one decimal percentage point. Both reports describe held-out-animal evaluation with 107,014 one-second windows, but the fresh matched-reference child report and paired uncertainty are not supplied, so these are descriptive changes rather than a paired effect estimate. Gains are not universal: Running recall falls from 18.5% to 13.1%. The older reports use the previous input and reconstructed clock; these are not results from the revised continuous millisecond input.",
        evidence["provenance"]["study_sources"])


def _running_diagnosis(evidence,output_dir):
    rows=[r for r in evidence["confusion"] if r["true_class"]=="Running"]
    rows=sorted(rows,key=lambda r:int(r["count"]),reverse=True)
    animals=[r for r in evidence["per_animal_class"] if r["label"]=="Running"]
    fig,axes=plt.subplots(1,2,figsize=(9.1,4.4),gridspec_kw={"width_ratios":[1.25,1]},constrained_layout=True)
    ax=axes[0]; values=np.asarray([int(r["count"]) for r in rows]); total=int(values.sum())
    colors=[TEAL if r["predicted_class"]=="Running" else ORANGE if r["predicted_class"]=="Trotting" else GREY for r in rows]
    ax.barh(range(len(rows)),values/total*100,color=colors,height=.58)
    for y,value in enumerate(values):ax.text(value/total*100+1.3,y,f"{value:,}  ({value/total*100:.1f}%)",va="center",fontsize=8.5)
    ax.set_yticks(range(len(rows)),[r["predicted_class"] for r in rows]);ax.invert_yaxis()
    ax.set_xlim(0,82);ax.set_xticks([0,20,40,60]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xlabel("Prediction among 275 true Running windows")
    _panel(ax,"A","Running is mostly confused with Trotting")
    _clean_axis(ax)
    ax=axes[1]; supports=[int(r["support"]) for r in animals]
    ax.barh(range(len(animals)),supports,color=[ORANGE]+[BLUE]*6,height=.58)
    for y,value in enumerate(supports):ax.text(value+4,y,f"{value}",va="center",fontsize=9)
    ax.set_yticks(range(len(animals)),[r["animal_id"] for r in animals]);ax.invert_yaxis()
    ax.set_xlim(0,225);ax.set_xticks([0,50,100,150,200]);ax.set_xlabel("True Running windows per animal")
    _panel(ax,"B","68% of Running belongs to DT1")
    _clean_axis(ax)
    fig.suptitle("Why Running needs a separate, carefully controlled test",x=.02,ha="left",weight="bold",fontsize=13)
    return _finish(fig,output_dir,"CM04_running_diagnosis","Running confusion and concentration among animals",
        "Latest supplied context report, with exact one-second held-out counts. Of 275 true Running windows, 155 are predicted Trotting, 56 Walking and 36 Running. DT1 contributes 187 of 275 Running windows (68.0%); when DT1 is held out, the other animals supply only 88 Running evaluation-window equivalents. Denser training windows can vary temporal alignment but do not add independent animals or new behavior bouts. The figure motivates a training-only dense-window test and a separate Trotting/Running pooled-label test. It does not predict their benefit.",
        evidence["provenance"]["study_sources"][:1])


def _confusion(evidence,output_dir):
    labels=[r["label"] for r in evidence["per_class"]]
    lookup={(r["true_class"],r["predicted_class"]):int(r["count"]) for r in evidence["confusion"]}
    counts=np.asarray([[lookup[(a,b)] for b in labels] for a in labels],dtype=np.int64)
    pct=counts/counts.sum(axis=1,keepdims=True)*100
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.6))
    for ax,data,title,normalised in [(axes[0],counts,"A   Held-out counts",False),(axes[1],pct,"B   Row-normalized percentages",True)]:
        ax.imshow(data,cmap="Blues",vmin=0,vmax=100 if normalised else int(counts.max()),aspect="equal")
        for i in range(len(labels)):
            for j in range(len(labels)):
                value=data[i,j]
                ax.text(j,i,f"{value:.1f}" if normalised else compact_count(value),ha="center",va="center",fontsize=8.5,
                        color="white" if value>(55 if normalised else counts.max()*.5) else INK)
        ax.set_xticks(range(len(labels)),labels,rotation=40,ha="right")
        ax.set_yticks(range(len(labels)),labels)
        ax.set_xlabel("Predicted behavior");ax.set_ylabel("True behavior")
        ax.set_title(title,loc="left",weight="bold",pad=12)
        ax.spines[:].set_visible(False);ax.tick_params(length=0)
        ax.set_xticks(np.arange(-.5,len(labels),1),minor=True);ax.set_yticks(np.arange(-.5,len(labels),1),minor=True)
        ax.grid(which="minor",color="white",linewidth=1);ax.tick_params(which="minor",length=0)
    fig.suptitle("Temporal-context XGBoost: independent-animal confusion matrices",x=.08,y=.99,ha="left",weight="bold",fontsize=13)
    fig.subplots_adjust(left=.09,right=.99,bottom=.24,top=.85,wspace=.39)
    fig.text(.09,.035,"107,014 out-of-fold 1 s predictions · 7 animals · count labels abbreviated at 1,000 (K = thousand)\nExact counts are retained in context_confusion_exact.csv; empty classes would have undefined row percentages.",fontsize=8,color=GREY,linespacing=1.5)
    pd.DataFrame(evidence["confusion"]).to_csv(Path(output_dir)/"context_confusion_exact.csv",index=False)
    return _finish(fig,output_dir,"CM05_context_confusion","Latest context model confusion matrices",
        "XGBoost out-of-fold predictions from the supplied multitemporal report. Left: counts with compact one-decimal K/M labels. Right: percentage within each true behavior, shown to one decimal; these are recalls by prediction destination, not precision. Numeric counts are unchanged in context_confusion_exact.csv. Color scales differ between panels: counts use their observed maximum and row percentages use 0–100. Labels and data correspond to the previous seven-class input, not the planned revised-data experiments.",
        evidence["provenance"]["study_sources"][:1])


def _recorded_context(evidence, evidence_path, output_dir):
    info=evidence.get("recorded_excerpt")
    if not info:
        return None
    frame=pd.read_csv(Path(evidence_path).parent/info["csv"])
    times=pd.to_datetime(frame["timestamp"])
    transition=pd.Timestamp(info["annotation_transition"])
    t=(times-transition).dt.total_seconds().to_numpy()
    visible=(t>=-20)&(t<=25)
    fig,axes=plt.subplots(2,1,figsize=(9.1,5.7),gridspec_kw={"height_ratios":[1.6,1]},sharex=True)
    ax=axes[0]
    ax.axvspan(-20,0,color=LIGHT,alpha=.8)
    ax.axvspan(4,5,color=ORANGE,alpha=.18)
    for column,color,name in [("acc_x",TEAL,"Acceleration x"),("acc_y",BLUE,"Acceleration y"),("acc_z",GOLD,"Acceleration z")]:
        ax.plot(t[visible],frame.loc[visible,column],color=color,lw=.8,label=name)
    ax.axvline(0,color=GREY,ls="--",lw=.8)
    lo=float(frame.loc[visible,["acc_x","acc_y","acc_z"]].min().min())
    hi=float(frame.loc[visible,["acc_x","acc_y","acc_z"]].max().max())
    ax.set_ylim(lo-.12*(hi-lo),hi+.28*(hi-lo))
    ax.text(-19,hi+.13*(hi-lo),"Unlabelled (0)",color=GREY,fontsize=9)
    ax.text(.8,hi+.13*(hi-lo),"Sleeping annotation (8)",color=TEAL,fontsize=9)
    ax.set_ylabel("Raw acceleration\n(exported sensor units)")
    ax.legend(loc="lower right",ncol=3,fontsize=8,frameon=False)
    _panel(ax,"A","Recorded signal crosses a label transition")
    ax=axes[1]
    ax.axvspan(-20,0,color=LIGHT,alpha=.8)
    ax.axvline(0,color=GREY,ls="--",lw=.8)
    for y,width,color,label in [(3,1,ORANGE,"1 s Sleeping target"),(2,3,TEAL,"3 s context"),(1,10,BLUE,"10 s context"),(0,30,GREY,"30 s context")]:
        ax.plot([4.5-width/2,4.5+width/2],[y,y],lw=7,color=color,solid_capstyle="butt")
        ax.text(21,y,label,va="center",fontsize=8.5,color=color)
    ax.axvline(4.5,color=ORANGE,lw=.65,ls=":")
    ax.set_xlim(-20,34);ax.set_ylim(-.7,3.8)
    ax.set_yticks([]);ax.set_xticks([-20,-10,0,10,20,30])
    ax.set_xlabel("Seconds from the Sleeping annotation onset at 19:15:44.000")
    ax.spines[["left","top","right"]].set_visible(False)
    _panel(ax,"B","The context includes preceding unlabelled measurements")
    fig.suptitle("A continuous recording makes pre-event context available",x=.125,y=.99,ha="left",weight="bold",fontsize=13)
    fig.subplots_adjust(top=.86,bottom=.18,hspace=.46)
    fig.text(.125,.025,"DT2 · 13 August 2024 · source 168_DT2.txt, lines 3100–3800\nMeasured timestamps and raw axes; target position is an example, not a fitted prediction or a behavior inference.",fontsize=8,color=GREY,linespacing=1.5)
    return _finish(fig,output_dir,"CM06_recorded_context_example","Recorded continuous sensor context at a label transition",
        "A real DT2 excerpt from the revised input, not a synthetic trace. The Sleeping annotation begins at 19:15:44.000 on 13 August 2024. Raw x/y/z acceleration is plotted with its recorded millisecond timing and exported units. The illustrated target is the one-second interval four seconds after annotation onset. Its centered 3-, 10- and 30-second context is available on both sides; longer context includes measurements labeled 0. Label 0 is not inferred to be any behavior, and no predictions or model-derived feature values are shown. The plotting interval is a documented illustrative selection, not a representative or randomly sampled recording. The 701-row source excerpt and extraction metadata are archived with the figure; the plotted view uses -20 to +25 seconds around the annotation transition.",
        [info["source_url"],info["csv"],info["metadata"]])


def build_context_paper_figures(output_dir, evidence_path):
    """Write the documented figures and a machine-readable manifest."""
    evidence=json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    with plt.rc_context(STYLE):
        records=[_mechanism(folder),_context_policy(folder),_observed_comparison(evidence,folder),
                 _running_diagnosis(evidence,folder),_confusion(evidence,folder)]
        recorded=_recorded_context(evidence,evidence_path,folder)
        if recorded is not None:
            records.append(recorded)
    manifest={"schema_version":1,"evidence":Path(evidence_path).name,"figures":records,
              "limits":evidence["limitations"],"provenance":evidence["provenance"]}
    (folder/"context_figures_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    text=["# Multitemporal paper figures", "", "Reproduce from the repository root:", "", "```sh", "python scripts/build_context_paper_figures.py", "```", "", "Each figure is supplied as editable SVG, vector PDF and 300 dpi PNG. CM01–CM02 are explicit illustrations; CM03–CM05 contain recorded results; CM06 displays an attributed raw recording excerpt. No importance values were available in the supplied run.", ""]
    for record in records:
        text += [f"## {record['id']}: {record['title']}", "", record["caption"], "", " | ".join(f"[{suffix.upper()}]({name})" for suffix,name in record["files"].items()), "", "Sources: "+"; ".join(record["sources"]), ""]
    text += ["## Provenance and comparison limits","",*['- '+s for s in evidence["limitations"]],"", "Exact source filenames and SHA-256 hashes are recorded in context_evidence.json. The revised continuous-data experiment has not been run by this plotting script. No significance test or invented confidence interval is shown.", ""]
    (folder/"README.md").write_text("\n".join(text),encoding="utf-8")
    return manifest


def summarize_importance(raw):
    """Average repetitions within folds, preserving class and score semantics.

    Macro-F1 drops repeated on per-class rows represent the same permutation;
    deduplicate them before averaging. Different held-out animals are never
    silently pooled, and negative measured drops are preserved.
    """
    frame=pd.DataFrame(raw).copy()
    required={"model","fold","scope","family","class","repeat"}
    if frame.empty or not required.issubset(frame):
        return pd.DataFrame(),pd.DataFrame()
    for name in ["macro_f1_drop","recall_drop","f1_drop","support","full_heldout_class_support","n_evaluated"]:
        frame[name]=pd.to_numeric(frame.get(name,pd.Series(np.nan,index=frame.index)),errors="coerce")
    if "sampling" not in frame:
        frame["sampling"]="not recorded"
    keys=["model","fold","scope","family"]
    joint=frame.drop_duplicates(keys+["repeat"])
    macro=joint.groupby(keys,as_index=False,sort=False).agg(
        mean_macro_f1_drop=("macro_f1_drop","mean"),sd_macro_f1_drop=("macro_f1_drop","std"),
        repeats=("macro_f1_drop","count"),n_evaluated=("n_evaluated","max"),sampling=("sampling","first"))
    per_class=frame.groupby(keys+["class"],as_index=False,sort=False).agg(
        mean_recall_drop=("recall_drop","mean"),mean_f1_drop=("f1_drop","mean"),
        sd_recall_drop=("recall_drop","std"),repeats=("recall_drop","count"),
        support=("support","max"),full_heldout_class_support=("full_heldout_class_support","max"),
        n_evaluated=("n_evaluated","max"),sampling=("sampling","first"))
    return macro,per_class


def plot_importance_from_csv(csv_path, output_dir, *, prefix="context_importance"):
    """Plot *measured* signed group/scale, class and individual-feature drops.

    Input: engine importance_raw.csv with model, fold, scope, family, class,
    repeat, macro_f1_drop, recall_drop, f1_drop, support and n_evaluated. The
    returned manifest explicitly remains unavailable for empty/incompatible data.
    The function does not fit models or run permutations.
    """
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    try:raw=pd.read_csv(csv_path)
    except (FileNotFoundError,pd.errors.EmptyDataError):raw=pd.DataFrame()
    macro,per_class=summarize_importance(raw)
    manifest={"source":str(csv_path),"figures":[],"status":"unavailable",
              "reason":"No completed signed permutation results with compatible columns."}
    if not macro.empty and macro["mean_macro_f1_drop"].notna().any():
        macro.to_csv(folder/f"{prefix}_fold_macro_f1.csv",index=False)
        per_class.to_csv(folder/f"{prefix}_fold_class_metrics.csv",index=False)
        manifest.update(status="generated",reason="")
        with plt.rc_context(STYLE):
            for model in macro["model"].unique():
                safe=re.sub(r"[^A-Za-z0-9_-]+","_",str(model))
                sub=macro.loc[macro["model"]==model]
                grouped=sub.loc[sub["scope"].isin(["sensor_family","context_scale"])]
                if not grouped.empty:
                    fig,axes=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
                    for ax,scope,title in zip(axes,["sensor_family","context_scale"],["Sensor families","Temporal scales"]):
                        part=grouped.loc[grouped["scope"]==scope]
                        rank=part.groupby("family")["mean_macro_f1_drop"].mean().sort_values()
                        for y,family in enumerate(rank.index):
                            values=part.loc[part["family"]==family,"mean_macro_f1_drop"].dropna()*100
                            ax.scatter(values,np.full(len(values),y),s=18,color=GREY,alpha=.55)
                            ax.scatter(values.mean(),y,s=45,marker="D",color=TEAL,zorder=3)
                        ax.axvline(0,color=INK,lw=.8);ax.set_yticks(range(len(rank)),[_group_label(x) for x in rank.index])
                        if rank.empty:
                            ax.text(.5,.5,"No recorded groups",ha="center",va="center",transform=ax.transAxes,color=GREY)
                        ax.set_xlabel("Signed Macro F1 decrease (percentage points)");ax.set_title(title,loc="left",weight="bold");_clean_axis(ax)
                    fig.suptitle(f"{model}: held-out group permutation importance",weight="bold")
                    manifest["figures"].append(_finish(fig,folder,f"{prefix}_{safe}_groups","Signed group and temporal-scale importance",
                        "Joint permutations of recorded feature groups. Grey dots are held-out-fold means across permutation repeats; teal diamonds are equal-fold means. Values are signed Macro F1 decreases in percentage points. Negative values are retained. These are descriptive fold summaries, not confidence intervals or causal effects. Correlated groups may substitute for one another. Sensor-family and temporal-scale groups overlap and must not be summed.",[str(csv_path)]))
                    detail=per_class.loc[(per_class["model"]==model)&per_class["scope"].isin(["sensor_family","context_scale"])].copy()
                    detail["group"]=detail["family"].map(_group_label)
                    means=detail.groupby(["class","group"])["mean_recall_drop"].mean().unstack()*100
                    if means.size and np.isfinite(means.to_numpy()).any():
                        fig,ax=plt.subplots(figsize=(max(7.5,len(means.columns)*.9),4.8))
                        data=means.to_numpy();extent=max(float(np.nanmax(np.abs(data))),.01)
                        im=ax.imshow(np.ma.masked_invalid(data),cmap="RdBu_r",vmin=-extent,vmax=extent,aspect="auto")
                        for i in range(len(means)):
                            for j in range(len(means.columns)):
                                value=data[i,j];label="NA" if not np.isfinite(value) else f"{value:.1f}"
                                ax.text(j,i,label,ha="center",va="center",fontsize=8,color="white" if abs(value)>extent*.58 else INK)
                        ax.set_xticks(range(len(means.columns)),means.columns,rotation=45,ha="right")
                        ax.set_yticks(range(len(means)),means.index);ax.set_title(f"{model}: class recall decrease after grouped permutation",loc="left",weight="bold",pad=12)
                        fig.colorbar(im,ax=ax,fraction=.035,label="Signed recall decrease (percentage points)")
                        fig.tight_layout()
                        manifest["figures"].append(_finish(fig,folder,f"{prefix}_{safe}_class_recall","Class-specific signed group importance",
                            "Equal-fold means of repeat-averaged held-out recall decreases, in percentage points. Undefined class/fold rates are omitted, not replaced with zero. Fold-level support and eligible repetitions are exported in the accompanying CSV. Negative values are retained; large values describe reliance of the fitted classifier on the jointly permuted group, not unique or causal information. Groups overlap and do not partition total importance.",[str(csv_path)]))
                individual=sub.loc[sub["scope"]=="feature"]
                if not individual.empty:
                    rank=individual.groupby("family")["mean_macro_f1_drop"].mean().sort_values(ascending=False).head(20).sort_values()
                    fig,ax=plt.subplots(figsize=(9,max(4.2,len(rank)*.28)))
                    for y,family in enumerate(rank.index):
                        values=individual.loc[individual["family"]==family,"mean_macro_f1_drop"].dropna()*100
                        ax.scatter(values,np.full(len(values),y),s=15,color=GREY,alpha=.5)
                        ax.scatter(values.mean(),y,s=35,color=TEAL,marker="D",zorder=3)
                    ax.set_yticks(range(len(rank)),rank.index,fontsize=8);ax.axvline(0,color=INK,lw=.8)
                    ax.set_xlabel("Signed Macro F1 decrease (percentage points)")
                    ax.set_title(f"{model}: up to 20 highest individual-feature mean drops",loc="left",weight="bold",pad=12)
                    _clean_axis(ax);fig.tight_layout()
                    manifest["figures"].append(_finish(fig,folder,f"{prefix}_{safe}_features","Individual-feature permutation importance",
                        "Individual-feature signed Macro F1 decreases from recorded permutations. Grey dots are repeat-averaged held-out-fold results, and diamonds are equal-fold means. Up to 20 features with the largest mean drop are displayed. Read n_evaluated and sampling in the source: a capped uniform held-out sample may give sparse rare-class coverage. Small individual importance can result from correlated substitutes; group plots are the main interpretation. This ranking is descriptive and must not be fed back into the reported outer test.",[str(csv_path)]))
    (folder/f"{prefix}_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest
