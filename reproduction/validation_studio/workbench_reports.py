"""Immediate, self-contained HTML evidence for screening and progressive CV.

These reports contain measured tables and vector charts, require no network or
JavaScript, and never reuse screening scores as full cross-validation results.
"""
from __future__ import annotations

import csv
import html
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .metrics import evaluate
from .runtime import digest, read_json, write_json, _replace_with_retry


def _e(value):
    return html.escape(str("" if value is None else value), quote=True)


def _number(value, digits=3, percent=False):
    if value is None or not isinstance(value, (float, int, np.number)) or not np.isfinite(value):
        return '<span class="unavailable">Unavailable</span>'
    return f"{value:.1%}" if percent else f"{value:.{digits}f}"


def _signed(value, percent=False):
    if value is None or not np.isfinite(value):
        return '<span class="unavailable">Unavailable</span>'
    cls = "positive" if value > 0 else "negative" if value < 0 else ""
    return f'<span class="{cls}">{value*100:+.1f} pp</span>' if percent else f'<span class="{cls}">{value:+.3f}</span>'


def _count(value):
    return f"{int(value):,}" if value is not None else "Unavailable"


def _atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        _replace_with_retry(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _csv(path, rows, columns):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(path, stream.getvalue())


CSS = """
:root{color-scheme:light;--ink:#183a39;--muted:#617772;--line:#d9e4df;--green:#176d5c;--paper:#f2f6f2;--amber:#805b15;--red:#a1443f}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1220px;margin:auto;padding:28px}header{background:#153f3b;color:#fff;padding:28px;border-radius:18px;margin-bottom:20px}h1{font-size:clamp(24px,4vw,35px);line-height:1.2;margin:10px 0}h2{font-size:21px;margin:0 0 12px}h3{font-size:17px;margin:20px 0 9px}p{margin:8px 0 15px}a{color:#176d5c;text-underline-offset:3px}header a{color:#bde7d3}
.eyebrow{text-transform:uppercase;letter-spacing:.13em;font-size:11px;font-weight:750}.badge{display:inline-block;border:1px solid currentColor;border-radius:20px;padding:4px 10px;font-size:12px;font-weight:650;margin-right:8px}.muted,.small{color:var(--muted)}.small{font-size:12px}.notice{padding:15px 18px;border:1px solid #dfc78b;border-left:4px solid #ae7e25;border-radius:9px;background:#fff9e9;margin:15px 0}.demo{background:#782f51;color:#fff;padding:14px;border-radius:8px;font-weight:750}
.card{background:#fff;padding:22px;border:1px solid var(--line);border-radius:13px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}.metric{background:#f1f7f3;border:1px solid var(--line);border-radius:9px;padding:16px}.metric strong{display:block;font-size:28px;font-weight:670;line-height:1.3}.metric span{font-size:12px;color:var(--muted)}.wide{overflow:auto}.positive{color:#16664a;font-weight:650}.negative{color:var(--red);font-weight:650}.unavailable{color:#8b6c3c;font-size:12px}.warning{color:var(--amber)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:10px 11px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#f1f6f3;font-weight:650;white-space:nowrap}td.numeric{font-variant-numeric:tabular-nums}tr:last-child td{border-bottom:0}tbody tr:hover{background:#f8fbf9}.nav{display:flex;flex-wrap:wrap;gap:8px;padding:0;list-style:none}.nav a,.download{display:inline-block;border:1px solid var(--line);padding:7px 12px;border-radius:7px;text-decoration:none;background:#fff}
details{margin:12px 0;border:1px solid var(--line);border-radius:9px;padding:12px 15px}summary{cursor:pointer;font-weight:650}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;background:#f4f6f4;padding:14px;border-radius:8px}svg{display:block;width:100%;height:auto;max-height:670px}.bar-label{font-size:12px;fill:#254641}.chart-label{font-size:12px;fill:#38554f}.chart-title{font-size:13px;fill:#38554f;font-weight:650}.status{font-size:12px;text-transform:uppercase;letter-spacing:.04em}.phase-title{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}.mono{font:12px/1.6 ui-monospace,monospace;overflow-wrap:anywhere}.empty{padding:22px;border:1px dashed #bdd1c7;color:var(--muted);border-radius:10px}.support-low{background:#fff7e6}.footer{padding:18px 0;color:var(--muted);font-size:12px}button{font:inherit}
@media(max-width:650px){main{padding:12px}.card,header{padding:16px}.grid{grid-template-columns:1fr 1fr}th,td{padding:7px}.metric strong{font-size:23px}}
@media print{body{background:white}main{max-width:none;padding:0}header{color:#173e38;background:#eff6f2;border:1px solid #abc}.card,details{break-inside:avoid}.nav{display:none}details{display:block}a{color:inherit}svg{max-height:450px}}
"""


def _document(title, body):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{_e(title)}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>')


def _table(headers, rows):
    return ('<div class="wide"><table><thead><tr>' + ''.join('<th scope="col">'+_e(h)+'</th>' for h in headers) +
            '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows) +
            '</tbody></table></div>')


def _confusion(matrix):
    labels = matrix.get("labels", [])
    values = np.asarray(matrix.get("matrix", []), dtype=float)
    if not labels or values.shape != (len(labels), len(labels)):
        return '<p class="empty">No confusion matrix is available yet.</p>'
    n, cell = len(labels), 62
    width, height = 175+n*cell, 135+n*cell
    pieces = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Confusion matrix: observed behavior by predicted behavior">',
              '<text x="15" y="20" class="chart-title">Observed behavior ↓ / Predicted behavior →</text>']
    for j,label in enumerate(labels):
        x = 156+j*cell+cell/2
        pieces.append(f'<text x="{x}" y="93" text-anchor="start" transform="rotate(-35 {x} 93)" class="chart-label">{_e(label)}</text>')
    for i,label in enumerate(labels):
        total = float(values[i].sum())
        y=110+i*cell
        pieces.append(f'<text x="146" y="{y+cell/2+4}" text-anchor="end" class="chart-label">{_e(label)}</text>')
        for j in range(n):
            count, fraction = int(values[i,j]), float(values[i,j])/total if total else 0
            x=156+j*cell
            rgb = tuple(round(244-(244-v)*fraction) for v in (27,108,87))
            color="#ffffff" if fraction>.55 else "#24433c"
            short=f"{count/1000:.1f}K" if count>=1000 else str(count)
            title=f"Observed {label}; predicted {labels[j]}: {count:,} of {int(total):,} ({fraction:.1%})" if total else f"{label}: no held-out targets"
            percentage=f"{fraction:.0%}" if total else "n/a"
            pieces.append(f'<g><title>{_e(title)}</title><rect x="{x}" y="{y}" width="{cell-2}" height="{cell-2}" rx="4" fill="rgb{rgb}"/>'
                          f'<text x="{x+cell/2}" y="{y+25}" text-anchor="middle" style="fill:{color};font-size:14px;font-weight:650">{short}</text>'
                          f'<text x="{x+cell/2}" y="{y+43}" text-anchor="middle" style="fill:{color};font-size:10px">{percentage}</text></g>')
    pieces.append('</svg>')
    return ''.join(pieces)


def _class_bars(records):
    width, height = 660, 40+len(records)*45
    elements=[f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Per-class precision, recall and F1">',
              '<text x="145" y="17" class="chart-label">Precision</text><rect x="126" y="8" width="11" height="11" fill="#a7c7b6"/>',
              '<text x="257" y="17" class="chart-label">Recall</text><rect x="239" y="8" width="11" height="11" fill="#297b66"/>',
              '<text x="350" y="17" class="chart-label">F1</text><rect x="334" y="8" width="11" height="11" fill="#172f2a"/>']
    for i,row in enumerate(records):
        y=33+i*45
        elements.append(f'<text x="118" y="{y+14}" text-anchor="end" class="bar-label">{_e(row["label"])}</text>')
        for j,(metric,color) in enumerate((("precision","#a7c7b6"),("recall","#297b66"),("f1","#172f2a"))):
            value=row.get(metric)
            elements.append(f'<rect x="129" y="{y+j*10}" width="420" height="7" fill="#eef4ef" rx="2"/>')
            if value is not None:
                elements.append(f'<rect x="129" y="{y+j*10}" width="{max(0,min(1,value))*420:.2f}" height="7" fill="{color}" rx="2"><title>{_e(row["label"])} {metric}: {value:.4f}</title></rect>')
        elements.append(f'<text x="566" y="{y+14}" class="chart-label">n = {_count(row.get("support"))}</text>')
    elements.append('</svg>')
    return ''.join(elements)


def _importance_chart(folder, model):
    source=Path(folder)/"importance_raw.csv"
    if not source.is_file():
        return '<p class="empty">Importance is pending or was disabled for this analysis.</p>'
    frame=pd.read_csv(source)
    if not {"scope","family","macro_f1_drop"} <= set(frame):
        return '<p>See the signed sensor-family effects in <a href="importance_raw.csv">importance_raw.csv</a>.</p>'
    frame=frame.loc[frame["model"].eq(model) & frame["scope"].isin(["sensor_family","context_scale"])]
    if frame.empty:
        return '<p class="empty">Group importance is pending.</p>'
    keys=[x for x in ("model","fold","animal_id","scope","family","repeat") if x in frame]
    data=frame.drop_duplicates(keys).groupby(["scope","family"],sort=False)["macro_f1_drop"].mean().reset_index()
    bound=max(.02,float(data["macro_f1_drop"].abs().max()))
    height=54+len(data)*31
    elements=[f'<svg viewBox="0 0 800 {height}" role="img" aria-label="Signed grouped permutation importance">',
              '<text x="365" y="18" class="chart-label">Permuted performs better ← 0 → Model relies on group</text>',
              f'<line x1="520" y1="25" x2="520" y2="{height-10}" stroke="#98b0a4"/>']
    for i,row in data.iterrows():
        y=36+i*31
        value=float(row["macro_f1_drop"]);length=abs(value)/bound*180
        x=520-length if value<0 else 520
        elements.append(f'<text x="315" y="{y+13}" text-anchor="end" class="bar-label">{_e(row["family"])}</text>'
                        f'<rect x="{x:.2f}" y="{y}" width="{length:.2f}" height="19" rx="3" fill="{"#a75d4b" if value<0 else "#297b66"}">'
                        f'<title>{_e(row["scope"])} · {_e(row["family"])}: Macro F1 change {value:+.5f}</title></rect>'
                        f'<text x="711" y="{y+14}" class="chart-label">{value:+.4f}</text>')
    elements.append('</svg>')
    return ''.join(elements)+'<p class="small">Means across the available animal/fold repetitions. Negative effects are retained. Group effects are correlated and need not add up. All held-out targets are used for groups.</p>'


def write_phase_report(analysis, config, folder, phase="screening", *, demo=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    screening=phase=="screening"
    partial=analysis.get("status")!="completed" or analysis.get("evaluation_kind")=="partial_cv"
    fixed=analysis.get("evaluation_kind")=="fixed_loao"
    state=("Exploratory screening" if screening else "Completed fixed-parameter LOAO" if fixed else
           "Partial nested CV" if partial else "Completed nested CV")
    title=analysis.get("experiment_label") or "Behavior classification results"
    summary=analysis.get("summary",{})
    temporal=config.get("validation",{}).get("strategy")=="blocked_time" or summary.get("strategy")=="fixed_temporal_holdout"
    expected=summary.get("expected_outer_folds", config.get("validation",{}).get("n_splits",7))
    completed=summary.get("outer_folds",len(analysis.get("folds",[])))
    note=("One fit per model, fixed parameters, no inner tuning or bootstrap intervals. Use these results to decide what to investigate; they cannot confirm or reject a hypothesis conclusively."
          if screening else f"{completed} of {expected} folds are available. This page describes the completed holdouts only; remaining animals can change the result." if partial else
          "Each animal was held out once with prespecified model parameters and zero tuning trials." if fixed else
          "Nested tuning is complete for this analysis. These experiments were motivated by previously viewed results and remain exploratory. Cross-validation on the same animals does not remove earlier selection bias.")
    body=(('<p class="demo">SYNTHETIC DEMONSTRATION · NOT STUDY EVIDENCE</p>' if demo else '')+
          f'<header><div class="eyebrow">Deer Validation Studio · Evidence page</div><h1>{_e(title)}</h1><span class="badge">{_e(state)}</span>'
          f'<p>{_e(note)}</p></header>')
    if temporal:
        body+='<p class="notice"><strong>Within-animal temporal sensitivity.</strong> The same animals occur in training and testing. These results describe held-out time intervals and do not measure generalization to unseen animals.</p>'
    if len(analysis.get("metrics",{}))>1:
        body+='<nav><ul class="nav">'+''.join(f'<li><a href="#model-{_e(name)}">{_e(name)}</a></li>' for name in analysis["metrics"])+'</ul></nav>'
    records=[]
    for name,model in analysis.get("metrics",{}).items():
        pooled=model.get("pooled",{});classes=pooled.get("per_class",[])
        animals=model.get("per_animal",[])
        animal_mean=np.mean([row["macro_f1"] for row in animals if row.get("macro_f1") is not None]) if any(row.get("macro_f1") is not None for row in animals) else None
        records.extend({"model":name,**row} for row in classes)
        absent=[row["label"] for row in classes if not row.get("support")]
        low=[f"{row['label']} ({row['support']} targets)" for row in classes if 0<int(row.get("support",0))<20]
        body+=f'<section class="card" id="model-{_e(name)}"><div class="phase-title"><h2>{_e(name.replace("_"," ").upper())}</h2><span class="status">{_e(state)}</span></div><div class="grid">'
        for label,value,help_text in [("Pooled Macro F1",_number(pooled.get("macro_f1")),"Equal weight for each observed class"),
                                      ("Accuracy",_number(pooled.get("accuracy"),percent=True),"Weighted by eligible test targets"),
                                      ("Mean animal Macro F1",_number(animal_mean),"Equal weight for each available animal"),
                                      ("Evaluated targets",_count(pooled.get("n_windows")),f"{len(animals)} {'evaluated' if temporal else 'held-out'} animals; {config['features']['window_seconds']:g}s output")]:
            body+=f'<div class="metric">{_e(label)}<strong>{value}</strong><span>{_e(help_text)}</span></div>'
        body+='</div>'
        if absent:
            body+='<p class="notice"><strong>No test support:</strong> '+_e(', '.join(absent))+'. These classes have no estimated recall or F1 on this split.</p>'
        if low:
            body+='<p class="notice"><strong>Limited class support:</strong> '+_e(', '.join(low))+'. A few additional correct predictions can change these scores substantially.</p>'
        if config.get("label_pooling")=="locomotion":
            body+='<p class="notice">Six-class Fast locomotion task. Compare with the seven-class model mapped into these same six labels; its seven-class Macro F1 is not a direct comparator.</p>'
        body+='<h3>Behavior recognition</h3>'+_class_bars(classes)
        body+=_table(["Behavior","Targets","Predicted","Precision","Recall","F1","Animals","Annotation bouts"],
            [[_e(row["label"]),_count(row.get("support")),_count(row.get("predicted_support")),_number(row.get("precision"),percent=True),
              _number(row.get("recall"),percent=True),_number(row.get("f1")),_count(row.get("animals")),_count(row.get("bouts"))] for row in classes])
        body+='<h3>Where the errors go</h3>'+_confusion(pooled.get("confusion_matrix",{}))+'<p class="small">Rows are observed classes; percentages are normalized within each row. Hover a cell for exact counts. Unavailable classes remain visible.</p>'
        body+='<h3>Each evaluated animal</h3>'+_table(["Animal","Targets","Accuracy","Macro F1","MCC"],
            [[_e(row["animal_id"]),_count(row.get("n_windows")),_number(row.get("accuracy"),percent=True),_number(row.get("macro_f1")),_number(row.get("mcc"))] for row in animals])
        for row in animals:
            if row.get("per_class"):
                body+=f'<details><summary>{_e(row["animal_id"])} · Class support and errors</summary>'+_table(["Behavior","Targets","Precision","Recall","F1"],
                    [[_e(c["label"]),_count(c.get("support")),_number(c.get("precision"),percent=True),_number(c.get("recall"),percent=True),_number(c.get("f1"))] for c in row["per_class"]])+'</details>'
        body+='<h3>Measured group importance</h3>'+_importance_chart(folder,name)
        intervals=model.get("bootstrap",{}).get("intervals",{})
        if not screening and not partial and intervals:
            body+='<details><summary>Conditional animal-bootstrap intervals</summary><p>These intervals resample the available animals’ fixed predictions. They omit retraining and model-selection uncertainty; seven animals provide limited replication.</p>'
            body+=_table(["Metric","Lower","Upper"], [[_e(metric),_number(v.get("lower")),_number(v.get("upper"))] for metric,v in intervals.items()])+'</details>'
        body+='</section>'
    if not analysis.get("metrics"):
        body+='<section class="card"><p class="empty">The first verified predictions will appear after a fit is saved.</p></section>'
    foldrows=analysis.get("folds",[])
    body+='<section class="card"><h2>Data and scientific settings</h2>'+_table(["Split","Training animals","Test animals" if temporal else "Held-out animals","Training targets","Test targets","Raw separation"],
        [[_e(row.get("fold")),_e(', '.join(row.get("train_animals",[]))),_e(', '.join(row.get("test_animals",[]))),
          _count(row.get("train_windows")),_count(row.get("test_windows")),"Verified" if row.get("isolation",{}).get("passed") else "See partition audit"] for row in foldrows])
    if screening:
        body+='<details><summary>Fixed screening parameters and scope</summary><pre>'+_e(json.dumps(analysis.get("screening",{}),indent=2))+'</pre></details>'
    elif fixed:
        body+='<p>All animal folds use the prespecified model parameters. Inner tuning trials: 0.</p>'
    else:
        body+='<p>'+_e(f"{config['tuning']['trials']} tuning trials per outer fold; {config['validation']['inner_splits']} inner folds. Completed screening predictions are excluded from this phase.")+'</p>'
    body+='<p class="mono">Dataset SHA256: '+_e(summary.get("input_sha256","Unavailable"))+'</p>'
    body+='<details><summary>Feature settings and training policy</summary><pre>'+_e(json.dumps({"features":config.get("features"),"training":config.get("training"),"label_pooling":config.get("label_pooling"),"validation":config.get("validation")},indent=2))+'</pre></details></section>'
    body+='<section class="card"><h2>Exact data and downloads</h2><div class="nav">'
    for filename,label in [("predictions_oof.csv","Predictions"),("metrics_per_class.csv","Per-class values"),("metrics_per_animal.csv","Per-animal values"),
                           ("importance_raw.csv","Signed importance"),("source_coverage.csv","Source coverage"),("feature_definitions.csv","Feature dictionary"),
                           ("config.json","Frozen settings"),("screening.json","Screening execution"),("tuning_trials.csv","Tuning trials"),("partition_isolation.json","Partition audit"),("timings.csv","Measured runtime")]:
        if (folder/filename).is_file():
            body+=f'<a class="download" href="{filename}" download>{_e(label)}</a>'
    body+='</div><p class="small">The vector charts and tables are self-contained. Use the browser’s Print function to save this page as a PDF.</p></section>'
    body+='<details><summary>Interpretation, warnings and limits</summary><ul>'
    for note in analysis.get("limitations",[]):
        body+='<li>'+_e(note)+'</li>'
    for note in analysis.get("warnings",[]):
        body+='<li>'+_e(note.get("message",note) if isinstance(note,dict) else note)+'</li>'
    body+='</ul></details><p class="footer">Screening, partial CV and completed CV are separate evidence stages. Earlier study results remain attached to their own input and settings.</p>'
    _atomic_text(folder/"index.html",_document(title,body))
    return {"report_html":"index.html", "phase":phase, "status":analysis.get("status"), "evaluation_kind":analysis.get("evaluation_kind", "nested_cv")}


def _phase_analysis(record):
    if record.get("integrity_failure"):
        return {}
    return record.get("result") or record.get("partial_result") or {}


def _matched(current, baseline, out, phase):
    a,b=current[phase],baseline[phase]
    aa,bb=_phase_analysis(a),_phase_analysis(b)
    if not aa or not bb:
        return {"status":"pending","reason":"Both phase results are needed."}
    if aa.get("summary",{}).get("input_sha256") != bb.get("summary",{}).get("input_sha256"):
        return {"status":"unmatched","reason":"The sources differ."}
    signatures=[];tables=[]
    keys=["animal_id","session_id","raw_start_row","raw_end_row","window_start_ns","window_end_ns"]
    pooled=current["config"].get("label_pooling")=="locomotion"
    names=[stage.get("model","xgboost") for stage in (current,baseline)]
    for (record,analysis),name in zip(((a,aa),(b,bb)),names):
        folder=Path(out)/record["artifacts_path"]
        source=folder/"predictions_oof.csv"
        if not source.is_file():
            # Partial reports may be stored in a dedicated sibling directory.
            source=folder/"partial"/"predictions_oof.csv"
        if not source.is_file():
            return {"status":"pending","reason":"Held-out predictions have not been exported."}
        if record.get("verified") and record.get("status") == "completed":
            expected = next((asset["sha256"] for asset in analysis.get("artifacts", [])
                             if asset.get("filename") == "predictions_oof.csv"), None)
            if expected and digest(source) != expected:
                return {"status":"unmatched","reason":"Prediction checksum changed."}
        table=pd.read_csv(source,keep_default_na=False,usecols=lambda k: k in keys + ["model","label","prediction"],dtype={"animal_id":str,"session_id":str,"label":str,"prediction":str})
        table=table.loc[table["model"].eq(name)]
        if table.empty or not all(k in table for k in keys) or table.duplicated(keys).any():
            return {"status":"unmatched","reason":f"Unique {name} target identities are unavailable."}
        if pooled:
            table[["label","prediction"]]=table[["label","prediction"]].replace({"Running":"Fast locomotion","Trotting":"Fast locomotion"})
        tables.append(table.sort_values(keys).reset_index(drop=True))
        signatures.append(sorted([(f["train_row_hash"],f["test_row_hash"]) for f in analysis.get("folds",[])]))
    if not signatures[0] or signatures[0]!=signatures[1] or not tables[0][keys+["label"]].equals(tables[1][keys+["label"]]):
        return {"status":"unmatched","reason":"The completed splits or test windows differ. Wait for matching holdouts or use the descriptive table."}
    classes=sorted(set(tables[0]["label"])|set(aa.get("summary",{}).get("modelled_classes",[]))|
                   {row["label"] for value,name in zip((aa,bb),names) for row in value.get("metrics",{}).get(name,{}).get("pooled",{}).get("per_class",[])})
    if pooled:
        classes=sorted({"Fast locomotion" if name in {"Running","Trotting"} else name for name in classes})
    measured=[evaluate(t["label"],t["prediction"],None,classes) for t in tables]
    per_class=[]
    bclass={row["label"]:row for row in measured[1]["per_class"]}
    for row in measured[0]["per_class"]:
        older=bclass[row["label"]]
        changes={k:(row[k]-older[k] if row[k] is not None and older[k] is not None else None) for k in ("precision","recall","f1")}
        per_class.append({"label":row["label"],"support":row["support"],**changes})
    return {"status":"matched", "phase":phase,"matched_windows":len(tables[0]),"animals":sorted(tables[0]["animal_id"].unique()),
            "label_space":"six pooled classes" if pooled and len(classes)==6 else f"{len(classes)} {'pooled' if pooled else 'original'} classes",
            "macro_f1":measured[0]["macro_f1"]-measured[1]["macro_f1"],
            "accuracy":measured[0]["accuracy"]-measured[1]["accuracy"],"per_class":per_class,
            "baseline_metrics":{k:measured[1][k] for k in ("macro_f1","accuracy")},
            "candidate_metrics":{k:measured[0][k] for k in ("macro_f1","accuracy")},
            "interpretation":"Descriptive paired difference on identical completed targets; no hypothesis acceptance or p value."}


def write_workbench_report(result, out):
    out=Path(out);folder=out/"workbench";folder.mkdir(parents=True,exist_ok=True)
    stages=result.get("stages",[]);by_id={s["id"]:s for s in stages}
    body=(('<p class="demo">SYNTHETIC DEMONSTRATION · NOT STUDY EVIDENCE</p>' if result.get("demo") else '')+
          '<header><div class="eyebrow">Deer Validation Studio · Scientific workbench</div><h1>Hypotheses and observed results</h1>'
          '<p>Read the complete quick comparison first. Background validation fills in the evidence while you discuss the next steps.</p>'
          '<span class="badge">Screening and CV kept separate</span></header>'
          '<p class="notice">Quick results use a shared development holdout and fixed model settings. A favorable difference is a reason to investigate further. CV on these same animals remains exploratory.</p>'
          '<nav><ul class="nav"><li><a href="#screening">Quick comparison</a></li><li><a href="#cv">Background CV</a></li><li><a href="#decisions">Study decisions</a></li></ul></nav>')
    phases=(("screening","Quick hypothesis comparison"),("cv","Background cross-validation"))
    preset=result.get("preset")
    if preset in {"quick","loao","full"}:
        captions={"quick":"Fixed settings on a shared representative animal holdout",
                  "loao":"Prespecified settings across all seven animal holdouts",
                  "full":"Nested animal-grouped tuning across all seven outer holdouts"}
        phase="screening" if preset=="quick" else "cv"
        phases=((phase,captions[preset]),)
        body=(f'<header><div class="eyebrow">Deer Validation Studio · Apollo {preset.upper()}</div>'
              f'<h1>Hypotheses and observed results</h1><p>{_e(captions[preset])}.</p></header>')
    paper = None
    if result.get("paper_specs"):
        from .paper_results import write_paper_results
        paper = write_paper_results(result, out)
        body += ('<section class="card"><h2>Paper comparisons</h2>'
                 '<p>Only completed animal holdouts enter the combined table. Compare both tasks using '
                 'paired animal estimates, 95% intervals and multiplicity-adjusted tests.</p>'
                 '<div class="nav"><a href="../paper/index.html">Open full table</a>'
                 '<a href="../paper/comparisons.csv" download>CSV</a><a href="../paper/comparisons.json" download>JSON</a></div></section>')
    selection = result.get("selection", {}).get("decisions", {})
    if selection:
        rows = []
        for stage in stages:
            item = selection.get(stage["id"])
            if not item:
                continue
            forced = result.get("controls", {}).get("stages", {}).get(stage["id"], {}).get("cv_requested")
            rows.append([_e(stage["label"]), _signed(item.get("delta_f1")),
                         "Requested manually" if forced else "Full CV" if item["promote"] else "Screen only",
                         _e(item["reason"])])
        body += ('<section class="card"><h2>Automatic selection</h2>'
                 '<p>Changes use the Motion reference with matching sensors in each label task. '
                 'The screening rule controls scheduling only. Manual controls take precedence.</p>'
                 + _table(["Experiment", "Δ Macro F1", "Recommendation", "Reason"], rows) +
                 '<p><a href="../selection.json">Selection and thresholds</a></p></section>')
    overall=[];comparisons=[]
    cached=read_json(folder/"paired_comparisons.json",[])
    cache={(r.get("stage_id"),r.get("baseline_id"),r.get("phase")):r for r in cached}
    for phase,title in phases:
        table=[]
        for stage in stages:
            record=stage.get(phase,{})
            analysis=_phase_analysis(record)
            report=None if record.get("integrity_failure") else record.get("report_html") or record.get("partial_report_html")
            label=f'<a href="../{_e(report)}">{_e(stage["label"])}</a>' if report else _e(stage["label"])
            if phase == "cv" and record.get("verified") and analysis.get("inference", {}).get("archive"):
                label += f' · <a href="../{_e(record["artifacts_path"])}/inference_bundle.zip" download>Final models</a>'
            metrics=analysis.get("metrics",{}).get(stage.get("model","xgboost"),{}).get("pooled",{})
            cls={r["label"]:r for r in metrics.get("per_class",[])}
            f1=lambda name:_number(cls.get(name,{}).get("f1"))
            completed=analysis.get("summary",{}).get("outer_folds",record.get("completed_folds",0))
            expected=stage.get("expected_outer_folds",7)
            temporal=stage.get("config",{}).get("validation",{}).get("strategy")=="blocked_time"
            support=f"{completed}/{expected} {'time-block' if temporal else 'animal'} folds" if phase=="cv" else ("One time-block split" if temporal else f"{len(analysis.get('folds',[{}])[0].get('test_animals',[]))} held-out animals") if analysis.get("folds") else "Awaiting fit"
            status=record.get("status","pending")
            table.append([label,_e(status),_e(support),_e(stage.get("classes",7)),_number(metrics.get("macro_f1")),
                          f1("Running") if stage.get("classes")!=6 else f1("Fast locomotion"),f1("Trotting") if stage.get("classes")!=6 else 'Pooled',f1("Vigilance")])
            overall.append({"phase":phase,"stage":stage["id"],"analysis":stage["label"],"status":status,
                            "classes":stage.get("classes"),"completed_folds":completed,"expected_folds":expected,
                            "n_windows":metrics.get("n_windows"),"macro_f1":metrics.get("macro_f1"),"accuracy":metrics.get("accuracy"),
                            **{name.lower()+"_f1":cls.get(name,{}).get("f1") for name in ("Running","Trotting","Vigilance","Fast locomotion")}})
        body+=f'<section class="card" id="{phase}"><h2>{title}</h2>'+_table(["Analysis","Status","Coverage","Classes","Macro F1","Running / Fast","Trotting","Vigilance"],table)
        model_note="Each row names its fitted learner." if preset else "All values are measured XGBoost results."
        body+=f'<p class="small">{model_note} Unavailable classes are not zeros. Six- and seven-class Macro F1 measure different tasks.</p>'
        body+='<h3>Matched changes</h3>'
        effectrows=[]
        specs=result.get("comparison_specs",[])
        for spec in specs:
            current_id,baseline_id=spec.get("stage_id"),spec.get("baseline_id")
            if current_id not in by_id or baseline_id not in by_id:
                continue
            current,baseline=by_id[current_id],by_id[baseline_id]
            key=(current_id,baseline_id,phase)
            stamp=[]
            for stage in (current,baseline):
                record=stage.get(phase,{})
                analysis=_phase_analysis(record)
                # A phase's verified numerical summary changes only at a saved
                # split. Reuse paired tables during routine status publication.
                stamp.append([record.get("status"),record.get("completed_folds"),analysis.get("summary",{}).get("input_sha256"),
                              analysis.get("summary",{}).get("elapsed_seconds"),
                              [(f.get("train_row_hash"),f.get("test_row_hash")) for f in analysis.get("folds",[])]])
            signature=json.dumps(stamp,sort_keys=True)
            if cache.get(key,{}).get("evidence_signature")==signature:
                row=cache[key]
            else:
                try:
                    row=_matched(current,baseline,out,phase)
                except (KeyError,ValueError,OSError,pd.errors.ParserError) as exc:
                    row={"status":"unavailable","reason":str(exc)}
                row.update(stage_id=current_id,baseline_id=baseline_id,phase=phase,evidence_signature=signature)
            comparisons.append(row)
            label=_e(current["label"])+" versus "+_e(baseline["label"])
            if row["status"]=="matched":
                focal={r["label"]:r for r in row["per_class"]}
                f1label="Fast locomotion" if current["config"].get("label_pooling")=="locomotion" else "Running"
                effectrows.append([label,_signed(row["macro_f1"]),_signed(focal.get(f1label,{}).get("recall"),True),
                                   _signed(focal.get("Vigilance",{}).get("recall"),True),_e(row["label_space"]),_count(row["matched_windows"])])
            else:
                effectrows.append([label,_e(row.get("reason","Pending")),"","","",""])
        body+=_table(["Matched contrast","Δ Macro F1","Δ Running/Fast recall","Δ Vigilance recall","Label space","Targets"],effectrows) if effectrows else '<p class="empty">Select a comparison and its reference to see matched differences.</p>'
        body+='<p class="small">Differences are candidate minus reference, on identical raw partitions and target windows. pp = percentage points. No significance claim is attached to a quick difference.</p></section>'
    controls=result.get("controls",{})
    control_stages=controls.get("stages",{})
    decisions=[]
    for stage in stages:
        saved=control_stages.get(stage["id"],{})
        if saved.get("decision") or saved.get("note"):
            decisions.append([_e(stage["label"]),_e(saved.get("decision","Undecided")),_e(saved.get("note",""))])
    body+='<section class="card" id="decisions"><h2>Study decisions</h2>'
    body+=_table(["Analysis","Decision","Note"],decisions) if decisions else '<p class="empty">Use the workbench controls to record your discussion with Anna. Scores alone do not make the decision.</p>'
    history=controls.get("history",[])
    if history:
        body+='<details><summary>Recorded scheduling and decision history</summary><pre>'+_e(json.dumps(history,indent=2))+'</pre></details>'
    body+='</section><section class="card"><h2>Download the comparison</h2><div class="nav"><a href="overall.csv" download>Overall and focal-class metrics</a><a href="paired_comparisons.json" download>Matched differences and per-class changes</a><a href="stage_status.json" download>Phase status and report links</a></div></section>'
    _csv(folder/"overall.csv",overall,["phase","stage","analysis","status","classes","completed_folds","expected_folds","n_windows","macro_f1","accuracy","running_f1","trotting_f1","vigilance_f1","fast locomotion_f1"])
    write_json(folder/"paired_comparisons.json",comparisons)
    write_json(folder/"stage_status.json",[{"id":s["id"],"label":s["label"],**{p:{k:v for k,v in s.get(p,{}).items() if k not in {"result","partial_result"}} for p in ("screening","cv")}} for s in stages])
    _atomic_text(folder/"index.html",_document("Hypotheses and observed results",body))
    return {**({"paper": paper} if paper else {}), "report_html":"workbench/index.html","overall_csv":"workbench/overall.csv",
            "comparisons_json":"workbench/paired_comparisons.json","stage_status_json":"workbench/stage_status.json"}
