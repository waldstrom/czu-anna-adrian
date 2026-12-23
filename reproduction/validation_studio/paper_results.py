"""Matched manuscript comparisons from verified, complete animal holdouts.

The independent unit for the primary score and paired randomization sensitivity
is an animal. Individual seconds are never treated as replicates. Exploratory
variants get the same estimates but no significance claims.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .overnight import fingerprint
from .runtime import digest, read_json, write_json
from .workbench_reports import _atomic_text, _csv, _document, _e

ALPHA = .05
TARGET = ["animal_id", "session_id", "raw_start_row", "raw_end_row", "window_start_ns", "window_end_ns"]
METRICS = ("animal_macro_f1", "pooled_macro_f1", "accuracy", "mcc")
MODELS = {"xgboost": "XGBoost", "random_forest": "Random Forest"}


def _exact_p(differences):
    """Exact two-sided paired sign flip on the absolute mean, including ties."""
    values = np.asarray(differences, dtype=float)
    n = len(values)
    if not 2 <= n <= 16 or not np.isfinite(values).all():
        return None
    signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    permutation = np.abs((signs * values).sum(axis=1))
    return float(np.mean(permutation >= abs(values.sum()) - 1e-12))


def _holm(rows):
    """Keep the planned family fixed. Missing comparisons occupy their slots."""
    family = [r for r in rows if r["baseline_id"] and not r["exploratory"]]
    ready = [r for r in family if r["p_raw"] is not None]
    bound = 0.
    for rank, row in enumerate(sorted(ready, key=lambda r: r["p_raw"])):
        bound = max(bound, min(1., (len(family) - rank) * row["p_raw"]))
        row["p_holm"] = bound
        # Avoid early declarations or apparent rejection when a test is missing.
        if len(ready) == len(family):
            row["significant"] = bound <= ALPHA
            row["threshold"] = next((stars for level, stars in
                ((.001, "***"), (.01, "**"), (.05, "*")) if bound <= level), "ns")
    return len(family), len(ready)


def _scores(matrix):
    """Vectorized metrics with the same observed-class convention as evaluate."""
    truth = matrix.sum(axis=-1, dtype=float)
    called = matrix.sum(axis=-2, dtype=float)
    hit = matrix.diagonal(axis1=-2, axis2=-1).astype(float)
    f1 = np.divide(2 * hit, truth + called, out=np.zeros_like(hit), where=truth > 0)
    macro = f1.sum(axis=-1) / (truth > 0).sum(axis=-1)
    n, correct = truth.sum(axis=-1), hit.sum(axis=-1)
    denom = np.sqrt((n**2 - (called**2).sum(axis=-1)) * (n**2 - (truth**2).sum(axis=-1)))
    # Match sklearn's zero convention when either marginal has no variance.
    mcc = np.divide(correct * n - (called * truth).sum(axis=-1), denom,
                    out=np.zeros_like(denom), where=denom > 0)
    return macro, correct / n, mcc


def _statistics(matrices, repeats, seed):
    """One animal order and one seeded draw sequence for *all* compared arms."""
    n = len(matrices)
    individual = _scores(matrices)[0]
    point = (individual.mean(), *_scores(matrices.sum(axis=0)))
    draws = np.random.default_rng(seed).choice(n, (repeats, n))
    # Compress each draw into multiplicities before pooling confusion counts.
    weights = np.stack([(draws == i).sum(axis=1) for i in range(n)], axis=1)
    pooled = np.einsum("ra,aij->rij", weights, matrices)
    bootstrap = (individual[draws].mean(axis=1), *_scores(pooled))
    return individual, np.asarray(point), np.asarray(bootstrap)


def _estimates(row, points, draws, prefix=""):
    for key, value, sample in zip(METRICS, points, draws):
        name = prefix + key
        row[name] = float(value)
        if len(sample) >= 2:
            row[name + "_low"], row[name + "_high"] = map(float, np.quantile(sample, [.025, .975]))


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=96)
def _checked_digest(path, stamp):
    # A changed file gets a new cache key. Some workbench runs publish more
    # than 100 partial updates while earlier completed results remain frozen.
    return digest(path)


@lru_cache(maxsize=64)
def _summarize(path, stamp, expected_hash, model, classes, folds, repeats, seed, map_to_six):
    """Cache sufficient statistics only, never all prediction rows or models."""
    if not expected_hash or _checked_digest(path, stamp) != expected_hash:
        raise ValueError("The prediction file failed its checksum.")
    columns = TARGET + ["label", "prediction", "fold", "model"]
    frame = pd.read_csv(path, usecols=columns, keep_default_na=False,
                        dtype={key: str for key in ("animal_id", "session_id", "label", "prediction")})
    data = frame.loc[frame["model"] == model].sort_values(TARGET, ignore_index=True)
    if data.empty or data.duplicated(TARGET[:4]).any():
        raise ValueError("Expected unique out-of-fold target windows for this model.")
    animals = tuple(sorted(data["animal_id"].unique()))
    if animals != tuple(f[0] for f in folds):
        raise ValueError("The predicted animals differ from the verified holdouts.")
    if map_to_six:
        mapping = {"Running": "Fast locomotion", "Trotting": "Fast locomotion"}
        if (len(classes) != 7 or not set(mapping) <= set(classes)
                or not data[["label", "prediction"]].isin(classes).all().all()):
            raise ValueError("Expected seven-class Motion targets and hard predictions.")
        # Convert both truth and the single winning call BEFORE computing
        # support, any scores or the physical-target / truth signature.
        data[["label", "prediction"]] = data[["label", "prediction"]].replace(mapping)
        classes = tuple(sorted({mapping.get(label, label) for label in classes}))
    k = len(classes)
    matrices = []
    for (animal, part), (_, fold, count, *_) in zip(data.groupby("animal_id", sort=True), folds):
        if not part.fold.eq(fold).all() or count != len(part):
            raise ValueError(f"{animal} does not have the expected test fold and window count.")
        codes = [pd.Categorical(part[key], categories=classes).codes.astype(int)
                 for key in ("label", "prediction")]
        if any(np.any(code < 0) for code in codes):
            raise ValueError("A label falls outside the task vocabulary.")
        matrices.append(np.bincount(k * codes[0] + codes[1], minlength=k*k).reshape(k, k))
    # The full physical target identity AND its truth must match. Comparing
    # class totals or fold sizes alone misses swapped labels or missing windows.
    targets = sha256(data[TARGET + ["label"]].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    counts = np.stack(matrices)
    individual, point, samples = _statistics(counts, repeats, seed)
    return {"animals": animals, "classes": classes, "counts": counts, "individual": individual,
            "points": point, "draws": samples, "targets": targets, "partitions": folds,
            "sha256": expected_hash}


def _evidence(stage, model, source, out, repeats, seed, *, map_to_six=False):
    cv, config = stage["cv"], stage["config"]
    if cv.get("integrity_failure") or not cv.get("verified") or cv["status"] != "completed":
        raise ValueError("This row needs verified, completed CV.")
    analysis = cv["result"]
    summary = analysis["summary"]
    folds = analysis["folds"]
    expected = stage["expected_outer_folds"]
    if not source or summary.get("input_sha256") != source:
        raise ValueError("The source differs from the workbench input.")
    if (config["validation"]["strategy"] != "leave_one_animal_out"
            or analysis["status"] != "completed" or analysis.get("evaluation_kind", "nested_cv") != stage.get("expected_evaluation", "nested_cv")
            or len(folds) != expected or summary["outer_folds"] != expected
            or len({f["fold"] for f in folds}) != expected or expected < 2):
        raise ValueError("A complete leave-one-animal-out analysis is required.")
    animals = {a for f in folds for a in f["test_animals"]}
    if len(animals) != expected or any(len(f["test_animals"]) != 1 or
            set(f["train_animals"]) != animals - set(f["test_animals"]) or
            not f.get("train_row_hash") or not f.get("test_row_hash") for f in folds):
        raise ValueError("Animal holdouts or raw split signatures are incomplete.")
    signature = tuple(sorted((f["test_animals"][0], f["fold"], f["test_windows"],
                              f["train_row_hash"], f["test_row_hash"]) for f in folds))
    classes = tuple(sorted(c["label"] for c in analysis["metrics"][model]["pooled"]["per_class"]))
    if len(set(classes)) != stage["classes"] or len(classes) != stage["classes"]:
        raise ValueError("The fitted labels differ from the specified class count.")
    folder = (out / cv["artifacts_path"]).resolve()
    if not folder.is_relative_to(out.resolve()):
        raise ValueError("Invalid CV artifact location.")
    completion = read_json(folder / "completion.json", {})
    if completion.get("phase") != "cv" or completion.get("config_hash") != fingerprint(config):
        raise ValueError("The saved CV identity differs from the analysis plan.")
    checksum = next((f["sha256"] for f in completion["files"] if f["path"] == "predictions_oof.csv"), None)
    path = folder / "predictions_oof.csv"
    return _summarize(path, _stamp(path), checksum, model, classes, signature, repeats, seed, map_to_six)


def _add_scores(row, data):
    counts = data["counts"]
    support = counts.sum(axis=2)
    pooled = counts.sum(axis=0)
    row.update(n_windows=int(pooled.sum()), n_animals=len(counts), animal_ids=", ".join(data["animals"]),
               targets_sha256=data["targets"], predictions_sha256=data["sha256"],
               animal_scores=dict(zip(data["animals"], map(float, data["individual"]))),
               missing_classes=", ".join(c for c, n in zip(data["classes"], support.sum(axis=0)) if n == 0))
    _estimates(row, data["points"], data["draws"])
    for i, label in enumerate(data["classes"]):
        n = int(support[:, i].sum())
        row[f"support_{label}"] = n
        row[f"animals_{label}"] = int((support[:, i] > 0).sum())
        row[f"f1_{label}"] = float(2 * pooled[i, i] / (n + pooled[:, i].sum())) if n else None


def _compare(row, candidate, baseline):
    if any(candidate[key] != baseline[key] for key in ("classes", "animals", "partitions", "targets")):
        row.update(status="unmatched", reason="Label task, animal splits or test windows differ.")
        return
    delta = candidate["individual"] - baseline["individual"]
    _estimates(row, candidate["points"] - baseline["points"], candidate["draws"] - baseline["draws"], "delta_")
    row.update(animals_improved=int((delta > 0).sum()),
               paired_differences=dict(zip(candidate["animals"], map(float, delta))))
    if not row["exploratory"]:
        row["p_raw"] = _exact_p(delta)


def _pooling_check(row, arm, original, source, out, repeats, seed):
    """Keep this descriptive same-learner contrast outside the planned family."""
    check = {"exploratory": True, "status": "completed"}
    if original["cv"].get("status") != "completed":
        check.update(status="waiting", reason="Seven-class Motion CV is required.")
    else:
        try:
            mapped = _evidence(original, row["model"], source, out, repeats, seed, map_to_six=True)
            _compare(check, arm, mapped)
            if check["status"] == "completed":
                check.update(reference_animal_macro_f1=float(mapped["points"][0]),
                             reference_pooled_macro_f1=float(mapped["points"][1]),
                             predictions_sha256=mapped["sha256"])
        except (KeyError, TypeError, ValueError, OSError) as exc:
            check.update(status="unavailable", reason=str(exc))
    row.update({"mapped_" + key: value for key, value in check.items()})


def _comparison_rows(result, out, repeats, seed):
    stages = {stage["id"]: stage for stage in result["stages"]}
    source = result["source"]["sha256"]
    rows = []
    for spec in result["paper_specs"]:
        identifier, model = spec["stage_id"], spec["model"]
        stage = stages.get(identifier, {})
        cv = stage.get("cv", {})
        baseline = spec.get("baseline_id")
        row = {"label": spec["label"], "classes": spec["classes"], "model": model, "stage_id": identifier,
               "baseline_id": baseline, "baseline_model": (spec.get("baseline_model") or model) if baseline else None,
               "exploratory": bool(spec.get("exploratory")), "demo": bool(result.get("demo")),
               "input_sha256": source, "status": cv.get("status", "unavailable"), "reason": "",
               "folds": cv.get("completed_folds", 0), "expected_folds": stage.get("expected_outer_folds"),
               "p_raw": None, "p_holm": None, "significant": None, "threshold": None}
        rows.append(row)
        if cv.get("integrity_failure"):
            row.update(status="unavailable", reason="Failed integrity verification.")
            continue
        if row["status"] != "completed":
            continue
        try:
            if spec["classes"] != stage["classes"]:
                raise ValueError("The fitted task differs from the requested task.")
            arm = _evidence(stage, model, source, out, repeats, seed)
            _add_scores(row, arm)
            row["folds"] = len(arm["animals"])
            original = spec.get("pooling_source_stage", "motion" if identifier == "motion-6" else None)
            if spec["classes"] == 6 and original in stages:
                _pooling_check(row, arm, stages[original], source, out, repeats, seed)
            if not baseline:
                continue
            ref = stages.get(baseline, {})
            if ref.get("cv", {}).get("status") != "completed":
                row.update(status="waiting", reason="Waiting for the reference CV.")
                continue
            comparison = _evidence(ref, row["baseline_model"], source, out, repeats, seed)
            _compare(row, arm, comparison)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            row.update(status="unmatched" if "n_windows" in row else "unavailable", reason=str(exc))
    return rows


def _interval(row, name, signed=False):
    value = row.get(name)
    if value is None:
        return "—"
    fmt = "+.3f" if signed else ".3f"
    point = f"{value:{fmt}}"
    if name + "_low" not in row:
        return point
    return (f'<strong>{point}</strong><small>[{row[name + "_low"]:{fmt}}, '
            f'{row[name + "_high"]:{fmt}}]</small>')


def _p(value):
    return f"{value:.6g}" if value is not None else "—"


def _cell(row, label):
    key = "f1_" + label
    if key not in row:
        return "—"
    if row[key] is None:
        return '<small>No target</small>'
    return (f'{row[key]:.3f}<small>{row["support_" + label]:,} / '
            f'{row["animals_" + label]}</small>')


def _manuscript_table(rows, labels, *, fixed=False):
    headers = ["Experiment", "Classes", "Learner", "Reference", "Status", "Targets",
               "Animal F1", "Δ animal F1", "Improved", "Exact p", "Holm p", "Threshold", "Pooled F1", "Accuracy", "MCC", *labels]
    fitting = "Fixed-parameter" if fixed else "Nested"
    lines = [f'<div class="wide" tabindex="0" role="region" aria-label="Scrollable model comparisons"><table><caption>{fitting} leave-one-animal-out estimates and paired differences</caption>',
             '<thead><tr>' + ''.join(f'<th scope="col">{_e(h)}</th>' for h in headers) + '</tr></thead>']
    ordered = sorted(rows, key=lambda r: (r["exploratory"], -r["classes"]))
    group = None
    for row in ordered:
        task = (row["exploratory"], row["classes"])
        if group != task:
            if group is not None:
                lines.append('</tbody>')
            title = 'Screening-guided exploration' if row["exploratory"] else 'Planned comparisons'
            group = task
            lines.append(f'<tbody><tr class="group"><th colspan="{len(headers)}" scope="rowgroup">'
                         f'{title} · {row["classes"]} classes</th></tr>')
        tag = (f'<th scope="row">{_e(row["label"])}<small>{_e(row["stage_id"])}</small></th>')
        base = row["baseline_id"]
        ref = (f'{_e(base)}<small>{_e(MODELS.get(row["baseline_model"]))}</small>' if base else 'Reference')
        status = (_e(row["status"].replace("_", " ").capitalize()) +
                  f'<small>{row["folds"]} / {row["expected_folds"]} folds</small>')
        if row["reason"]:
            status += '<small class="warning">' + _e(row["reason"]) + '</small>'
        n = row.get("n_animals")
        targets = f'{row["n_windows"]:,}<small>{n} animals</small>' if n else '—'
        better = f'{row["animals_improved"]} / {n}' if "animals_improved" in row else '—'
        cells = [_e(row["classes"]), _e(MODELS.get(row["model"], row["model"])), ref, status, targets,
                 _interval(row, "animal_macro_f1"), _interval(row, "delta_animal_macro_f1", True), better,
                 _p(row["p_raw"]), _p(row["p_holm"]), row["threshold"] or "—",
                 *[_interval(row, k) for k in METRICS[1:]], *[_cell(row, label) for label in labels]]
        lines.append('<tr>' + tag + ''.join(f'<td>{v}</td>' for v in cells) + '</tr>')
        if "mapped_status" in row:
            detail = _e(row.get("mapped_reason"))
            if row["mapped_status"] == "completed":
                detail = ('Six-class fit − mapped seven-class calls · Δ animal F1 '
                          + _interval(row, "mapped_delta_animal_macro_f1", True)
                          + ' · Δ pooled F1 ' + _interval(row, "mapped_delta_pooled_macro_f1", True))
            lines.append(f'<tr class="pool"><th scope="row">Pooling · {_e(MODELS[row["model"]])}</th>'
                         f'<td colspan="{len(headers)-1}">Exploratory · {detail}</td></tr>')
    if group is not None:
        lines.append('</tbody>')
    lines.append('</table></div>')
    return "".join(lines)


def _page(report, labels):
    rows = report["rows"]
    method = report["method"]
    n, m = method["animals"], method["family_size"]
    body = """<style>
main{max-width:2000px}small{display:block;font-size:.73rem;font-weight:400;color:#526963}
thead th{color:#fff;background:#1c574e;position:sticky;top:0;z-index:1}thead th:first-child{left:0;z-index:2}th,td{font-variant-numeric:tabular-nums;white-space:nowrap}
td{padding:9px 10px}td:first-of-type+td,td:nth-child(5),th[scope=row]{white-space:normal}
th[scope=row]{max-width:245px;min-width:175px;position:sticky;left:0;background:#f4f8f5}
td:nth-child(5){max-width:210px;min-width:110px;overflow-wrap:anywhere}
.pool td,.pool th[scope=row]{background:#eef4fa;color:#254766;padding-block:5px}.pool small{display:inline;margin-left:.35em}
.group th{background:#dfeee8;color:#194940}.wide{border:1px solid var(--line);border-radius:8px;max-height:74vh}
caption{text-align:left;padding:10px 12px;color:var(--muted)}td:nth-child(8){background:#f0f7f4}
@media(max-width:650px){th[scope=row]{min-width:117px;max-width:117px;overflow-wrap:anywhere}}
@page{size:A3 landscape;margin:8mm}
@media print{.wide{overflow:visible;max-height:none}th,td,small{font-size:7pt;white-space:normal;padding:2px}
.demo{color:#782f51;padding:2px}header{padding:6px 10px;margin:0}h1{font-size:18pt}h2{font-size:12pt}
h1,h2,p,.notice,.card{margin:3px 0}.notice{padding:6px}caption{padding:4px}.group{break-after:avoid}
thead th,th[scope=row]{position:static}small{padding:0}.pool td,.pool th[scope=row]{padding-block:1px}
th[scope=row],td:nth-child(5){min-width:0}tr{break-inside:avoid}.card{break-inside:auto;padding:4px}
thead th{color:#173e38;background:#edf4f1}body{font-size:10pt}}
</style>"""
    if report["demo"]:
        body += '<p class="demo">SYNTHETIC DEMONSTRATION · NOT STUDY EVIDENCE</p>'
    screen_only = report["screen_only"]
    body += ('<header><div class="eyebrow">Deer Validation Studio · Manuscript</div>'
             '<h1>Model and sensor comparisons</h1>'
             f'<p>{report["completed"]} of {len(rows)-screen_only} CV rows complete · {screen_only} screening only · '
             f'{method["tested"]} of {m} planned contrasts tested</p>'
             '<span class="badge">Whole-animal resampling</span><span class="badge">95% intervals</span>'
             '<span class="badge">Two-sided tests · Holm α = 0.05</span></header>'
             '<div class="nav"><a href="comparisons.csv" download>Full table CSV</a>'
             '<a href="comparisons.json" download>Methods and paired scores JSON</a>'
             '<a href="../workbench/index.html">Experiment overview</a></div>')
    if n and m:
        floor, cutoff = method["minimum_p"], method["first_holm_threshold"]
        body += (f'<p class="notice"><strong>Resolution with {n} animals.</strong> '
                 f'The smallest possible two-sided p is {floor:.6g}. The first Holm cutoff is {cutoff:.6g} '
                 f'across {m} planned contrasts. ')
        if floor > cutoff:
            body += 'No contrast can reach that cutoff. Focus on effect sizes, intervals and consistency across animals. '
        if method["tested"] < m:
            body += 'Adjusted p values are provisional upper bounds until the family is complete. '
        body += '</p>'
    body += ('<section class="card"><h2>All configurations</h2>'
             '<p>Animal F1 averages each animal’s Macro F1 equally. Δ is the row minus its named reference on '
             'identical windows within the same label task. Six classes merge Running and Trotting into Fast locomotion.</p>'
             + _manuscript_table(rows, labels, fixed=method.get("preset") == "loao") +
             '<p class="small">Brackets show 95% confidence intervals. Improved counts animals with a positive change. '
             'Columns after MCC show pooled class F1, then target windows / contributing animals. '
             'A dash indicates no estimate or an inapplicable comparison. Scroll right for all class columns.</p>'
             f'<p>Animals evaluated · {_e(", ".join(report["animal_ids"]) or "Awaiting complete CV")}</p></section>'
             '<section class="card"><h2>How to read the evidence</h2>')
    body += ''.join('<p>' + _e(s) + '</p>' for s in method["notes"])
    body += f'<p class="mono">Input SHA-256 · {_e(report["input_sha256"])}</p></section>'
    return _document("Model and sensor comparisons", body)


def write_paper_results(result, out):
    """Render a single table for every planned task/variant in paper_specs."""
    if not result.get("paper_specs"):
        return {}
    out = Path(out)
    folder = out / "paper"
    config = result.get("config", {})
    repeats = int(config.get("uncertainty", {}).get("bootstrap_repeats", 1000))
    seed = int(config.get("validation", {}).get("seed", 42))
    rows = _comparison_rows(result, out, repeats, seed)
    total, tested = _holm(rows)
    completed = sum(row["status"] == "completed" for row in rows)
    screen_only = sum(row["status"] == "screen_only" for row in rows)
    animals = sorted({a for row in rows for a in row.get("animal_scores", {})})
    n = len(animals)
    fitting = "fixed-parameter" if result.get("preset") == "loao" else "nested"
    notes = [
        f"Only verified, completed {fitting} animal folds contribute scores. Screening, partial folds and final all-data refits are excluded. Pooled scores combine all targets. Each Macro F1 includes only classes observed in the corresponding truth set.",
        f"Percentile 95% intervals use {repeats:,} whole-animal bootstrap draws with replacement and seed {seed}. Both sides of each contrast use the same animals in each draw. Intervals condition on fixed held-out predictions and omit retraining uncertainty.",
        "The primary comparison uses equal-animal Macro F1. The exact two-sided sign-flip sensitivity enumerates all signs of paired animal differences, including ties, assuming independent sign exchangeability under the null. It is shown for 2–16 animal pairs.",
        "Holm correction covers all planned contrasts across both tasks. Missing tests retain their places at p = 1 for correction only. Thresholds use adjusted p ≤ 0.05 (*), 0.01 (**) and 0.001 (***). ns means the threshold was missed. Marks appear only once the family is complete.",
        "Screening-guided variants are descriptive and receive no tests. Earlier inspection, overlapping training folds and few animals limit inference even for planned contrasts. These conditional analyses cannot establish independent confirmation or equivalence.",
    ]
    if any("mapped_status" in row for row in rows):
        notes.append("The exploratory pooling check subtracts the seven-class Motion learner’s mapped results from its directly trained six-class results. It merges both observed and hard predicted Running and Trotting into Fast locomotion before matching targets. The paired 95% intervals use the same animal draws. This adds no significance tests.")
    if repeats < 2:
        notes[1] = "Fewer than two whole-animal bootstrap draws were configured. Intervals are unavailable."
    method = {"primary_metric": "animal_macro_f1", "alpha": ALPHA, "confidence_level": .95,
              "bootstrap_repeats": repeats, "seed": seed, "family_size": total, "tested": tested,
              "animals": n, "minimum_p": 2.**(1-n) if n else None,
              "first_holm_threshold": ALPHA/total if total else None, "notes": notes}
    if result.get("preset"):
        method["preset"] = result["preset"]
    report = {"rows": rows, "method": method, "completed": completed, "screen_only": screen_only,
              "demo": bool(result.get("demo")),
              "animal_ids": animals, "input_sha256": result["source"]["sha256"], "plan_id": result.get("plan_id")}
    labels = sorted({key[3:] for row in rows for key in row if key.startswith("f1_")})
    columns = ["label", "classes", "model", "stage_id", "baseline_id", "baseline_model", "exploratory", "demo",
               "status", "reason", "folds", "expected_folds", "n_windows", "n_animals", "animal_ids", "missing_classes",
               *[prefix + name + suffix for name in METRICS for prefix in ("", "delta_") for suffix in ("", "_low", "_high")],
               "animals_improved", "p_raw", "p_holm", "significant", "threshold", "alpha", "family_size", "tested",
               *[prefix + label for label in labels for prefix in ("f1_", "support_", "animals_")],
               "mapped_status", "mapped_reason", "mapped_exploratory", "mapped_reference_animal_macro_f1",
               "mapped_reference_pooled_macro_f1", "mapped_animals_improved", "mapped_predictions_sha256",
               *["mapped_delta_" + name + suffix for name in METRICS for suffix in ("", "_low", "_high")],
               "input_sha256", "targets_sha256", "predictions_sha256"]
    _csv(folder / "comparisons.csv", [{**r, "alpha": ALPHA, "family_size": total, "tested": tested} for r in rows], columns)
    write_json(folder / "comparisons.json", report)
    _atomic_text(folder / "index.html", _page(report, labels))
    return {"report_html": "paper/index.html", "csv": "paper/comparisons.csv", "json": "paper/comparisons.json",
            "completed": completed, "screen_only": screen_only, "total": len(rows) - screen_only}
