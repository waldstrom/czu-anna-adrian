"""Predeclared paper contrasts and exploratory screening policy.

A single feature set is selected for both label spaces. The numerical plan
never depends on scores. Selection controls only which optional jobs run.
"""
from __future__ import annotations

from math import isfinite

CORE = ("local", "context", "motion", "motion-short", "motion-no-mag")
CANDIDATES = ("posture", "gait", "combined", "posture-no-mag")
PAPER_IDS = tuple(name + suffix for name in CORE + CANDIDATES for suffix in ("", "-6"))
BASELINE = {"context": "local", "motion": "context",
            **{k: "motion" for k in ("motion-short", "motion-no-mag", *CANDIDATES)},
            "posture-no-mag": "motion-no-mag"}
DESCRIPTION = {
    "local": ("Local reference", "One-second local features from acceleration, derived VeDBA and magnetometry."),
    "context": ("Multitemporal context", "Add 3, 10 and 30 s of centered context to the one-second local reference."),
    "motion": ("Motion · XGBoost and Random Forest", "Both algorithms use the same multitemporal movement and direction features."),
    "motion-short": ("Shorter context", "Limit context to 3 and 10 s. Remove 30 s features and dependent contrasts. Keep the same one-second targets."),
    "motion-no-mag": ("Motion without magnetometry", "Remove magnetic predictors at every scale. Retain acceleration, movement and derived VeDBA."),
    "posture-no-mag": ("Relative posture without magnetometry", "Test the posture addition against Motion without magnetic inputs at any scale."),
    "posture": ("Relative posture", "Add relative changes and stability of sensor orientation to Motion."),
    "gait": ("Raw gait peaks and rhythm", "Add short raw movement signals alongside the filtered Motion features."),
    "combined": ("Posture and gait together", "Test both sets together for interactions on the same Motion reference."),
}
POLICY = {"version": 2, "min_mean_gain": .005, "max_f1_loss": .005,
          "max_accuracy_loss": .01, "simplicity_margin": .002,
          "metric": "paired pooled Macro F1 within label space",
          "rule": "Rank the mean of matched within-task differences, holding magnetic inputs fixed. Retain one common feature set across the requested tasks. The thresholds are practical choices, not significance tests."}


def paper_catalog():
    for identifier in PAPER_IDS:
        base = identifier.removesuffix("-6")
        name, text = DESCRIPTION[base]
        six = base != identifier
        yield (identifier, name + (" · 6 classes" if six else " · 7 classes"),
               text + (" Running and Trotting are pooled before fitting." if six else ""),
               "hypothesis", six or base != "local")


def configure(config, identifier):
    base = identifier.removesuffix("-6")
    features = config["features"]
    if base != "local":
        features["multitemporal"] = "context_v1"
    if base not in ("local", "context"):
        features["motion"] = "motion_v1"
    if base == "motion":
        config["models"] = ["xgboost", "random_forest"]
    if base == "motion-short":
        features["context_max_seconds"] = 10
    if base in ("motion-no-mag", "posture-no-mag"):
        features["include_magnetometer"] = False
    if base in ("posture", "combined", "posture-no-mag"):
        features["relative_posture"] = True
    if base in ("gait", "combined"):
        features["raw_gait"] = True
    if identifier.endswith("-6"):
        config["label_pooling"] = "locomotion"
    config["deployment"]["fit_final"] = True


def paper_specs(stages):
    """Define the fixed family before any fits, retaining missing contrasts."""
    rows = []
    selected = {s["id"]: s for s in stages}
    for suffix in ("", "-6"):
        for base in CORE + CANDIDATES:
            identifier = base + suffix
            stage = selected.get(identifier)
            if not stage:
                continue
            baseline = BASELINE.get(base, "") + suffix
            row = {"label": DESCRIPTION[base][0] if base != "motion" else "Motion",
                   "stage_id": identifier, "model": "xgboost", "classes": stage["classes"],
                   "baseline_id": baseline if baseline in selected else None,
                   "baseline_model": "xgboost", "exploratory": base in CANDIDATES}
            rows.append(row)
            if base == "motion":
                rows.append({**row, "model": "random_forest", "baseline_id": identifier})
    return rows


def select_for_cv(stages, enabled, compare):
    """Return transparent decisions using verified quick predictions only.

    compare must validate row-level identity across both phases. Never read
    outer fold results, even when screens have been paused or resumed.
    """
    decisions = {}
    scores = []
    by_id = {s["id"]: s for s in stages}
    for identifier in by_id:
        reason = "Planned paper comparison. Retain irrespective of the quick score." if identifier in PAPER_IDS else "Explicitly requested sensitivity."
        decisions[identifier] = {"promote": True, "reason": reason, "delta_f1": None}
    if not enabled:
        for row in decisions.values():
            row.update(reason="Automatic selection is off. Retain all requested experiments.")
        return {"policy": POLICY, "enabled": False, "winner": None, "decisions": decisions}

    for name in CANDIDATES:
        ids = [name+s for s in ("", "-6") if name+s in by_id]
        if not ids:
            continue
        references = {i: BASELINE[name] + i[len(name):] for i in ids}
        if any(ref not in by_id for ref in references.values()):
            for i in ids:
                decisions[i]["reason"] = "Requested without a matched Motion reference. Retain as a manual experiment."
            continue
        gains = []
        qualified = True
        for i in ids:
            candidate, reference = by_id[i], by_id[references[i]]
            row = decisions[i]
            row.update(promote=False, reference=references[i], reason="No verified, matched quick comparison. CV can be requested manually.")
            pair = [s["screening"] for s in (candidate, reference)]
            if any(p.get("status") != "completed" or not p.get("verified") or p.get("integrity_failure") for p in pair):
                continue
            match = compare(candidate, reference)
            if match.get("status") != "matched" or not match.get("matched_windows"):
                continue
            gain, acc = match["macro_f1"], match["accuracy"]
            if not all(isfinite(x) for x in (gain, acc)):
                continue
            gains.append(gain)
            row.update(delta_f1=gain, delta_accuracy=acc, targets=match["matched_windows"])
            if gain < -POLICY["max_f1_loss"] - 1e-12 or acc < -POLICY["max_accuracy_loss"] - 1e-12:
                qualified = False
        if len(gains) != len(ids):
            for i in ids:
                decisions[i].update(reason="A matching task is missing or unverified. CV can be requested manually.")
            continue
        mean = sum(gains) / len(gains)
        accepted = qualified and mean + 1e-12 >= POLICY["min_mean_gain"]
        for i in ids:
            decisions[i].update(mean_delta_f1=mean, reason=(
                "A task lost more than 0.005 Macro F1 or 1 percentage point of accuracy." if not qualified else
                "Mean Macro F1 gain below 0.005." if not accepted else
                "Qualified. Another feature set ranked higher under the simplicity rule."))
        if accepted:
            scores.append((mean, by_id[ids[0]]["features"], name, ids))
    winner = None
    if scores:
        threshold = max(s[0] for s in scores) - POLICY["simplicity_margin"]
        mean, _, winner, ids = min((s for s in scores if s[0] + 1e-12 >= threshold),
                                   key=lambda s: (s[1], -s[0], s[2]))
        for i in ids:
            decisions[i].update(promote=True, reason=f"Selected with mean Δ Macro F1 {mean:+.4f}. Prefer fewer predictors within 0.002 of the best eligible gain.")
    return {"policy": POLICY, "enabled": True, "winner": winner, "decisions": decisions}
