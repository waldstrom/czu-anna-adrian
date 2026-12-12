"""Check count aggregation against the original observation-level bootstrap.

These references deliberately concatenate sampled observations and use
scikit-learn, so they exercise the estimand independently of the fast path.
"""
import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from validation_studio import metrics


def _reference_scores(y, predicted):
    y, predicted = np.asarray(y), np.asarray(predicted)
    return {"accuracy": float(np.mean(y == predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=np.unique(y),
                                      average="macro", zero_division=0))}


def _reference_intervals(y, pa, animals, repeats, seed, pb=None):
    unique = np.unique(animals)
    indices = {animal: np.flatnonzero(animals == animal) for animal in unique}
    rng = np.random.default_rng(seed)
    values = {"accuracy": [], "macro_f1": []}
    for _ in range(repeats):
        ix = np.concatenate([indices[animal] for animal in rng.choice(unique, len(unique), replace=True)])
        aa = _reference_scores(y[ix], pa[ix])
        bb = _reference_scores(y[ix], pb[ix]) if pb is not None else {key: 0 for key in aa}
        for key in values:
            values[key].append(aa[key] - bb[key])
    return {key: {"lower": float(np.quantile(values[key], .025)),
                  "upper": float(np.quantile(values[key], .975)), "level": .95}
            for key in values}


def _tables(numeric=False):
    # A rare class occurs on only one animal; repeated draws can omit it.
    # Unequal animal lengths distinguish whole-animal resampling from an
    # average of animal-level F1 scores. "unseen" is only ever predicted.
    truth = np.array(["lie"] * 4 + ["walk"] * 3 + ["run"] * 11
                     + ["lie"] * 3 + ["stand"] * 19 + ["walk"] * 10)
    animal = np.repeat(["001", "010", "2", "30"], [7, 11, 3, 29])
    rng = np.random.default_rng(64)
    pa = rng.choice(["lie", "walk", "run", "stand", "unseen"], len(truth))
    pb = np.where(rng.random(len(truth)) < .6, truth, "walk")
    if numeric:
        codes = {label: i for i, label in enumerate(["lie", "walk", "run", "stand", "unseen"])}
        truth, pa, pb = (np.array([codes[value] for value in values]) for values in (truth, pa, pb))
    a = pd.DataFrame({"animal_id": animal, "session_id": "session", "raw_start_row": np.arange(len(truth)),
                      "raw_end_row": np.arange(len(truth)), "label": truth, "prediction": pa})
    b = a.copy()
    b["prediction"] = pb
    return a, b


@pytest.mark.parametrize("numeric", [False, True])
def test_every_small_cluster_draw_has_same_scores(numeric):
    a, b = _tables(numeric)
    animals, y = a["animal_id"].to_numpy(), a["label"].to_numpy()
    unique = np.unique(animals)
    indices = {animal: np.flatnonzero(animals == animal) for animal in unique}
    for table in (a, b):
        predicted = table["prediction"].to_numpy()
        counts = metrics._cluster_score_counts(y, predicted, indices)
        # Exhaustively include repeated clusters, rare-class omission and
        # clusters on which every prediction is wrong.
        for chosen in itertools.product(unique, repeat=2):
            ix = np.concatenate([indices[animal] for animal in chosen])
            actual = metrics._scores_from_counts(np.sum([counts[animal] for animal in chosen], axis=0))
            assert actual == pytest.approx(_reference_scores(y[ix], predicted[ix]), abs=1e-15, rel=0)


@pytest.mark.parametrize("seed", [0, 42, 981])
def test_cluster_bootstrap_matches_original_resampling_and_quantiles(seed):
    a, _ = _tables()
    y, pa, animals = (a[column].to_numpy() for column in ("label", "prediction", "animal_id"))
    actual = metrics.cluster_bootstrap(y, pa, animals, repeats=127, seed=seed)
    expected = _reference_intervals(y, pa, animals, repeats=127, seed=seed)
    for key in expected:
        assert actual["intervals"][key] == pytest.approx(expected[key], abs=1e-15, rel=0)
    assert actual["animals"] == 4 and actual["repeats"] == 127 and actual["seed"] == seed


@pytest.mark.parametrize("seed", [0, 42, 981])
def test_paired_bootstrap_matches_original_resampling_and_quantiles(seed):
    a, b = _tables()
    y, pa, animals = (a[column].to_numpy() for column in ("label", "prediction", "animal_id"))
    pb = b["prediction"].to_numpy()
    # Input order has no bearing on matching observations.
    actual = metrics.paired_comparison(a.sample(frac=1, random_state=5), b.iloc[::-1],
                                       "A", "B", repeats=127, seed=seed)
    expected = _reference_intervals(y, pa, animals, repeats=127, seed=seed, pb=pb)
    for key in expected:
        assert actual["conditional_bootstrap_intervals"][key] == pytest.approx(expected[key], abs=1e-15, rel=0)
    sa, sb = _reference_scores(y, pa), _reference_scores(y, pb)
    assert actual["pooled_difference"] == {key: sa[key] - sb[key] for key in sa}
    for row in actual["per_animal"]:
        ix = animals == row["animal_id"]
        sa, sb = _reference_scores(y[ix], pa[ix]), _reference_scores(y[ix], pb[ix])
        assert row == {"animal_id": row["animal_id"], **{key: sa[key] - sb[key] for key in sa}}


def test_pairing_guards_still_reject_different_labels_and_observations():
    a, b = _tables()
    with pytest.raises(ValueError, match="identical held-out observations and labels"):
        metrics.paired_comparison(a, b.iloc[1:], "A", "B", repeats=5)
    b.loc[0, "label"] = "different"
    with pytest.raises(ValueError, match="identical held-out observations and labels"):
        metrics.paired_comparison(a, b, "A", "B", repeats=5)


def test_progress_and_cancellation_callbacks_are_bounded_and_propagate():
    a, b = _tables()
    updates, checks = [], []
    metrics.paired_comparison(a, b, "A", "B", repeats=52,
        check_cancel=lambda: checks.append(True), progress=lambda done, total: updates.append((done, total)))
    assert updates == [(0, 52), (25, 52), (50, 52), (52, 52)]
    assert len(checks) == 3

    class Cancelled(Exception):
        pass

    def cancelled():
        raise Cancelled("stop")

    with pytest.raises(Cancelled, match="stop"):
        metrics.paired_comparison(a, b, "A", "B", repeats=52, check_cancel=cancelled)
    with pytest.raises(Cancelled, match="stop"):
        metrics.cluster_bootstrap(a["label"], a["prediction"], a["animal_id"], repeats=52, check_cancel=cancelled)


def test_insufficient_clusters_or_repeats_do_not_invent_intervals():
    a, b = _tables()
    for repeats, count in [(1, len(a)), (100, 7)]:
        aa, bb = a.iloc[:count], b.iloc[:count]
        assert metrics.paired_comparison(aa, bb, "A", "B", repeats=repeats)["conditional_bootstrap_intervals"] == {}
        assert metrics.cluster_bootstrap(aa["label"], aa["prediction"], aa["animal_id"], repeats=repeats)["intervals"] == {}


def test_cluster_bootstrap_retains_classifier_target_validation():
    with pytest.raises(ValueError, match="continuous"):
        metrics.cluster_bootstrap([.1, .2, .3, .4], [.1, .2, .3, .4], ["a", "a", "b", "b"], repeats=5)
