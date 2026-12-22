"""Read the four all-animal fits distributed with the study.

The application accepts a catalogue key only. It never deserializes Python
objects from a recording, a model upload or a user-supplied path.
"""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
from pathlib import Path

MODEL_IDS = ("motion-6", "posture-no-mag-6", "motion", "posture-no-mag")
ROOT = Path(__file__).resolve().parents[1] / "models"


def evaluation() -> dict:
    """Return the fixed out-of-fold results, separate from any local analyses."""
    return json.loads((ROOT / "evaluation.json").read_text(encoding="utf-8"))


def load_model(model_id: str) -> dict:
    """Return an independent engine-compatible model, defaulting to CPU."""
    if model_id not in MODEL_IDS:
        raise ValueError("Choose a bundled study model: " + ", ".join(MODEL_IDS))
    return _load(ROOT / model_id, model_id)


def _load(directory: Path, model_id: str) -> dict:
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import LabelEncoder
    from xgboost import XGBClassifier
    from .features import feature_spec

    bundle = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    data = bytearray((directory / "model.ubj").read_bytes())
    if bundle["id"] != model_id or sha256(data).hexdigest() != bundle["sha256"]:
        raise ValueError(f"Study model {model_id} is inconsistent. Restore its two files from the same release.")
    names = bundle["feature_names"]
    if names != [x["feature"] for x in feature_spec(bundle["config"])]:
        raise ValueError(f"Study model {model_id} requires a different feature schema. Restore the matching release.")
    classes = bundle["classes"]
    medians = bundle["medians"]
    if len(medians) != len(names) or not np.isfinite(medians).all() or classes != sorted(set(classes)):
        raise ValueError(f"Invalid preprocessing metadata for {model_id}.")
    model = XGBClassifier(device="cpu", n_jobs=2)
    model.load_model(data)
    if model.n_features_in_ != len(names) or model.n_classes_ != len(classes):
        raise ValueError(f"Feature or class count differs from {model_id} metadata.")
    # Fitting a single row of training medians reconstructs SimpleImputer via
    # its public API, independent of scikit-learn's serialized estimator state.
    imputer = SimpleImputer(strategy="median").fit(pd.DataFrame([medians], columns=names))
    return {**bundle, "model": model, "imputer": imputer, "label_encoder": LabelEncoder().fit(classes)}


def _predict(bundle, X, all_classes):
    """Align probabilities from a trusted study fit with the requested class order."""
    transformed = bundle["imputer"].transform(X[bundle["feature_names"]])
    encoded = bundle["model"].predict(transformed).astype(int)
    prediction = bundle["label_encoder"].inverse_transform(encoded)
    local = bundle["model"].predict_proba(transformed)
    probabilities = np.zeros((len(X), len(all_classes)), dtype=float)
    for local_i, encoded_class in enumerate(bundle["model"].classes_):
        label = str(bundle["label_encoder"].classes_[int(encoded_class)])
        probabilities[:, all_classes.index(label)] = local[:, local_i]
    return prediction, probabilities
