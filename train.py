"""Train and evaluate an XGBoost model with extensive console explanations."""

import os
import sys
import logging
import shutil
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    cohen_kappa_score,
    roc_curve,
    precision_recall_curve,
    auc,
)
from statsmodels.stats.proportion import proportion_confint
from xgboost import XGBClassifier

from helpers.utils import (
    create_experiment_folder,
    load_sensor_data,
    smooth_signal,
    downsample_to_1hz_median,
    extract_features,
    oversample_minority,
    clean_numeric_columns,
    enforce_min_duration,
    save_ethogram_csv,
)


def setup_logger(log_path: str) -> logging.Logger:
    """Configure a logger that prints messages to the console **and** a file."""

    logger = logging.getLogger("training")
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path, mode="w")
    ch = logging.StreamHandler(sys.stdout)

    for h in (fh, ch):
        h.setFormatter(logging.Formatter("%(message)s"))

    logger.handlers = [fh, ch]
    return logger


def main() -> None:
    # Load the configuration file which tells us where data is stored and how to
    # set up the model. Think of this as the recipe for the whole pipeline.
    with open("config.yaml") as f:
        all_cfg = yaml.safe_load(f)
    cfg = all_cfg["train"]
    infer_cfg = all_cfg["inference"]

    # All results will be stored in a fresh experiment folder so nothing gets
    # accidentally overwritten.
    exp_dir = create_experiment_folder(cfg["experiment_base_dir"])

    # Save the exact configuration used for this run inside the experiment
    # directory so results can always be traced back to the settings that
    # produced them.
    shutil.copy("config.yaml", os.path.join(exp_dir, "config.yaml"))

    logger = setup_logger(os.path.join(exp_dir, "logs", "training_log.txt"))
    log = logger.info

    log("--- Starting Animal Behavior Classification Pipeline ---\n")

    # ------------------------------------------------------------------
    # 1. Load and process training data
    # ------------------------------------------------------------------
    train_path = cfg["train_data_path"]
    test_path = cfg["test_data_path"]
    log(f"--- 1. Loading and Processing Training Data: {train_path} ---")
    train_df = load_sensor_data(train_path, date_format="%d/%m/%Y")
    log(f"--- Loading and Processing Test Data: {test_path} ---")
    test_df = load_sensor_data(test_path, date_format="%d/%m/%Y")

    columns = ["Acc_x sm", "Acc_y sm", "Acc_z sm", "Mag_x", "Mag_y", "Mag_z", "VeDBA"]
    log("Applying smoothing to remove sensor noise…")
    train_df = smooth_signal(
        train_df, columns, cfg["smoothing_window"], cfg["smoothing_polyorder"]
    )
    log("Downsampling to 1 Hz so each second has a single summary row…")
    train_df = downsample_to_1hz_median(train_df)
    test_df = smooth_signal(
        test_df, columns, cfg["smoothing_window"], cfg["smoothing_polyorder"]
    )
    test_df = downsample_to_1hz_median(test_df)
    log("\nTraining data behavior counts (1Hz):")
    log(train_df["behavior"].value_counts())
    log("\nTest data behavior counts (1Hz):")
    log(test_df["behavior"].value_counts())

    log("Extracting statistical features from each short window of data…")
    X_train_df, y_train, _ = extract_features(train_df, cfg["feature_window"])
    X_test_df, y_test, _ = extract_features(test_df, cfg["feature_window"])
    feature_order = X_train_df.columns.tolist()
    log("Encoding behavior labels into numbers the model can understand…")
    le = LabelEncoder()
    le.fit(pd.concat([pd.Series(y_train), pd.Series(y_test)]))
    y_train_enc = le.transform(y_train)
    y_test_enc = le.transform(y_test)

    # ------------------------------------------------------------------
    # 2. Train model
    # ------------------------------------------------------------------
    log("\n--- 2. Training Model (XGBoost) ---")
    log("Class distribution before oversampling (encoded):")
    log(pd.Series(y_train_enc).value_counts())

    X_train, y_train = X_train_df, y_train_enc
    X_test, y_test = X_test_df, y_test_enc
    overs_cfg = cfg.get("oversampling", {})
    os_enabled = overs_cfg.get("enabled", True)
    os_mode = overs_cfg.get("mode", "strict")
    os_ratio = overs_cfg.get("moderate_ratio", 1.0)

    log("Balancing classes so rare behaviors are learned just as well…")
    X_train_bal, y_train_bal = oversample_minority(
        X_train,
        y_train,
        enabled=os_enabled,
        strategy=os_mode,
        ratio=os_ratio,
    )

    log("Class distribution after oversampling (encoded):")
    log(pd.Series(y_train_bal, name="label").value_counts())

    log("Training the XGBoost model — this may take a moment…")
    model = XGBClassifier(**cfg["xgboost_params"])
    model.fit(X_train_bal, y_train_bal)

    model_path = os.path.join(exp_dir, "models", "xgb_model.json")
    model.save_model(model_path)
    np.save(os.path.join(exp_dir, "models", "classes.npy"), le.classes_)
    np.save(os.path.join(exp_dir, "models", "feature_names.npy"), feature_order)
    log(f"Model saved to {model_path}")

    # evaluation
    y_pred = model.predict(X_test)

    log("\n--- Model Evaluation ---")
    log("The following metrics tell us how well the model performs on unseen data:")
    acc = accuracy_score(y_test, y_pred)
    log(f"Accuracy: {acc:.3f}")
    log("Confusion Matrix:")
    log(pd.DataFrame(confusion_matrix(y_test, y_pred), index=le.classes_, columns=le.classes_))
    log("\nClassification Report:")
    log(classification_report(y_test, y_pred, target_names=le.classes_))

    # additional metrics
    log("\nAdditional Metrics:")
    probs = model.predict_proba(X_test)
    y_test_onehot = pd.get_dummies(y_test)
    auc_score = roc_auc_score(y_test_onehot, probs, multi_class="ovr")
    kappa = cohen_kappa_score(y_test, y_pred)
    ci_low, ci_high = proportion_confint(count=acc * len(y_test), nobs=len(y_test), alpha=0.05, method="normal")
    # pseudo AIC based on negative log-likelihood
    ll = np.sum(np.log(probs[np.arange(len(y_test)), y_test]))
    n_params = model.n_estimators * X_train_bal.shape[1]
    aic = 2 * n_params - 2 * ll
    log(f"AUC: {auc_score:.3f}")
    log(f"Cohen's kappa: {kappa:.3f}")
    log(f"95% CI for accuracy: ({ci_low:.3f}, {ci_high:.3f})")
    log(f"Approx. AIC: {aic:.1f}\n")

    # Store the computed metrics so they can be inspected later without parsing
    # the log file.
    metrics_df = pd.DataFrame({
        "accuracy": [acc],
        "auc": [auc_score],
        "cohen_kappa": [kappa],
        "ci_low": [ci_low],
        "ci_high": [ci_high],
        "aic": [aic],
    })
    metrics_df.to_csv(os.path.join(exp_dir, "metrics", "summary.csv"), index=False)

    # save confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 6))
    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(
        os.path.join(exp_dir, "metrics", "confusion_matrix.csv")
    )
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right")
    ax.set_yticklabels(le.classes_)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    plot_path = os.path.join(exp_dir, "plots", "confusion_matrix.png")
    fig.savefig(plot_path)
    plt.close(fig)
    log(f"Confusion matrix plot saved to {plot_path}")

    # normalized confusion matrix
    fig, ax = plt.subplots(figsize=(6, 6))
    cm_norm = confusion_matrix(y_test, y_pred, normalize="true")
    im = ax.imshow(cm_norm, cmap="Blues")
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right")
    ax.set_yticklabels(le.classes_)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", color="black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    plot_path = os.path.join(exp_dir, "plots", "confusion_matrix_normalized.png")
    fig.savefig(plot_path)
    plt.close(fig)
    log(f"Normalized confusion matrix plot saved to {plot_path}")

    # classification report plot
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    rep_df = pd.DataFrame(report).transpose()
    rep_df.to_csv(os.path.join(exp_dir, "metrics", "classification_report.csv"))
    fig, ax = plt.subplots(figsize=(8, 6))
    rep_df.loc[le.classes_, ["precision", "recall", "f1-score"]].plot.bar(ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Classification Report")
    fig.tight_layout()
    rep_path = os.path.join(exp_dir, "plots", "classification_report.png")
    fig.savefig(rep_path)
    plt.close(fig)
    log(f"Classification report plot saved to {rep_path}")

    # ROC curve plot
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cls in enumerate(le.classes_):
        fpr, tpr, _ = roc_curve(y_test_onehot.iloc[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    roc_path = os.path.join(exp_dir, "plots", "roc_curves.png")
    fig.savefig(roc_path)
    plt.close(fig)
    log(f"ROC curve plot saved to {roc_path}")

    # precision-recall curve plot
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cls in enumerate(le.classes_):
        prec, rec, _ = precision_recall_curve(y_test_onehot.iloc[:, i], probs[:, i])
        pr_auc = auc(rec, prec)
        ax.plot(rec, prec, label=f"{cls} (AUC={pr_auc:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    pr_path = os.path.join(exp_dir, "plots", "precision_recall_curves.png")
    fig.savefig(pr_path)
    plt.close(fig)
    log(f"Precision-recall curve plot saved to {pr_path}")

    # feature importance plot
    fig, ax = plt.subplots(figsize=(8, 6))
    sorted_idx = np.argsort(model.feature_importances_)[::-1][:10]
    imp = model.feature_importances_[sorted_idx]
    names = np.array(feature_order)[sorted_idx]
    ax.barh(names[::-1], imp[::-1])
    ax.set_xlabel("Importance")
    ax.set_title("Top 10 Feature Importances")
    fig.tight_layout()
    fi_path = os.path.join(exp_dir, "plots", "feature_importance.png")
    fig.savefig(fi_path)
    plt.close(fig)
    log(f"Feature importance plot saved to {fi_path}")

    # ------------------------------------------------------------------
    # 3. Load prediction data
    # ------------------------------------------------------------------
    pred_path = infer_cfg["input_file"]
    log(
        f"\n--- 3. Loading and Processing Prediction Data: {pred_path} ---"
    )
    log("This dataset is used just for generating example predictions.")
    pred_df = load_sensor_data(pred_path, date_format="%m/%d/%Y")
    pred_df = clean_numeric_columns(pred_df, columns)

    # ------------------------------------------------------------------
    # 4. Predict behaviors on new data
    # ------------------------------------------------------------------
    log("\n--- 4. Predicting Behaviors on New Data ---")
    log("Applying the same preprocessing steps as before to the prediction data…")
    pred_df = smooth_signal(
        pred_df, columns, cfg["smoothing_window"], cfg["smoothing_polyorder"]
    )
    pred_df = downsample_to_1hz_median(pred_df)
    X_inf, _, timestamps = extract_features(pred_df, cfg["feature_window"])
    X_inf = X_inf.reindex(columns=feature_order, fill_value=0)
    log("Running the model to get a behavior prediction for each time window…")
    preds_encoded = model.predict(X_inf)
    behaviors = le.inverse_transform(preds_encoded)
    results = pd.DataFrame({"timestamp": timestamps, "predicted_behavior": behaviors})

    min_dur = (
        pd.read_csv(cfg["min_duration_path"])\
        .set_index("Behaviour")["min_duration_sec"]\
        .to_dict()
    )
    log("Applying minimum-duration rules to smooth out short bursts of behavior…")
    final = enforce_min_duration(results, min_dur)

    # also generate predictions on the training data for a full ethogram
    log("Generating ethogram for the training data as well…")
    X_train_full, _, ts_train = extract_features(train_df, cfg["feature_window"])
    X_train_full = X_train_full.reindex(columns=feature_order, fill_value=0)
    preds_train = model.predict(X_train_full)
    train_behav = le.inverse_transform(preds_train)
    train_results = pd.DataFrame({"timestamp": ts_train, "predicted_behavior": train_behav})
    train_final = enforce_min_duration(train_results, min_dur)

    combined = (
        pd.concat([train_final, final])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    expanded = pd.DataFrame([row for _, row in combined.iterrows() for _ in range(10)])
    expanded = expanded.sort_values("timestamp").reset_index(drop=True)

    timestamp = os.path.basename(exp_dir).split("experiment_")[-1]
    out_path = infer_cfg["output_file"].replace("<timestamp>", timestamp)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_ethogram_csv(expanded, out_path)
    log(f"Predictions saved to {out_path}")


if __name__ == "__main__":
    main()

