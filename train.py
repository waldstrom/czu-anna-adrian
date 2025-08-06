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
    extract_one_second_features,
    oversample_minority,
    enforce_min_duration,
    save_ethogram_csv,
    clean_numeric_columns,
    smooth_signal,
    plot_hourly_comparison,
    plot_ethogram_matrix,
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
    columns = ["Acc_x sm", "Acc_y sm", "Acc_z sm", "Mag_x", "Mag_y", "Mag_z", "VeDBA"]
    log(f"--- 1. Loading Training Features: {train_path} ---")
    train_df = pd.read_csv(train_path, parse_dates=["timestamp"])
    log(f"--- Loading Test Features: {test_path} ---")
    test_df = pd.read_csv(test_path, parse_dates=["timestamp"])

    log("\nTraining data behavior counts:")
    log(train_df["behavior"].value_counts())
    log("\nTest data behavior counts:")
    log(test_df["behavior"].value_counts())

    X_train_df = train_df.drop(columns=["behavior", "timestamp"], errors="ignore")
    y_train = train_df["behavior"].tolist()
    X_test_df = test_df.drop(columns=["behavior", "timestamp"], errors="ignore")
    y_test = test_df["behavior"].tolist()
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
    log("\n--- 3. Loading Prediction Data for Example Outputs ---")
    features_test = test_df.copy()
    features_train = train_df.copy()
    smoothed_cols = [f"smoothed_{c}" for c in columns]

    # ------------------------------------------------------------------
    # 4. Predict behaviors on Train and Test Data
    # ------------------------------------------------------------------
    log("\n--- 4. Predicting Behaviors on Train and Test Data ---")

    def predict_and_save(features_inf: pd.DataFrame, name: str) -> pd.DataFrame:
        feature_markers = [f"mean_{c}" for c in smoothed_cols]
        local = features_inf.copy()
        has_features = all(col in local.columns for col in feature_markers)
        if not has_features:
            log(f"Applying preprocessing steps to the {name.lower()} data…")
            pred_df = smooth_signal(
                local,
                columns,
                cfg["smoothing_window"],
                cfg["smoothing_polyorder"],
            )
            local = extract_one_second_features(
                pred_df,
                smoothed_cols,
                num_workers=os.cpu_count(),
                duration=cfg.get("feature_duration", 1),
            )
        X_inf = local.drop(columns=["behavior", "timestamp"], errors="ignore")
        timestamps = local["timestamp"]
        X_inf = X_inf.reindex(columns=feature_order, fill_value=0)
        log(f"Running the model to predict behaviors for the {name.lower()} data…")
        preds_encoded = model.predict(X_inf)
        behaviors = le.inverse_transform(preds_encoded)
        results = pd.DataFrame({"timestamp": timestamps, "predicted_behavior": behaviors})

        final = results
        if cfg.get("apply_min_duration", False):
            min_dur = (
                pd.read_csv(cfg["min_duration_path"])
                .set_index("Behaviour")["min_duration_sec"]
                .to_dict()
            )
            log("Applying minimum-duration rules…")
            final = enforce_min_duration(results, min_dur)

        if "behavior" in local.columns:
            # retain ground truth to allow later comparison
            final["behavior"] = local["behavior"].to_numpy()

        # Replace missing predictions with the catch-all category before export
        final["predicted_behavior"] = final["predicted_behavior"].fillna("Other")

        pred_dir = os.path.join(exp_dir, "predictions")
        os.makedirs(pred_dir, exist_ok=True)
        csv_path = os.path.join(pred_dir, f"predicted_{name.lower()}.csv")
        save_ethogram_csv(final, csv_path)
        log(f"Predictions for {name} saved to {csv_path}")

        matrix_path = os.path.join(pred_dir, f"ethogram_{name.lower()}.pdf")
        log(f"Creating matrix PDF for {name} at {matrix_path}…")
        if "behavior" in local.columns:
            comp_df = local[["timestamp", "behavior"]].copy()
            comp_df["predicted_behavior"] = final["predicted_behavior"]
            plot_ethogram_matrix(
                comp_df,
                matrix_path,
                behavior_col="predicted_behavior",
                ground_truth_col="behavior",
                feature_duration=cfg.get("feature_duration", 4),
            )
        else:
            plot_ethogram_matrix(
                final,
                matrix_path,
                behavior_col="predicted_behavior",
                feature_duration=cfg.get("feature_duration", 4),
            )
        log(f"Matrix PDF for {name} saved to {matrix_path}")

        if "behavior" in local.columns:
            comp_df = local[["timestamp", "behavior"]].copy()
            comp_df["predicted_behavior"] = final["predicted_behavior"]
            pdf_path = os.path.join(pred_dir, f"hourly_comparison_{name.lower()}.pdf")
            log(f"Generating hourly comparison plot for {name}…")
            plot_hourly_comparison(comp_df, pdf_path)
            log(f"Hourly comparison plot for {name} saved to {pdf_path}")
        return final

    train_pred = predict_and_save(features_train, "Train")
    test_pred = predict_and_save(features_test, "Test")

    combined = (
        pd.concat([train_pred, test_pred]).sort_values("timestamp").reset_index(drop=True)
    )
    pred_dir = os.path.join(exp_dir, "predictions")
    comb_csv = os.path.join(pred_dir, "predicted_combined.csv")
    combined["predicted_behavior"] = combined["predicted_behavior"].fillna("Other")
    save_ethogram_csv(combined, comb_csv)
    log(f"Combined predictions saved to {comb_csv}")

    comb_pdf = os.path.join(pred_dir, "ethogram_combined.pdf")
    log(f"Creating combined matrix PDF at {comb_pdf}…")
    if "behavior" in combined.columns:
        plot_ethogram_matrix(
            combined,
            comb_pdf,
            behavior_col="predicted_behavior",
            ground_truth_col="behavior",
            feature_duration=cfg.get("feature_duration", 4),
        )
    else:
        plot_ethogram_matrix(
            combined,
            comb_pdf,
            behavior_col="predicted_behavior",
            feature_duration=cfg.get("feature_duration", 4),
        )
    log(f"Combined matrix PDF saved to {comb_pdf}")


if __name__ == "__main__":
    main()
    print("🐗 Processing complete! 🦌")

