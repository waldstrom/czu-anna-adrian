"""Train and evaluate an XGBoost model using repeated cross-validation."""

import os
import sys
import logging
import shutil
from datetime import datetime
from multiprocessing import freeze_support

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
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
from scipy.stats import t
from xgboost import XGBClassifier

from helpers.utils import (
    oversample_minority,
    enforce_min_duration,
    save_ethogram_csv,
    plot_hourly_comparison,
    plot_ethogram_matrix,
    prepare_ethogram_plot_data,
)


def setup_logger(log_path: str) -> logging.Logger:
    """Configure a logger that prints messages to the console **and** a file."""

    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path, mode="w")
    ch = logging.StreamHandler(sys.stdout)

    for h in (fh, ch):
        h.setFormatter(logging.Formatter("%(message)s"))

    logger.handlers = [fh, ch]
    return logger


def create_run_dir(base_dir: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"cv_run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    return run_dir


def create_fold_dir(run_dir: str, fold_idx: int) -> str:
    fold_dir = os.path.join(run_dir, f"fold_{fold_idx:02d}")
    for sub in ["logs", "models", "metrics", "plots", "predictions"]:
        os.makedirs(os.path.join(fold_dir, sub), exist_ok=True)
    return fold_dir


def train_one_fold(
    fold_idx: int,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict,
    drop_other: bool,
    fold_dir: str,
) -> dict:
    log = setup_logger(os.path.join(fold_dir, "logs", "training_log.txt")).info

    log(f"--- Starting Fold {fold_idx:02d} ---\n")

    if drop_other:
        train_df = train_df.copy()
        test_df = test_df.copy()
        train_df["behavior"] = train_df["behavior"].replace({"Other": pd.NA})
        test_df["behavior"] = test_df["behavior"].replace({"Other": pd.NA})
        train_df = train_df.dropna(subset=["behavior"])
        test_df = test_df.dropna(subset=["behavior"])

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

    model_path = os.path.join(fold_dir, "models", "xgb_model.json")
    model.get_booster().save_model(model_path)
    np.save(os.path.join(fold_dir, "models", "classes.npy"), le.classes_)
    np.save(os.path.join(fold_dir, "models", "feature_names.npy"), feature_order)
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
    log(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    # additional metrics
    log("\nAdditional Metrics:")
    probs = model.predict_proba(X_test)
    y_test_onehot = pd.get_dummies(y_test)
    if y_test_onehot.shape[1] > 1:
        auc_score = roc_auc_score(y_test_onehot, probs, multi_class="ovr")
    else:
        auc_score = float("nan")
        log("AUC: NaN (only one class present in test fold)")
    kappa = cohen_kappa_score(y_test, y_pred)
    ci_low, ci_high = proportion_confint(
        count=acc * len(y_test), nobs=len(y_test), alpha=0.05, method="normal"
    )
    ll = np.sum(np.log(probs[np.arange(len(y_test)), y_test]))
    n_params = model.n_estimators * X_train_bal.shape[1]
    aic = 2 * n_params - 2 * ll
    if not np.isnan(auc_score):
        log(f"AUC: {auc_score:.3f}")
    log(f"Cohen's kappa: {kappa:.3f}")
    log(f"95% CI for accuracy: ({ci_low:.3f}, {ci_high:.3f})")
    log(f"Approx. AIC: {aic:.1f}\n")

    metrics_df = pd.DataFrame({
        "accuracy": [acc],
        "auc": [auc_score],
        "cohen_kappa": [kappa],
        "ci_low": [ci_low],
        "ci_high": [ci_high],
        "aic": [aic],
    })
    metrics_df.to_csv(os.path.join(fold_dir, "metrics", "summary.csv"), index=False)

    # save confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 6))
    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(
        os.path.join(fold_dir, "metrics", "confusion_matrix.csv")
    )
    ax.imshow(cm, cmap="Blues")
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
    plot_path = os.path.join(fold_dir, "plots", "confusion_matrix.png")
    fig.savefig(plot_path)
    plt.close(fig)
    log(f"Confusion matrix plot saved to {plot_path}")

    # normalized confusion matrix
    fig, ax = plt.subplots(figsize=(6, 6))
    cm_norm = confusion_matrix(y_test, y_pred, normalize="true")
    ax.imshow(cm_norm, cmap="Blues")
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
    plot_path = os.path.join(fold_dir, "plots", "confusion_matrix_normalized.png")
    fig.savefig(plot_path)
    plt.close(fig)
    log(f"Normalized confusion matrix plot saved to {plot_path}")

    # classification report plot
    report = classification_report(
        y_test,
        y_pred,
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )
    rep_df = pd.DataFrame(report).transpose()
    rep_df.to_csv(os.path.join(fold_dir, "metrics", "classification_report.csv"))
    fig, ax = plt.subplots(figsize=(8, 6))
    rep_df.loc[le.classes_, ["precision", "recall", "f1-score"]].plot.bar(ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Classification Report")
    fig.tight_layout()
    rep_path = os.path.join(fold_dir, "plots", "classification_report.png")
    fig.savefig(rep_path)
    plt.close(fig)
    log(f"Classification report plot saved to {rep_path}")

    if y_test_onehot.shape[1] > 1:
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
        roc_path = os.path.join(fold_dir, "plots", "roc_curves.png")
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
        pr_path = os.path.join(fold_dir, "plots", "precision_recall_curves.png")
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
    fi_path = os.path.join(fold_dir, "plots", "feature_importance.png")
    fig.savefig(fi_path)
    plt.close(fig)
    log(f"Feature importance plot saved to {fi_path}")

    # --------------------------------------------------------------
    # Confidence score analysis
    # --------------------------------------------------------------
    thresholds = np.arange(0.0, 1.01, 0.05)
    excel_path = os.path.join(fold_dir, "metrics", "threshold_analysis.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        best_thr = 0.0
        best_macro = -1.0
        for subset_name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
            probs_subset = model.predict_proba(X)
            records = []
            for thr in thresholds:
                max_probs = probs_subset.max(axis=1)
                preds = np.where(max_probs >= thr, probs_subset.argmax(axis=1), -1)
                for idx, cls in enumerate(le.classes_):
                    tp = np.sum((preds == idx) & (y == idx))
                    fp = np.sum((preds == idx) & (y != idx))
                    fn = np.sum((preds != idx) & (y == idx))
                    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    f1 = (
                        2 * prec * rec / (prec + rec)
                        if (prec + rec) > 0
                        else 0.0
                    )
                    records.append(
                        {
                            "threshold": thr,
                            "class": cls,
                            "TP": tp,
                            "FP": fp,
                            "FN": fn,
                            "precision": prec,
                            "recall": rec,
                            "f1": f1,
                        }
                    )
            sub_df = pd.DataFrame(records)
            sub_df.to_excel(writer, sheet_name=f"{subset_name}_by_class", index=False)

            overall = []
            for thr, grp in sub_df.groupby("threshold"):
                tp_sum = grp["TP"].sum()
                fp_sum = grp["FP"].sum()
                fn_sum = grp["FN"].sum()
                micro_prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
                micro_rec = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
                micro_f1 = (
                    2 * micro_prec * micro_rec / (micro_prec + micro_rec)
                    if (micro_prec + micro_rec) > 0
                    else 0.0
                )
                macro_f1 = grp["f1"].mean()
                overall.append(
                    {
                        "threshold": thr,
                        "micro_f1": micro_f1,
                        "macro_f1": macro_f1,
                    }
                )
            overall_df = pd.DataFrame(overall)
            overall_df.to_excel(writer, sheet_name=f"{subset_name}_overall", index=False)

            for cls in le.classes_:
                cls_df = sub_df[sub_df["class"] == cls]
                cls_safe = cls.replace(" ", "_")
                fig, ax = plt.subplots()
                ax.plot(cls_df["threshold"], cls_df["TP"], label="TP")
                ax.plot(cls_df["threshold"], cls_df["FN"], label="FN")
                ax.plot(cls_df["threshold"], cls_df["FP"], label="FP")
                ax.set_xlabel("Confidence Threshold")
                ax.set_ylabel("Count")
                ax.set_title(f"{subset_name} - {cls}")
                ax.legend()
                fig.savefig(
                    os.path.join(fold_dir, "plots", f"{subset_name}_{cls_safe}_counts.png")
                )
                plt.close(fig)

                fig, ax = plt.subplots()
                ax.plot(cls_df["threshold"], cls_df["precision"], label="Precision")
                ax.plot(cls_df["threshold"], cls_df["recall"], label="Recall")
                ax.plot(cls_df["threshold"], cls_df["f1"], label="F1")
                ax.set_xlabel("Confidence Threshold")
                ax.set_ylabel("Score")
                ax.set_ylim(0, 1)
                ax.set_title(f"{subset_name} - {cls}")
                ax.legend()
                fig.savefig(
                    os.path.join(fold_dir, "plots", f"{subset_name}_{cls_safe}_metrics.png")
                )
                plt.close(fig)

            if subset_name == "test":
                idx_best = overall_df["macro_f1"].idxmax()
                best_thr = overall_df.loc[idx_best, "threshold"]
                best_macro = overall_df.loc[idx_best, "macro_f1"]
    log(f"Threshold analysis saved to {excel_path}")
    log(
        f"Recommended confidence threshold for inference: {best_thr:.2f} (macro F1={best_macro:.3f})"
    )

    # ------------------------------------------------------------------
    # Predict behaviors on Train and Test Data
    # ------------------------------------------------------------------
    log("\n--- 3. Predicting Behaviors on Train and Test Data ---")

    def predict_and_save(features_inf: pd.DataFrame, name: str) -> pd.DataFrame:
        local = features_inf.copy()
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
            final["behavior"] = local["behavior"].to_numpy()

        if drop_other:
            final["predicted_behavior"] = final["predicted_behavior"].replace(
                {"Other": pd.NA}
            )
        else:
            final["predicted_behavior"] = final["predicted_behavior"].fillna("Other")

        final = final.sort_values("timestamp").reset_index(drop=True)

        csv_path = os.path.join(fold_dir, "predictions", f"predicted_{name.lower()}.csv")
        save_ethogram_csv(final, csv_path, drop_other=drop_other)
        log(f"Predictions for {name} saved to {csv_path}")
        return final

    train_pred = predict_and_save(train_df, "Train")
    test_pred = predict_and_save(test_df, "Test")

    combined = pd.concat([train_pred, test_pred]).sort_values("timestamp").reset_index(
        drop=True
    )
    comb_csv = os.path.join(fold_dir, "predictions", "predicted_combined.csv")
    if drop_other:
        combined["predicted_behavior"] = combined["predicted_behavior"].replace(
            {"Other": pd.NA}
        )
    else:
        combined["predicted_behavior"] = combined["predicted_behavior"].fillna(
            "Other"
        )
    save_ethogram_csv(combined, comb_csv, drop_other=drop_other)
    log(f"Combined predictions saved to {comb_csv}")

    log("Preparing ethogram data for plotting…")
    train_plot = prepare_ethogram_plot_data(
        train_pred, ground_truth_col="behavior" if "behavior" in train_pred.columns else None
    )
    test_plot = prepare_ethogram_plot_data(
        test_pred, ground_truth_col="behavior" if "behavior" in test_pred.columns else None
    )
    comb_plot = prepare_ethogram_plot_data(
        combined, ground_truth_col="behavior" if "behavior" in combined.columns else None
    )

    matrix_path = os.path.join(fold_dir, "predictions", "ethogram_train.pdf")
    log(f"Creating matrix PDF for Train at {matrix_path}…")
    if "behavior" in train_plot.columns:
        plot_ethogram_matrix(
            train_plot,
            matrix_path,
            behavior_col="predicted_behavior",
            ground_truth_col="behavior",
            feature_duration=cfg.get("feature_duration", 4),
            num_workers=os.cpu_count(),
        )
        comp_pdf = os.path.join(fold_dir, "predictions", "hourly_comparison_train.pdf")
        log("Generating hourly comparison plot for Train…")
        plot_hourly_comparison(train_plot, comp_pdf, num_workers=os.cpu_count())
        log(f"Hourly comparison plot for Train saved to {comp_pdf}")
    else:
        plot_ethogram_matrix(
            train_plot,
            matrix_path,
            behavior_col="predicted_behavior",
            feature_duration=cfg.get("feature_duration", 4),
            num_workers=os.cpu_count(),
        )
    log(f"Matrix PDF for Train saved to {matrix_path}")

    matrix_path = os.path.join(fold_dir, "predictions", "ethogram_test.pdf")
    log(f"Creating matrix PDF for Test at {matrix_path}…")
    if "behavior" in test_plot.columns:
        plot_ethogram_matrix(
            test_plot,
            matrix_path,
            behavior_col="predicted_behavior",
            ground_truth_col="behavior",
            feature_duration=cfg.get("feature_duration", 4),
            num_workers=os.cpu_count(),
        )
        comp_pdf = os.path.join(fold_dir, "predictions", "hourly_comparison_test.pdf")
        log("Generating hourly comparison plot for Test…")
        plot_hourly_comparison(test_plot, comp_pdf, num_workers=os.cpu_count())
        log(f"Hourly comparison plot for Test saved to {comp_pdf}")
    else:
        plot_ethogram_matrix(
            test_plot,
            matrix_path,
            behavior_col="predicted_behavior",
            feature_duration=cfg.get("feature_duration", 4),
            num_workers=os.cpu_count(),
        )
    log(f"Matrix PDF for Test saved to {matrix_path}")

    comb_pdf = os.path.join(fold_dir, "predictions", "ethogram_combined.pdf")
    log(f"Creating combined matrix PDF at {comb_pdf}…")
    if "behavior" in comb_plot.columns:
        plot_ethogram_matrix(
            comb_plot,
            comb_pdf,
            behavior_col="predicted_behavior",
            ground_truth_col="behavior",
            feature_duration=cfg.get("feature_duration", 4),
            num_workers=os.cpu_count(),
        )
    else:
        plot_ethogram_matrix(
            comb_plot,
            comb_pdf,
            behavior_col="predicted_behavior",
            feature_duration=cfg.get("feature_duration", 4),
            num_workers=os.cpu_count(),
        )
    log(f"Combined matrix PDF saved to {comb_pdf}")

    return {
        "fold": fold_idx,
        "accuracy": acc,
        "auc": auc_score,
        "cohen_kappa": kappa,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "aic": aic,
        "best_threshold": best_thr,
        "best_macro_f1": best_macro,
        "classification_report": report,
    }


def _ci_from_samples(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return float("nan"), float("nan")
    mean = np.nanmean(values)
    std = np.nanstd(values, ddof=1)
    se = std / np.sqrt(values.size)
    tcrit = t.ppf(1 - alpha / 2, df=values.size - 1)
    return mean - tcrit * se, mean + tcrit * se


def _save_metric_summary(summary_df: pd.DataFrame, run_dir: str) -> None:
    metric_cols = [
        "accuracy",
        "auc",
        "cohen_kappa",
        "aic",
        "best_threshold",
        "best_macro_f1",
    ]
    records = []
    for metric in metric_cols:
        values = summary_df[metric].to_numpy(dtype=float)
        mean = np.nanmean(values)
        std = np.nanstd(values, ddof=1)
        ci_low, ci_high = _ci_from_samples(values)
        records.append(
            {
                "metric": metric,
                "mean": mean,
                "std": std,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n": np.sum(~np.isnan(values)),
            }
        )
    summary_stats = pd.DataFrame(records)
    summary_stats.to_csv(os.path.join(run_dir, "metrics", "cv_summary_stats.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(
        summary_stats["metric"],
        summary_stats["mean"],
        yerr=[
            summary_stats["mean"] - summary_stats["ci_low"],
            summary_stats["ci_high"] - summary_stats["mean"],
        ],
        fmt="o",
        capsize=5,
    )
    ax.set_title("Cross-Validation Metrics with 95% CI")
    ax.set_ylabel("Score")
    ax.set_xticks(range(len(summary_stats)))
    ax.set_xticklabels(summary_stats["metric"], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plots", "cv_metric_ci.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(summary_df["accuracy"], summary_df["auc"], alpha=0.7)
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("AUC")
    ax.set_title("Accuracy vs AUC Across Folds")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plots", "accuracy_vs_auc.png"))
    plt.close(fig)


def _save_class_summary(summary_df: pd.DataFrame, run_dir: str) -> None:
    rows = []
    for _, row in summary_df.iterrows():
        report = row["classification_report"]
        for cls, metrics in report.items():
            if cls in {"accuracy", "macro avg", "weighted avg"}:
                continue
            rows.append(
                {
                    "fold": row["fold"],
                    "class": cls,
                    "precision": metrics.get("precision", np.nan),
                    "recall": metrics.get("recall", np.nan),
                    "f1_score": metrics.get("f1-score", np.nan),
                    "support": metrics.get("support", np.nan),
                }
            )

    class_df = pd.DataFrame(rows)
    class_df.to_csv(os.path.join(run_dir, "metrics", "cv_class_metrics.csv"), index=False)

    agg_rows = []
    for cls, grp in class_df.groupby("class"):
        for metric in ["precision", "recall", "f1_score"]:
            values = grp[metric].to_numpy(dtype=float)
            mean = np.nanmean(values)
            std = np.nanstd(values, ddof=1)
            ci_low, ci_high = _ci_from_samples(values)
            agg_rows.append(
                {
                    "class": cls,
                    "metric": metric,
                    "mean": mean,
                    "std": std,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "n": np.sum(~np.isnan(values)),
                }
            )

    class_summary = pd.DataFrame(agg_rows)
    class_summary.to_csv(
        os.path.join(run_dir, "metrics", "cv_class_summary.csv"), index=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    f1_df = class_summary[class_summary["metric"] == "f1_score"]
    ax.errorbar(
        f1_df["class"],
        f1_df["mean"],
        yerr=[f1_df["mean"] - f1_df["ci_low"], f1_df["ci_high"] - f1_df["mean"]],
        fmt="o",
        capsize=5,
    )
    ax.set_title("Per-Class F1 with 95% CI")
    ax.set_ylabel("F1 Score")
    ax.set_xticks(range(len(f1_df)))
    ax.set_xticklabels(f1_df["class"], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plots", "cv_class_f1_ci.png"))
    plt.close(fig)


def main(config_path: str = "cv_config.yaml") -> None:
    with open(config_path) as f:
        all_cfg = yaml.safe_load(f)

    drop_other = all_cfg.get("replace_other_with_na", False)
    cfg = all_cfg["cv_train"]

    features_path = cfg["features_path"]
    num_folds = cfg.get("num_folds", 25)
    test_size = cfg.get("test_size", 0.20)
    random_seed = cfg.get("random_seed", 42)

    run_dir = create_run_dir(cfg["experiment_base_dir"])
    shutil.copy(config_path, os.path.join(run_dir, "cv_config.yaml"))

    base_log = setup_logger(os.path.join(run_dir, "logs", "cv_run_log.txt"))
    log = base_log.info

    log("--- Starting Cross-Validation Training ---\n")
    log(f"Loading full feature dataset from {features_path}")

    full_df = pd.read_csv(features_path, parse_dates=["timestamp"])

    if "behavior" not in full_df.columns:
        raise ValueError("Feature dataset must include a 'behavior' column for training")

    log(f"Total rows available for CV: {len(full_df)}")

    stratify = full_df["behavior"] if "behavior" in full_df.columns else None

    summaries = []
    for fold_idx in range(1, num_folds + 1):
        fold_dir = create_fold_dir(run_dir, fold_idx)
        shutil.copy(config_path, os.path.join(fold_dir, "cv_config.yaml"))
        log(f"\n--- Preparing Fold {fold_idx:02d}/{num_folds} ---")
        train_df, test_df = train_test_split(
            full_df,
            test_size=test_size,
            random_state=random_seed + fold_idx,
            stratify=stratify,
        )
        summary = train_one_fold(
            fold_idx,
            train_df,
            test_df,
            cfg,
            drop_other,
            fold_dir,
        )
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    metrics_df = summary_df.drop(columns=["classification_report"])
    summary_csv = os.path.join(run_dir, "metrics", "cv_summary.csv")
    metrics_df.to_csv(summary_csv, index=False)
    log(f"\nCross-validation summary saved to {summary_csv}")

    _save_metric_summary(metrics_df, run_dir)
    _save_class_summary(summary_df, run_dir)
    log("Aggregate CV metrics and class summaries saved.")


if __name__ == "__main__":
    freeze_support()
    config_arg = sys.argv[1] if len(sys.argv) > 1 else "cv_config.yaml"
    main(config_arg)
    print("🐗 Processing complete! 🦌")
