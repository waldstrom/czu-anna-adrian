# MIT License — Copyright (c) 2026 Adrian F. Meyer
#
# Released under the MIT License. Provided "as is", without warranty.
#
# Citation requested:
# Pilská et al. (2026) Machine-Learning Classification of Red Deer Behaviour Using
# Multisensor Biologging: An XGBoost Approach. (in preparation)
"""Generate an ethogram (behavior timeline) with step-by-step explanations."""

import os
import sys
from multiprocessing import freeze_support

import yaml
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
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
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from helpers.utils import (
    load_sensor_data,
    smooth_signal,
    extract_one_second_features,
    enforce_min_duration,
    clean_numeric_columns,
    plot_hourly_comparison,
    plot_ethogram_matrix,
    save_ethogram_csv,
    prepare_ethogram_plot_data,
    BEHAVIOR_TO_IDX,
)

DEFAULT_CONFIG = os.path.join("configs", "config.yaml")


def _replace_short_resting(
    df: pd.DataFrame, *, min_duration: int = 5, lookback: int = 10
) -> pd.DataFrame:
    """Replace short ``Resting`` bouts with majority of preceding interval."""

    res = df.copy()
    grp = res["predicted_behavior"].ne(res["predicted_behavior"].shift()).cumsum()
    segments = res.groupby(grp)
    for _, seg in segments:
        label = seg["predicted_behavior"].iloc[0]
        if label != "Resting" or len(seg) >= min_duration:
            continue
        start = seg.index[0]
        end = seg.index[-1]
        prev_start = max(0, start - lookback)
        preceding = res.loc[prev_start : start - 1, "predicted_behavior"]
        if preceding.empty:
            print(
                f"⚠️ Warning: not enough data to replace short resting at "
                f"{res.loc[start, 'timestamp']}"
            )
            continue
        majority = preceding.mode()
        if majority.empty:
            print(
                f"⚠️ Warning: could not determine majority behaviour before short "
                f"resting at {res.loc[start, 'timestamp']}"
            )
            continue
        res.loc[start:end, "predicted_behavior"] = majority.iloc[0]
    return res


def _validate_sleeping(
    df: pd.DataFrame, *, required_rest: int = 10
) -> pd.DataFrame:
    """Ensure ``Sleeping`` is preceded by consecutive ``Resting``."""

    res = df.copy()
    grp = res["predicted_behavior"].ne(res["predicted_behavior"].shift()).cumsum()
    segments = res.groupby(grp)
    for _, seg in segments:
        label = seg["predicted_behavior"].iloc[0]
        if label != "Sleeping":
            continue
        start = seg.index[0]
        prev_start = start - required_rest
        if prev_start < 0:
            print(
                f"⚠️ Warning: insufficient data before sleeping at "
                f"{res.loc[start, 'timestamp']}"
            )
            continue
        preceding = res.loc[prev_start:start - 1, "predicted_behavior"]
        if (preceding == "Resting").all():
            continue
        majority = "Vigilance"
        if preceding.empty:
            print(
                f"⚠️ Warning: could not verify resting before sleeping at "
                f"{res.loc[start, 'timestamp']}"
            )
            continue
        res.loc[seg.index, "predicted_behavior"] = majority
    return res

def main(config_path: str = DEFAULT_CONFIG) -> None:
    """Run inference to generate an ethogram using a trained model."""

    print("🔍 Reading configuration for inference…")
    with open(config_path) as f:
        all_cfg = yaml.safe_load(f)
    cfg = all_cfg["inference"]
    drop_other = all_cfg.get("replace_other_with_na", False)

    steps_cfg = cfg.get("steps", {})
    run_smoothing = steps_cfg.get("smoothing", True)
    run_plausibility = steps_cfg.get("plausibility_checks", True)
    run_min_duration = steps_cfg.get("min_duration", cfg.get("apply_min_duration", False))
    exports_cfg = cfg.get("exports", {})
    export_ethogram = exports_cfg.get("ethogram_csv", True)
    export_plots = exports_cfg.get("plots", False)
    export_ethogram_matrix = exports_cfg.get("ethogram_matrix", export_plots)
    export_hourly = exports_cfg.get("hourly_comparison", export_plots)
    export_metrics = exports_cfg.get("metrics", False)
    export_metric_plots = exports_cfg.get("metrics_plots", export_metrics)
    export_full = exports_cfg.get("full_predictions", cfg.get("predict_everything", False))
    export_chunks = exports_cfg.get(
        "chunked_ethograms", cfg.get("create_chunked_output", False)
    )

    print(f"📄 Loading data to predict from: {cfg['input_file']}")
    df = load_sensor_data(cfg["input_file"], date_format="%d/%m/%Y")
    if drop_other and "behavior" in df.columns:
        df["behavior"] = df["behavior"].replace({"Other": pd.NA})
    COLUMNS_TO_SMOOTH = [
        "Acc_x sm",
        "Acc_y sm",
        "Acc_z sm",
        "Mag_x",
        "Mag_y",
        "Mag_z",
        "VeDBA",
    ]
    df = clean_numeric_columns(df, COLUMNS_TO_SMOOTH)

    if run_smoothing:
        print("Applying smoothing filter to reduce noise…")
        df_smoothed = smooth_signal(
            df,
            COLUMNS_TO_SMOOTH,
            cfg["smoothing_window"],
            cfg["smoothing_polyorder"],
        )
    else:
        print("Skipping smoothing step (using raw signals for features)…")
        df_smoothed = df.copy()
        for col in COLUMNS_TO_SMOOTH:
            if col in df_smoothed:
                df_smoothed[f"smoothed_{col}"] = df_smoothed[col]
    print(f"Extracting {cfg.get('feature_duration', 1)}-second statistical features…")
    smoothed_cols = [f"smoothed_{c}" for c in COLUMNS_TO_SMOOTH]
    features_df = extract_one_second_features(
        df_smoothed,
        smoothed_cols,
        num_workers=os.cpu_count(),
        duration=cfg.get("feature_duration", 1),
        progress=True,
    )
    X_infer = features_df.drop(columns=["behavior", "timestamp"], errors="ignore")
    timestamps = features_df["timestamp"]

    feature_path = os.path.join(os.path.dirname(cfg["weights_path"]), "feature_names.npy")
    if os.path.exists(feature_path):
        feature_order = np.load(feature_path, allow_pickle=True)
        X_infer = X_infer.reindex(columns=feature_order, fill_value=0)

    print("Loading trained model from disk…")
    model = XGBClassifier()
    model.load_model(cfg["weights_path"])

    # load label classes saved during training
    classes_path = os.path.join(os.path.dirname(cfg["weights_path"]), "classes.npy")
    le = LabelEncoder()
    le.classes_ = np.load(classes_path, allow_pickle=True)
    print("Label classes loaded:", list(le.classes_))

    print("Running inference to classify each window…")
    conf_thr = cfg.get("confidence_threshold", 0.0)
    probs = model.predict_proba(X_infer)
    probs_df = pd.DataFrame(probs, index=X_infer.index, columns=model.classes_)
    preds_encoded = probs.argmax(axis=1)
    max_probs = probs.max(axis=1)
    behaviors = le.inverse_transform(preds_encoded)
    behaviors = pd.Series(behaviors, index=X_infer.index)
    behaviors[max_probs < conf_thr] = pd.NA

    results = pd.DataFrame({"timestamp": timestamps, "predicted_behavior": behaviors})

    final_results = results
    if run_min_duration:
        min_durations = (
            pd.read_csv(cfg["min_duration_path"])
            .set_index("Behaviour")["min_duration_sec"]
            .to_dict()
        )
        print("Ensuring predicted behaviors last at least the minimum duration…")
        final_results = enforce_min_duration(results, min_durations)

# ensure rows are strictly ordered in time before expanding
    final_results = final_results.sort_values("timestamp").reset_index(drop=True)
    if drop_other:
        final_results["predicted_behavior"] = final_results["predicted_behavior"].replace(
            {"Other": pd.NA}
        )

    # optional plausibility checks
    plaus_cfg = cfg.get("plausibility", {})
    if run_plausibility:
        if plaus_cfg.get("enforce_short_resting", False):
            final_results = _replace_short_resting(final_results)
        if plaus_cfg.get("sleeping_requires_resting", False):
            final_results = _validate_sleeping(final_results)

    if export_full:
        print("Exporting predictions for every raw event…")
        expanded = df.copy()
        expanded["second"] = expanded["timestamp"].dt.floor(
            f"{cfg.get('feature_duration', 1)}s"
        )
        pred_map = final_results.set_index("timestamp")["predicted_behavior"]
        expanded["behaviour"] = expanded["second"].map(pred_map)
        expanded["behaviour"] = expanded["behaviour"].map(BEHAVIOR_TO_IDX).astype(
            "Int64"
        )
        expanded = expanded.drop(columns=["second", "Category", "behavior"], errors="ignore")
        cols = ["behaviour"] + [c for c in expanded.columns if c != "behaviour"]
        full_out = os.path.splitext(cfg["output_file"])[0] + "_full.csv"
        expanded[cols].to_csv(full_out, index=False)
        print(f"✅ Full prediction CSV saved to {full_out}")

    out_dir = os.path.dirname(cfg["output_file"])
    metrics_dir = os.path.join(out_dir, "inference_metrics")
    plots_dir = os.path.join(out_dir, "inference_plots")

    if export_ethogram or export_plots or export_metrics or export_chunks:
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)

    plot_chunks = []
    if export_ethogram and export_chunks:
        final_results["chunk_day"] = final_results["timestamp"].dt.floor("D")
        for day, grp in final_results.groupby("chunk_day"):
            suffix = day.strftime("%Y%m%d")
            out_csv = f"{os.path.splitext(cfg['output_file'])[0]}_{suffix}.csv"
            save_ethogram_csv(grp.drop(columns="chunk_day"), out_csv, drop_other=drop_other)
            print(f"✅ Ethogram generated and saved to {out_csv}")
            if export_plots:
                if "behavior" in features_df.columns:
                    mask = features_df["timestamp"].dt.floor("D") == day
                    comp_df = features_df.loc[mask, ["timestamp", "behavior"]].copy()
                    if drop_other:
                        comp_df["behavior"] = comp_df["behavior"].replace({"Other": pd.NA})
                    comp_df["predicted_behavior"] = grp.drop(columns="chunk_day")[
                        "predicted_behavior"
                    ].values
                    plot_df = prepare_ethogram_plot_data(
                        comp_df, ground_truth_col="behavior"
                    )
                else:
                    plot_df = prepare_ethogram_plot_data(grp.drop(columns="chunk_day"))
                plot_chunks.append((suffix, plot_df))
        # generate PDFs after all CSVs are written
        if export_plots:
            for suffix, plot_df in plot_chunks:
                matrix_pdf = os.path.join(plots_dir, f"ethogram_matrix_{suffix}.pdf")
                print(f"Creating matrix PDF at {matrix_pdf}…")
                plot_ethogram_matrix(
                    plot_df,
                    matrix_pdf,
                    behavior_col="predicted_behavior",
                    ground_truth_col="behavior" if "behavior" in plot_df.columns else None,
                    feature_duration=cfg.get("feature_duration", 4),
                )
                if "behavior" in plot_df.columns:
                    pdf_path = os.path.join(plots_dir, f"hourly_comparison_{suffix}.pdf")
                    print(f"Creating hourly comparison plot at {pdf_path}…")
                    plot_hourly_comparison(plot_df, pdf_path)
    elif export_ethogram:
        save_ethogram_csv(final_results, cfg["output_file"], drop_other=drop_other)
        print(f"✅ Ethogram generated and saved to {cfg['output_file']}")

        if export_plots:
            if "behavior" in features_df.columns:
                comp_df = features_df[["timestamp", "behavior"]].copy()
                if drop_other:
                    comp_df["behavior"] = comp_df["behavior"].replace({"Other": pd.NA})
                comp_df["predicted_behavior"] = final_results["predicted_behavior"]
                plot_data = prepare_ethogram_plot_data(
                    comp_df, ground_truth_col="behavior"
                )
            else:
                plot_data = prepare_ethogram_plot_data(final_results)

        if export_ethogram_matrix:
            matrix_pdf = os.path.join(plots_dir, "ethogram_matrix.pdf")
            print(f"Creating matrix PDF at {matrix_pdf}…")
            plot_ethogram_matrix(
                plot_data,
                matrix_pdf,
                behavior_col="predicted_behavior",
                ground_truth_col="behavior" if "behavior" in plot_data.columns else None,
                feature_duration=cfg.get("feature_duration", 4),
            )
        if export_hourly and "behavior" in features_df.columns:
            pdf_path = cfg.get("comparison_plot_path", "hourly_comparison.pdf")
            pdf_path = os.path.join(plots_dir, os.path.basename(pdf_path))
            print(f"Creating hourly comparison plot at {pdf_path}…")
            plot_hourly_comparison(plot_data, pdf_path)
    elif export_plots:
        if "behavior" in features_df.columns:
            comp_df = features_df[["timestamp", "behavior"]].copy()
            if drop_other:
                comp_df["behavior"] = comp_df["behavior"].replace({"Other": pd.NA})
            comp_df["predicted_behavior"] = final_results["predicted_behavior"]
            plot_data = prepare_ethogram_plot_data(comp_df, ground_truth_col="behavior")
        else:
            plot_data = prepare_ethogram_plot_data(final_results)

        if export_ethogram_matrix:
            matrix_pdf = os.path.join(plots_dir, "ethogram_matrix.pdf")
            print(f"Creating matrix PDF at {matrix_pdf} (ethogram export disabled)…")
            plot_ethogram_matrix(
                plot_data,
                matrix_pdf,
                behavior_col="predicted_behavior",
                ground_truth_col="behavior" if "behavior" in plot_data.columns else None,
                feature_duration=cfg.get("feature_duration", 4),
            )
        if export_hourly and "behavior" in features_df.columns:
            pdf_path = cfg.get("comparison_plot_path", "hourly_comparison.pdf")
            pdf_path = os.path.join(plots_dir, os.path.basename(pdf_path))
            print(f"Creating hourly comparison plot at {pdf_path}…")
            plot_hourly_comparison(plot_data, pdf_path)

    if export_metrics and "behavior" in features_df.columns:
        eval_df = pd.DataFrame({"y_true": features_df["behavior"], "y_pred": behaviors})
        if drop_other:
            eval_df = eval_df.dropna()
        if eval_df.empty:
            print("No ground truth labels available; skipping evaluation metrics.")
        else:
            y_true = eval_df["y_true"]
            y_pred = eval_df["y_pred"]

            # Build the label list to include any unseen classes from the data
            label_order = list(le.classes_)
            extra_labels = sorted((set(y_true) | set(y_pred)) - set(label_order))
            all_labels = label_order + extra_labels

            acc = accuracy_score(y_true, y_pred)
            cm = confusion_matrix(y_true, y_pred, labels=all_labels)
            report = classification_report(
                y_true,
                y_pred,
                labels=all_labels,
                target_names=all_labels,
                output_dict=True,
                zero_division=0,
            )

            probs_eval = probs_df.loc[eval_df.index].to_numpy()
            y_true_onehot = pd.get_dummies(y_true).reindex(
                columns=model.classes_, fill_value=0
            )
            try:
                auc_score = roc_auc_score(y_true_onehot, probs_eval, multi_class="ovr")
            except ValueError:
                auc_score = float("nan")
            kappa = cohen_kappa_score(y_true, y_pred)
            ci_low, ci_high = proportion_confint(
                count=acc * len(y_true), nobs=len(y_true), alpha=0.05, method="normal"
            )

            metrics_df = pd.DataFrame(
                {
                    "accuracy": [acc],
                    "auc": [auc_score],
                    "cohen_kappa": [kappa],
                    "ci_low": [ci_low],
                    "ci_high": [ci_high],
                }
            )
            metrics_df.to_csv(os.path.join(metrics_dir, "summary.csv"), index=False)
            pd.DataFrame(cm, index=all_labels, columns=all_labels).to_csv(
                os.path.join(metrics_dir, "confusion_matrix.csv")
            )
            rep_df = pd.DataFrame(report).transpose()
            rep_df.to_csv(
                os.path.join(metrics_dir, "classification_report.csv")
            )

            # plots
            if export_metric_plots:
                fig, ax = plt.subplots(figsize=(6, 6))
                im = ax.imshow(cm, cmap="Blues")
                ax.set_xticks(range(len(all_labels)))
                ax.set_yticks(range(len(all_labels)))
                ax.set_xticklabels(all_labels, rotation=45, ha="right")
                ax.set_yticklabels(all_labels)
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, "confusion_matrix.png"))
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(6, 6))
                cm_norm = confusion_matrix(
                    y_true, y_pred, labels=all_labels, normalize="true"
                )
                im = ax.imshow(cm_norm, cmap="Blues")
                ax.set_xticks(range(len(all_labels)))
                ax.set_yticks(range(len(all_labels)))
                ax.set_xticklabels(all_labels, rotation=45, ha="right")
                ax.set_yticklabels(all_labels)
                for i in range(cm_norm.shape[0]):
                    for j in range(cm_norm.shape[1]):
                        ax.text(
                            j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", color="black"
                        )
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, "confusion_matrix_normalized.png"))
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(8, 6))
                rep_df.loc[all_labels, ["precision", "recall", "f1-score"]].plot.bar(
                    ax=ax
                )
                ax.set_ylim(0, 1)
                ax.set_ylabel("score")
                ax.set_title("Classification Report")
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, "classification_report.png"))
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(8, 6))
                for i, cls in enumerate(label_order):
                    fpr, tpr, _ = roc_curve(y_true_onehot.iloc[:, i], probs_eval[:, i])
                    roc_auc = auc(fpr, tpr)
                    ax.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.2f})")
                ax.plot([0, 1], [0, 1], "k--")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, "roc_curves.png"))
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(8, 6))
                for i, cls in enumerate(label_order):
                    prec, rec, _ = precision_recall_curve(
                        y_true_onehot.iloc[:, i], probs_eval[:, i]
                    )
                    pr_auc = auc(rec, prec)
                    ax.plot(rec, prec, label=f"{cls} (AUC={pr_auc:.2f})")
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, "precision_recall_curves.png"))
                plt.close(fig)
    elif export_hourly and export_plots and "behavior" in features_df.columns:
        print("Evaluation metrics skipped by configuration.")

        comp_df = features_df[["timestamp", "behavior"]].copy()
        comp_df["predicted_behavior"] = final_results["predicted_behavior"]
        comp_plot = prepare_ethogram_plot_data(comp_df, ground_truth_col="behavior")
        pdf_path = cfg.get("comparison_plot_path", "hourly_comparison.pdf")
        pdf_path = os.path.join(plots_dir, os.path.basename(pdf_path))
        print(f"Creating hourly comparison plot at {pdf_path}…")
        plot_hourly_comparison(comp_plot, pdf_path)


if __name__ == "__main__":
    freeze_support()
    config_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG
    main(config_arg)
    print("🐗 Processing complete! 🦌")
