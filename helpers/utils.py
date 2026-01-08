# MIT License — Copyright (c) 2026 Adrian F. Meyer
#
# Released under the MIT License. Provided "as is", without warranty.
#
# Citation requested:
# Pilská et al. (2026) Machine-Learning Classification of Red Deer Behaviour Using
# Multisensor Biologging: An XGBoost Approach. (in preparation)
"""Shared utility helpers for preprocessing, training, and inference."""

import os
import io
from datetime import datetime
from typing import Dict, List, Tuple
import multiprocessing
import functools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import skew, kurtosis
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PyPDF2 import PdfMerger
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Behaviour colour definitions used across the project
# ---------------------------------------------------------------------------

# Mapping of behaviour labels to RGB tuples (0-255 scale)
BEHAVIOR_COLORS = {
    "Vigilance": (255, 0, 0),
    "Walking": (0, 255, 0),
    "Running": (0, 0, 255),
    "Foraging": (255, 255, 0),
    "Resting": (0, 255, 255),
    "Trotting": (255, 0, 255),
    "Other": (128, 0, 255),
    "Sleeping": (0, 128, 255),
}

# Normalised colour map (index 0 is white for gaps)
BEHAVIOR_TO_IDX = {b: i + 1 for i, b in enumerate(BEHAVIOR_COLORS)}
IDX_TO_BEHAVIOR = {i + 1: b for i, b in enumerate(BEHAVIOR_COLORS)}
BEHAVIOR_CMAP = ListedColormap(
    [(1, 1, 1)]
    + [tuple(np.array(rgb) / 255.0) for rgb in BEHAVIOR_COLORS.values()]
)


def create_experiment_folder(base_dir: str) -> str:
    """Create an experiment folder with timestamped subdirectories."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_path = os.path.join(base_dir, f"experiment_{timestamp}")
    for sub in ["logs", "models", "metrics", "plots"]:
        os.makedirs(os.path.join(exp_path, sub), exist_ok=True)
    return exp_path


# ---------------------------------------------------------------------------
# Data Processing Helpers
# ---------------------------------------------------------------------------

def load_sensor_data(path: str, date_format: str = None) -> pd.DataFrame:
    """Load sensor CSV and construct a ``timestamp`` column with verbose logging."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()

    if {"Date", "Time hh:mm:ss"}.issubset(df.columns):
        fmt = f"{date_format} %H:%M:%S" if date_format else None
        print(
            f"Attempting to parse 'Date' + 'Time hh:mm:ss' from {path} with format: {fmt}"
        )
        df["timestamp"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time hh:mm:ss"].astype(str),
            format=fmt,
            errors="coerce",
        )
    elif "timestamp" in df.columns:
        print(f"Attempting to parse 'timestamp' from {path}")
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    else:
        raise ValueError("CSV must contain timestamp information")

    df.dropna(subset=["timestamp"], inplace=True)

    if "Category" in df.columns:
        df["behavior"] = df["Category"].astype(str).str.strip()

    return df


def smooth_signal(df: pd.DataFrame, columns: List[str], window_size: int, poly_order: int) -> pd.DataFrame:
    """Apply Savitzky-Golay smoothing to specified columns."""
    result = df.copy()
    for col in columns:
        if col not in result:
            continue
        series = pd.to_numeric(result[col], errors="coerce").fillna(0)
        w = window_size + 1 if window_size % 2 == 0 else window_size
        if len(series) >= w:
            result[f"smoothed_{col}"] = savgol_filter(series.to_numpy(), w, poly_order)
        else:
            result[f"smoothed_{col}"] = series
    return result


def downsample_to_1hz_median(df: pd.DataFrame) -> pd.DataFrame:
    """Downsample dataframe to 1 Hz using the median for numeric columns."""
    if "timestamp" not in df.columns:
        raise ValueError("timestamp column required for downsampling")

    res = df.copy()
    res["second"] = res["timestamp"].dt.floor("s")

    numeric_cols = res.select_dtypes(include=np.number).columns
    non_numeric = res.select_dtypes(exclude=np.number).columns.difference(["timestamp", "second"])

    agg: Dict[str, str] = {c: "median" for c in numeric_cols}
    agg.update({c: "first" for c in non_numeric})
    if "behavior" in res.columns:
        agg["behavior"] = lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]

    resampled = res.groupby("second", as_index=False).agg(agg)
    return resampled.rename(columns={"second": "timestamp"})


def _calc_second_features(
    group_data: Tuple[pd.Timestamp, pd.DataFrame], numeric_cols: List[str]
) -> Dict[str, any]:
    """Helper for ``extract_one_second_features`` computing stats for one second.

    Parameters
    ----------
    group_data : Tuple[pd.Timestamp, DataFrame]
        The timestamp second and the group of rows within that second.
    numeric_cols : list
        Numeric columns for which statistics should be calculated.
    """

    sec, grp = group_data
    out: Dict[str, any] = {"timestamp": sec}
    try:
        for col in numeric_cols:
            arr = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy()
            if arr.size == 0:
                out.update(
                    {
                        f"mean_{col}": np.nan,
                        f"median_{col}": np.nan,
                        f"std_{col}": np.nan,
                        f"min_{col}": np.nan,
                        f"max_{col}": np.nan,
                        f"skew_{col}": np.nan,
                        f"kurtosis_{col}": np.nan,
                    }
                )
                continue
            out[f"mean_{col}"] = arr.mean()
            out[f"median_{col}"] = np.median(arr)
            out[f"std_{col}"] = arr.std(ddof=1) if arr.size > 1 else 0.0
            out[f"min_{col}"] = arr.min()
            out[f"max_{col}"] = arr.max()
            out[f"skew_{col}"] = skew(arr, bias=False) if arr.size > 2 else 0.0
            out[f"kurtosis_{col}"] = (
                kurtosis(arr, fisher=False, bias=False) if arr.size > 3 else 0.0
            )
        if "behavior" in grp.columns:
            mode = grp["behavior"].mode()
            out["behavior"] = (
                mode.iloc[0] if not mode.empty else grp["behavior"].iloc[0]
            )
    except Exception as e:
        print(f"Error processing second {sec}: {e}")
    return out


def extract_one_second_features(
    df: pd.DataFrame,
    numeric_cols: List[str],
    num_workers: int = 1,
    *,
    duration: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Compute statistical features for fixed-duration windows.

    Parameters
    ----------
    df : DataFrame with a ``timestamp`` column and smoothed sensor columns
    numeric_cols : columns for which to compute statistics

    Returns
    -------
    ``duration`` controls the size of each window in seconds. The returned
    DataFrame contains one row per window with statistics and optionally a
    behavior label.
    """

    if "timestamp" not in df.columns:
        raise ValueError("timestamp column required for feature extraction")

    res = df.copy()
    res["second"] = res["timestamp"].dt.floor(f"{duration}s")

    grouped = res.groupby("second")
    total = res["second"].nunique()

    if num_workers and num_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            iterator = pool.imap_unordered(
                functools.partial(_calc_second_features, numeric_cols=numeric_cols),
                grouped,
            )
            if progress:
                from tqdm import tqdm

                rows = list(tqdm(iterator, total=total, desc="Feature extraction"))
            else:
                rows = list(iterator)
    else:
        iterator = grouped
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=total, desc="Feature extraction")
        rows = [
            _calc_second_features(g, numeric_cols=numeric_cols)
            for g in iterator
        ]

    features = pd.DataFrame(rows)
    return features.sort_values("timestamp").reset_index(drop=True)


def extract_features(df: pd.DataFrame, window_size: int) -> Tuple[pd.DataFrame, List[str], List[pd.Timestamp]]:
    """Extract statistical features from smoothed sensor data."""
    acc_cols = ["smoothed_Acc_x sm", "smoothed_Acc_y sm", "smoothed_Acc_z sm"]
    mag_cols = ["smoothed_Mag_x", "smoothed_Mag_y", "smoothed_Mag_z"]
    vedba_col = "smoothed_VeDBA"
    required = acc_cols + mag_cols + [vedba_col]

    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing column {c} for feature extraction")

    feats, behaviors, ts = [], [], []
    for i in range(0, len(df) - window_size + 1, window_size):
        window = df.iloc[i : i + window_size]
        feature: Dict[str, float] = {}
        for col in required:
            feature[f"mean_{col}"] = window[col].mean()
            feature[f"std_{col}"] = window[col].std()
            feature[f"min_{col}"] = window[col].min()
            feature[f"max_{col}"] = window[col].max()
        feats.append(feature)
        if "behavior" in df.columns:
            behaviors.append(window["behavior"].iloc[-1])
        ts.append(window["timestamp"].iloc[0])

    features_df = pd.DataFrame(feats).fillna(0)
    return features_df, behaviors, ts


def oversample_minority(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    enabled: bool = True,
    strategy: str = "strict",
    ratio: float = 1.0,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Oversample minority classes with configurable strictness.

    Parameters
    ----------
    X, y : training data and labels
    enabled : whether oversampling should be performed. If ``False`` the input
        is returned unchanged.
    strategy : ``"strict"`` to equalise all class counts to the majority count
        or ``"moderate"`` to oversample up to ``ratio`` of the majority size.
    ratio : fraction of the majority class size to target when ``strategy`` is
        ``"moderate"``. Ignored for ``"strict"``.
    """

    if not enabled:
        return X, y

    df = X.copy()
    df["label"] = y
    class_counts = df["label"].value_counts()
    max_size = class_counts.max()

    if strategy not in {"strict", "moderate"}:
        raise ValueError("strategy must be 'strict' or 'moderate'")

    target_size = max_size if strategy == "strict" else int(max_size * ratio)
    target_size = max(target_size, 1)

    parts = [df]
    for cls, count in class_counts.items():
        desired = max_size if strategy == "strict" else min(target_size, max_size)
        if count < desired:
            parts.append(
                df[df["label"] == cls].sample(
                    desired - count, replace=True, random_state=42
                )
            )

    out = pd.concat(parts)
    return out.drop(columns="label"), out["label"].to_numpy()


def clean_numeric_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Convert columns to numeric with verbose logging and fill NaNs with the median."""
    print("--- Cleaning and converting prediction columns to numeric for smoothing ---")
    for col in columns:
        if col not in df:
            continue
        orig_dtype = df[col].dtype
        print(f"Processing column: {col} (Original Dtype: {orig_dtype})")
        series = pd.to_numeric(df[col], errors="coerce")
        n_na = series.isna().sum()
        if n_na > 0:
            print(f"  Warning: Coerced {n_na} non-numeric to NaN in '{col}'.")
            median = series.median()
            series = series.fillna(median)
            print(f"  Filled NaNs in '{col}' with median: {median:.4f}")
        df[col] = series
        print(f"  Column {col} Dtype after cleaning: {df[col].dtype}")
    return df


def enforce_min_duration(df: pd.DataFrame, min_dur: Dict[str, int]) -> pd.DataFrame:
    """Replace short predicted behavior segments with the preceding behavior."""
    if df.empty:
        return df

    df = df.copy()
    df["group"] = (df.predicted_behavior != df.predicted_behavior.shift()).cumsum()
    corrected = []
    prev_behavior = None
    for _, grp in df.groupby("group"):
        behav = grp.predicted_behavior.iloc[0]
        required = min_dur.get(str(behav), 1)
        if len(grp) < required and prev_behavior is not None:
            corrected.extend([prev_behavior] * len(grp))
        else:
            corrected.extend([behav] * len(grp))
            prev_behavior = behav
    df["predicted_behavior"] = corrected
    return df.drop(columns="group")


def save_ethogram_csv(df: pd.DataFrame, path: str, *, drop_other: bool = False) -> None:
    """Save prediction dataframe to the ethogram CSV format used by collar software.

    Parameters
    ----------
    df : DataFrame
        Prediction dataframe containing ``timestamp`` and ``predicted_behavior``.
    path : str
        Where to write the ethogram CSV.
    drop_other : bool, optional
        If ``True``, rows with the behaviour ``"Other"`` or missing labels are
        removed.  The "Other" entry in the header is replaced with an "NA"
        placeholder so downstream tools retain the expected numeric code ``7``.

    The collar software expects the behavior column in the data section to be a
    numeric code rather than the human-readable label. Codes are mapped using
    :data:`BEHAVIOR_TO_IDX` so that exported ethograms contain integers between
    1 and 14 instead of strings such as ``"Feeding"`` or ``"Running"``.
    """

    header = [
        "type;code;red (0-255);green (0-255);blue (0-255);",
        "Vigilance;1;255;0;0;",
        "Walking;2;0;255;0;",
        "Running;3;0;0;255;",
        "Foraging;4;255;255;0;",
        "Resting;5;0;255;255;",
        "Trotting;6;255;0;255;",
        "Other;7;128;0;255;",
        "Sleeping;8;0;128;255;",
        ";;;;;",
        ";;;;;",
        ";;;;;",
        ";;;;;",
        ";;;;;",
        ";;;;;",
        (
            "DO NOT MOVE THIS LINE OR DELETE ANY OF THE LINES ABOVE IT. "
            "Note that if a value in the events column below > 0 then duration (seconds) "
            "is ignored and the width is calculated from the events value;;;;;"
        ),
        "date;start;duration;behavior;decimal;events width",
    ]

    if drop_other:
        header = [
            "NA;7;0;0;0;" if line.startswith("Other;") else line for line in header
        ]

    df = df.copy()
    if drop_other:
        df = df[df["predicted_behavior"].notna()]

    df["behavior"] = df["predicted_behavior"].map(BEHAVIOR_TO_IDX)
    df = df.dropna(subset=["behavior"]).copy()
    df["behavior"] = df["behavior"].astype(int)
    df["duration"] = 1

    # Collapse consecutive rows with the same behaviour into a single entry
    grp = df["behavior"].ne(df["behavior"].shift()).cumsum()
    agg = df.groupby(grp).agg(
        timestamp=("timestamp", "first"),
        behavior=("behavior", "first"),
        duration=("duration", "sum"),
    )

    agg["date"] = agg["timestamp"].dt.strftime("%d/%m/%Y")
    agg["start"] = agg["timestamp"].dt.strftime("%H:%M:%S")
    agg["decimal"] = ""
    agg["events width"] = ""

    with open(path, "w", newline="") as f:
        for line in header:
            f.write(line + "\n")
        agg[["date", "start", "duration", "behavior", "decimal", "events width"]].to_csv(
            f, sep=";", index=False, header=False
        )


def prepare_ethogram_plot_data(
    df: pd.DataFrame,
    *,
    behavior_col: str = "predicted_behavior",
    ground_truth_col: str | None = None,
) -> pd.DataFrame:
    """Return a lightweight, time-ordered DataFrame for plotting.

    The function keeps only the necessary columns, converts the
    ``timestamp`` column to ``datetime`` and sorts the rows.  Preparing
    the data once allows the plotting utilities to operate on a compact
    structure without additional preprocessing.
    """

    if behavior_col not in df.columns:
        raise ValueError("DataFrame missing required behaviour column")

    cols = ["timestamp", behavior_col]
    if ground_truth_col and ground_truth_col in df.columns:
        cols.append(ground_truth_col)

    data = df[cols].copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values("timestamp").reset_index(drop=True)
    return data


def _render_hour_page(args: Tuple[pd.Timestamp, Dict[str, List], str, str, List[str]]) -> bytes:
    """Worker helper to render a single hour for ``plot_hourly_comparison``."""
    hour, grp_dict, gt_col, pred_col, categories = args
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    grp = pd.DataFrame(grp_dict)
    cat_to_color = {
        c: (np.array(BEHAVIOR_COLORS.get(c, plt.get_cmap("tab20")(i))) / 255.0)
        for i, c in enumerate(categories)
    }
    cmap = ListedColormap([cat_to_color[c] for c in categories])
    cat_to_idx = {c: i for i, c in enumerate(categories)}

    fig, axes = plt.subplots(1, 2, figsize=(10, 2), sharey=True)
    for ax, col, title in zip(
        axes,
        [gt_col, pred_col],
        ["Ground Truth", "Prediction"],
    ):
        codes = [cat_to_idx.get(b, 0) for b in grp[col]]
        ax.imshow([codes], aspect="auto", cmap=cmap, vmin=0, vmax=len(categories) - 1)
        ax.set_title(title, fontsize=8)
        ax.set_yticks([])
        ticks = np.linspace(0, len(codes) - 1, 7, dtype=int)
        ax.set_xticks(ticks)
        labels = [
            (grp["timestamp"].iloc[0] + pd.Timedelta(seconds=int(t))).strftime("%H:%M")
            for t in ticks
        ]
        ax.set_xticklabels(labels, rotation=45, fontsize=6)

    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(categories))]
    axes[-1].legend(handles, categories, bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=6)
    fig.suptitle(pd.to_datetime(hour).strftime("%Y-%m-%d %H:00"), fontsize=10)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _render_matrix_page(args: Tuple[np.ndarray, np.ndarray | None, List[str], int, int, int]) -> bytes:
    """Worker helper to render a single page for ``plot_ethogram_matrix``."""
    pred_page, gt_page, page_labels, rows_per_page, seconds_per_row, feature_duration = args
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if gt_page is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8.27, 11.69), sharey=True)
        mats = [gt_page, pred_page]
        titles = ["Ground Truth", "Prediction"]
    else:
        fig, axes = plt.subplots(1, 1, figsize=(8.27, 11.69))
        axes = [axes]
        mats = [pred_page]
        titles = ["Prediction"]

    for ax, mat, title in zip(axes, mats, titles):
        ax.imshow(
            mat,
            aspect="auto",
            interpolation="nearest",
            cmap=BEHAVIOR_CMAP,
            vmin=0,
            vmax=len(BEHAVIOR_COLORS),
        )
        for x in range(60, seconds_per_row, 60):
            ax.axvline(x / feature_duration - 0.5, color="black", linewidth=0.2)
        for y in range(1, mat.shape[0]):
            ax.axhline(y - 0.5, color="black", linewidth=0.2)
        ax.set_xlim(-0.5, mat.shape[1] - 0.5)

        ax.set_yticks(np.arange(mat.shape[0]) + 0.5)
        ax.set_yticklabels(page_labels, fontsize=6)
        offset = 2.5 * rows_per_page / (fig.get_figheight() * 25.4)
        for tick in ax.yaxis.get_major_ticks():
            tick.label1.set_verticalalignment("center")
            x, y = tick.label1.get_position()
            tick.label1.set_y(y + offset)
        ax.set_xticks([])
        ax.set_title(title, fontsize=8)

    handles = [Patch(facecolor=BEHAVIOR_CMAP(i + 1)) for i in range(len(BEHAVIOR_COLORS))]
    axes[-1].legend(
        handles,
        list(BEHAVIOR_COLORS.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=4,
        fontsize=6,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_hourly_comparison(
    df: pd.DataFrame,
    output_pdf: str,
    ground_truth_col: str = "behavior",
    pred_col: str = "predicted_behavior",
    *,
    num_workers: int | None = 1,
    progress: bool = True,
) -> None:
    """Save a side-by-side hourly comparison of ground truth vs predictions."""

    if ground_truth_col not in df.columns or pred_col not in df.columns:
        raise ValueError("DataFrame must contain ground truth and prediction columns")

    data = df.dropna(subset=["timestamp"]).copy()
    data["hour"] = data["timestamp"].dt.floor("h")
    categories = sorted(
        set(data[ground_truth_col].dropna()).union(set(data[pred_col].dropna()))
    )

    tasks = [
        (
            hour,
            grp[["timestamp", ground_truth_col, pred_col]].to_dict("list"),
            ground_truth_col,
            pred_col,
            categories,
        )
        for hour, grp in data.groupby("hour")
    ]

    results: list[bytes] = []
    if num_workers and num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as exe:
            iterator = exe.map(_render_hour_page, tasks)
            if progress:
                iterator = tqdm(iterator, total=len(tasks), desc="Hours")
            for page in iterator:
                results.append(page)
    else:
        iterator = tasks
        if progress:
            iterator = tqdm(iterator, total=len(tasks), desc="Hours")
        for t in iterator:
            results.append(_render_hour_page(t))

    merger = PdfMerger()
    for page in results:
        merger.append(io.BytesIO(page))
    merger.write(output_pdf)
    merger.close()


def plot_ethogram_matrix(
    df: pd.DataFrame,
    output_pdf: str,
    *,
    behavior_col: str = "predicted_behavior",
    ground_truth_col: str | None = None,
    seconds_per_row: int = 300,
    rows_per_page: int = 40,
    feature_duration: int = 4,
    num_workers: int | None = 1,
    progress: bool = True,
) -> None:
    """Visualise predictions as a matrix of 5-minute bars.

    If ``ground_truth_col`` is provided, the function will show two matrices
    side by side for comparison: ground truth on the left and predictions on the
    right.

    Parameters
    ----------
    df : DataFrame with ``timestamp`` and behavior columns.
    output_pdf : path where the PDF will be saved.
    behavior_col : column containing the behaviour labels.
    seconds_per_row : duration of each row in seconds (default 5 minutes).
    rows_per_page : how many rows to place on each A4 page.
    feature_duration : length in seconds of each prediction window. Controls the
        width of the blocks in the matrix.
    """

    if "timestamp" not in df.columns or behavior_col not in df.columns:
        raise ValueError("DataFrame must contain 'timestamp' and behaviour column")
    if ground_truth_col and ground_truth_col not in df.columns:
        raise ValueError("Ground truth column not found in DataFrame")
    if feature_duration <= 0:
        raise ValueError("feature_duration must be positive")

    data = df.dropna(subset=["timestamp"]).copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values("timestamp")
    data.set_index("timestamp", inplace=True)

    series_pred = data[behavior_col].resample("1s").first()
    series_gt = None
    if ground_truth_col:
        series_gt = data[ground_truth_col].resample("1s").first()
        start = min(series_pred.index.min(), series_gt.index.min()).floor("5min")
        end = max(series_pred.index.max(), series_gt.index.max()).ceil("5min")
    else:
        start = series_pred.index.min().floor("5min")
        end = series_pred.index.max().ceil("5min")

    full_index = pd.date_range(start, end - pd.Timedelta(seconds=1), freq="1s")
    series_pred = series_pred.reindex(full_index)
    if series_gt is not None:
        series_gt = series_gt.reindex(full_index)

    pred_blocks: list[list[int]] = []
    gt_blocks: list[list[int]] | None = [] if series_gt is not None else None
    labels: list[str] = []
    n_cols = int(np.ceil(seconds_per_row / feature_duration))
    t = start
    while t < end:
        seg_pred = series_pred[t : t + pd.Timedelta(seconds=seconds_per_row - 1)]
        seg_gt = (
            series_gt[t : t + pd.Timedelta(seconds=seconds_per_row - 1)]
            if series_gt is not None
            else None
        )

        empty = seg_pred.isna().all() and (
            seg_gt.isna().all() if seg_gt is not None else True
        )
        if empty and labels and labels[-1] == "":
            t += pd.Timedelta(seconds=seconds_per_row)
            continue

        row_pred: list[int] = []
        row_gt: list[int] = [] if seg_gt is not None else None
        for offset in range(0, seconds_per_row, feature_duration):
            block_start = t + pd.Timedelta(seconds=offset)
            block_end = block_start + pd.Timedelta(seconds=feature_duration - 1)
            block_pred = seg_pred[block_start:block_end]
            val_pred = block_pred.iloc[0] if not block_pred.empty else np.nan
            row_pred.append(
                BEHAVIOR_TO_IDX.get(val_pred, 0) if pd.notna(val_pred) else 0
            )
            if seg_gt is not None:
                block_gt = seg_gt[block_start:block_end]
                val_gt = block_gt.iloc[0] if not block_gt.empty else np.nan
                row_gt.append(
                    BEHAVIOR_TO_IDX.get(val_gt, 0) if pd.notna(val_gt) else 0
                )

        if empty:
            row_pred = [0] * n_cols
            if row_gt is not None:
                row_gt = [0] * n_cols

        pred_blocks.append(row_pred)
        if gt_blocks is not None and row_gt is not None:
            gt_blocks.append(row_gt)
        labels.append(
            f"{t.strftime('%H:%M')} - {(t + pd.Timedelta(seconds=seconds_per_row)).strftime('%H:%M')}"
            if not empty
            else ""
        )
        t += pd.Timedelta(seconds=seconds_per_row)

    pred_matrix = np.array(pred_blocks)
    gt_matrix = np.array(gt_blocks) if gt_blocks is not None else None

    total_rows = len(pred_matrix)
    tasks = []
    for start_row in range(0, total_rows, rows_per_page):
        pred_page = pred_matrix[start_row : start_row + rows_per_page]
        gt_page = (
            gt_matrix[start_row : start_row + rows_per_page]
            if gt_matrix is not None
            else None
        )
        page_labels = labels[start_row : start_row + len(pred_page)]

        missing = rows_per_page - pred_page.shape[0]
        if missing > 0:
            pred_page = np.pad(pred_page, ((0, missing), (0, 0)), constant_values=0)
            if gt_page is not None:
                gt_page = np.pad(gt_page, ((0, missing), (0, 0)), constant_values=0)
            page_labels += [""] * missing

        tasks.append(
            (
                pred_page,
                gt_page,
                page_labels,
                rows_per_page,
                seconds_per_row,
                feature_duration,
            )
        )

    results: list[bytes] = []
    if num_workers and num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as exe:
            iterator = exe.map(_render_matrix_page, tasks)
            if progress:
                iterator = tqdm(iterator, total=len(tasks), desc="Pages")
            for page in iterator:
                results.append(page)
    else:
        iterator = tasks
        if progress:
            iterator = tqdm(iterator, total=len(tasks), desc="Pages")
        for t in iterator:
            results.append(_render_matrix_page(t))

    merger = PdfMerger()
    for page in results:
        merger.append(io.BytesIO(page))
    merger.write(output_pdf)
    merger.close()
