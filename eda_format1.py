from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns


CLEAN_DIR = Path("data/data_format1_clean")
FIG_DIR = CLEAN_DIR / "figs_eda"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def save_figure(fig: plt.Figure, name: str) -> None:
    """Save figures in both PNG and PDF (paper-grade)."""
    png = FIG_DIR / f"{name}.png"
    pdf = FIG_DIR / f"{name}.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    fig.savefig(pdf, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    print(f"[OK] saved: {png} and {pdf}")

def _best_startangle(values: np.ndarray, avoid_deg: float = 90.0, step: int = 2) -> float:
    """
    Choose a startangle to reduce overlap between outer labels and the bottom title area.
    We avoid putting slice mid-angles near 'avoid_deg' direction (default: top=90°).
    """
    v = np.asarray(values, dtype=float)
    total = float(v.sum())
    if total <= 0:
        return 90.0

    spans = 360.0 * (v / total)                 # each slice span in degrees
    cum_before = np.cumsum(np.r_[0.0, spans[:-1]])

    def circ_dist(a: float, b: float) -> float:
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)

    best_angle = 90.0
    best_score = -1.0

    for start in range(0, 360, step):
        # clockwise pie mid-angles
        mids = (start - (cum_before + spans / 2.0)) % 360.0
        score = min(circ_dist(m, avoid_deg) for m in mids)  # maximize minimum distance
        if score > best_score:
            best_score = score
            best_angle = float(start)

    return best_angle

# -----------------------------
# Global plot style (consistent & paper-like)
# -----------------------------
# ---- Font size controls (paper-like) ----
TITLE_FS = 16
LABEL_FS = 13
TICK_FS = 12
ANNO_FS = 12
PIE_TEXT_FS = 13

def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": LABEL_FS,
            "axes.titlesize": TITLE_FS,
            "axes.labelsize": LABEL_FS,
            "xtick.labelsize": TICK_FS,
            "ytick.labelsize": TICK_FS,
            "legend.fontsize": TICK_FS,
            "axes.titlepad": 10,
            "axes.labelpad": 8,
            "grid.alpha": 0.25,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.8,
        }
    )

def _bottom_title(ax: plt.Axes, title: str, y: float = -0.18, fontsize: int = TITLE_FS) -> None:
    """Place title under the plot."""
    ax.set_title("")  # ensure no top title
    ax.text(
        0.5, y, title,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=fontsize, color="#222222"
    )


def _add_bar_pct_labels(ax: plt.Axes, values: np.ndarray, total: float, fmt: str = "{:.1f}%") -> None:
    for i, v in enumerate(values):
        pct = 100.0 * (v / total) if total else 0.0
        ax.text(i, v, fmt.format(pct), ha="center", va="bottom", fontsize=ANNO_FS)


def _pie_with_legend(
    ax: plt.Axes,
    labels: list[str],
    values: np.ndarray,
    title: str,
    colors: list,
    explode: list[float] | None = None,
) -> None:
    total = float(np.sum(values))
    if total <= 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_axis_off()
        return

    pct_threshold = 1.0

    def autopct(pct: float) -> str:
        return f"{pct:.1f}%" if pct >= pct_threshold else ""

    startangle = _best_startangle(values, avoid_deg=90.0, step=2)

    ax.pie(
        values,
        labels=labels,
        colors=colors[: len(values)],
        explode=explode,
        startangle=startangle,
        counterclock=False,
        autopct=autopct,
        shadow=True,
        labeldistance=1.16,
        pctdistance=0.62,
        wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        textprops={"color": "#222222", "fontsize": PIE_TEXT_FS},
    )
    # Title removed
    ax.axis("equal")


def _explode_one(labels: list[str], target: str, n: int, amount: float = 0.08) -> list[float]:
    """Explode exactly one slice by label (fallback: none)."""
    explode = [0.0] * n
    if target in labels:
        explode[labels.index(target)] = amount
    return explode


# -----------------------------
# Loaders
# -----------------------------
def load_user_info() -> pd.DataFrame:
    p = CLEAN_DIR / "user_info.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing cleaned file: {p}")
    return pd.read_csv(p)


def load_train() -> pd.DataFrame:
    p = CLEAN_DIR / "train_format1.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing cleaned file: {p}")
    return pd.read_csv(p, usecols=["user_id", "merchant_id", "label"])


def compute_action_type_distribution(user_log_path: Path, chunksize: int = 2_000_000) -> pd.Series:
    """
    Read user_log.csv in chunks to avoid memory issues; return counts by action_type.
    """
    if not user_log_path.exists():
        raise FileNotFoundError(f"Missing cleaned file: {user_log_path}")

    counts = pd.Series(dtype="int64")
    for chunk in pd.read_csv(user_log_path, usecols=["action_type"], dtype={"action_type": "int8"}, chunksize=chunksize):
        vc = chunk["action_type"].value_counts()
        counts = counts.add(vc, fill_value=0).astype("int64")
    counts = counts.sort_index()
    return counts


# -----------------------------
# Plotters
# -----------------------------
def plot_age_distribution(user_info: pd.DataFrame) -> plt.Figure:
    # Typical format1: age_range in {1..8}, unknown=-1
    age_map = {
        -1: "Unknown",
        1: "0-17",
        2: "18-24",
        3: "25-29",
        4: "30-34",
        5: "35-39",
        6: "40-49",
        7: "50+",
        8: "50+ (alt)",
    }

    s = user_info["age_range"].astype("int16")
    labels = s.map(age_map).fillna("Other")
    order = ["Unknown", "0-17", "18-24", "25-29", "30-34", "35-39", "40-49", "50+", "50+ (alt)", "Other"]
    vc = labels.value_counts().reindex([x for x in order if x in labels.unique()], fill_value=0)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    color = sns.color_palette("deep")[0]
    ax.bar(vc.index, vc.values, color=color, edgecolor="white", linewidth=0.8)

    # Title removed
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Number of Users")
    ax.tick_params(axis="x", rotation=25)
    _add_bar_pct_labels(ax, vc.values, vc.values.sum())
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    return fig


def plot_gender_ratio(user_info: pd.DataFrame) -> plt.Figure:
    gender_map = {0: "Female", 1: "Male", 2: "Unknown"}
    g = user_info["gender"].astype("int8").map(gender_map).fillna("Other")
    order = ["Female", "Male", "Unknown", "Other"]
    vc = g.value_counts().reindex([x for x in order if x in g.unique()], fill_value=0)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    labels = list(vc.index)
    values = vc.values.astype(float)

    # pastel-like colors (close to reference vibe)
    colors = ["#F28E8E", "#8EC7FF", "#9BE7A2", "#FFD27F"]

    _pie_with_legend(
        ax=ax,
        labels=labels,
        values=values,
        title="User Gender Ratio",
        colors=colors,
        explode=_explode_one(labels, target="Male", n=len(labels), amount=0.08),
    )
    fig.tight_layout()
    return fig


def plot_action_type_ratio(action_counts: pd.Series) -> plt.Figure:
    action_map = {0: "Click", 1: "Add-to-Cart", 2: "Purchase", 3: "Favorite"}
    idx = list(action_map.keys())
    vc = action_counts.reindex(idx, fill_value=0)
    labels = [action_map[i] for i in idx]
    values = vc.values.astype(float)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    colors = ["#8EC7FF", "#FFD27F", "#F28E8E", "#9BE7A2"]

    _pie_with_legend(
        ax=ax,
        labels=labels,
        values=values,
        title="User Log Action Type Ratio",
        colors=colors,
        explode=_explode_one(labels, target="Purchase", n=len(labels), amount=0.08),
    )
    fig.tight_layout()
    return fig


def plot_train_label_ratio(train: pd.DataFrame) -> plt.Figure:
    vc = train["label"].value_counts().reindex([0, 1], fill_value=0)
    labels = ["Negative (0)", "Positive (1)"]
    values = np.array([vc.loc[0], vc.loc[1]], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    colors = ["#8EC7FF", "#F28E8E"]

    _pie_with_legend(
        ax=ax,
        labels=labels,
        values=values,
        title="Train Set Label Distribution",
        colors=colors,
        explode=_explode_one(labels, target="Positive (1)", n=len(labels), amount=0.10),
    )
    fig.tight_layout()
    return fig


def plot_summary_2x2(user_info: pd.DataFrame, action_counts: pd.Series, train: pd.DataFrame) -> plt.Figure:
    # Age (bar)
    age_map = {-1: "Unknown", 1: "0-17", 2: "18-24", 3: "25-29", 4: "30-34", 5: "35-39", 6: "40-49", 7: "50+", 8: "50+ (alt)"}
    age_labels = user_info["age_range"].astype("int16").map(age_map).fillna("Other")
    age_order = ["Unknown", "0-17", "18-24", "25-29", "30-34", "35-39", "40-49", "50+", "50+ (alt)", "Other"]
    age_vc = age_labels.value_counts().reindex([x for x in age_order if x in age_labels.unique()], fill_value=0)

    # Gender (pie)
    gender_map = {0: "Female", 1: "Male", 2: "Unknown"}
    gender_labels = user_info["gender"].astype("int8").map(gender_map).fillna("Other")
    gender_order = ["Female", "Male", "Unknown", "Other"]
    gender_vc = gender_labels.value_counts().reindex([x for x in gender_order if x in gender_labels.unique()], fill_value=0)

    # Action (pie)
    action_map = {0: "Click", 1: "Add-to-Cart", 2: "Purchase", 3: "Favorite"}
    action_vc = action_counts.reindex(list(action_map.keys()), fill_value=0)
    action_labels_list = [action_map[i] for i in action_vc.index]

    # Label (pie)
    label_vc = train["label"].value_counts().reindex([0, 1], fill_value=0)
    label_labels = ["Negative (0)", "Positive (1)"]
    label_values = np.array([label_vc.loc[0], label_vc.loc[1]], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4))

    # (1) Age bar
    ax = axes[0, 0]
    ax.bar(age_vc.index, age_vc.values, color=sns.color_palette("deep")[0], edgecolor="white", linewidth=0.8)
    # Title removed
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Users")
    ax.tick_params(axis="x", rotation=25)
    _add_bar_pct_labels(ax, age_vc.values, age_vc.values.sum())
    sns.despine(ax=ax)

    # (2) Gender pie (title parameter is ignored inside _pie_with_legend now)
    ax = axes[0, 1]
    gender_labels_list = list(gender_vc.index)
    _pie_with_legend(
        ax=ax,
        labels=gender_labels_list,
        values=gender_vc.values.astype(float),
        title="",
        colors=["#F28E8E", "#8EC7FF", "#9BE7A2", "#FFD27F"],
        explode=_explode_one(gender_labels_list, target="Male", n=len(gender_labels_list), amount=0.08),
    )

    # (3) Action pie
    ax = axes[1, 0]
    _pie_with_legend(
        ax=ax,
        labels=action_labels_list,
        values=action_vc.values.astype(float),
        title="",
        colors=["#8EC7FF", "#FFD27F", "#F28E8E", "#9BE7A2"],
        explode=_explode_one(action_labels_list, target="Purchase", n=len(action_labels_list), amount=0.08),
    )

    # (4) Label pie
    ax = axes[1, 1]
    _pie_with_legend(
        ax=ax,
        labels=label_labels,
        values=label_values,
        title="",
        colors=["#8EC7FF", "#F28E8E"],
        explode=_explode_one(label_labels, target="Positive (1)", n=len(label_labels), amount=0.10),
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.06)
    return fig


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    set_plot_style()

    user_info = load_user_info()
    train = load_train()
    action_counts = compute_action_type_distribution(CLEAN_DIR / "user_log.csv", chunksize=2_000_000)

    print("=== EDA Summary (Format1 Clean) ===")
    print(f"user_info shape: {user_info.shape}")
    print(f"train shape:     {train.shape}")
    print(f"user_log actions (total): {int(action_counts.sum()):,}")
    print("train label counts:", train["label"].value_counts().to_dict())
    print("action counts:", action_counts.to_dict())

    fig1 = plot_age_distribution(user_info)
    save_figure(fig1, "eda_user_age_distribution")
    plt.close(fig1)

    fig2 = plot_gender_ratio(user_info)
    save_figure(fig2, "eda_user_gender_ratio_pie")
    plt.close(fig2)

    fig3 = plot_action_type_ratio(action_counts)
    save_figure(fig3, "eda_userlog_action_type_ratio_pie")
    plt.close(fig3)

    fig4 = plot_train_label_ratio(train)
    save_figure(fig4, "eda_train_label_distribution_pie")
    plt.close(fig4)

    fig5 = plot_summary_2x2(user_info, action_counts, train)
    save_figure(fig5, "eda_summary_2x2")
    plt.close(fig5)


if __name__ == "__main__":
    main()