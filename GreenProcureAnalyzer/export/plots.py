"""A focused set of plots for the ABC/XYZ analysis.

Per municipality:
  1. ABC Pareto curve (one figure per municipality)
  2. ABC class distribution (bar by class, value)
  3. XYZ CoV histogram
  4. ABC x XYZ heatmap (count of codes in each cell)
  5. Top-N A-class items: value timeline per XYZ period (one figure)
  6. CPV-division share-of-spend (one figure)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # noninteractive backend
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ..config import Config
from ..tableConfig import TableRunConfig
from ..pipeline import frame_keys as K
from ..pipeline.abc import _A_BOUNDARY, _B_BOUNDARY


def plot_all(rc: TableRunConfig, cfg: Config) -> None:
    out_dir = Path(rc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = rc.municipality_label + "_"

    abc = rc.frames.get(K.ABC)
    xyz = rc.frames.get(K.XYZ)
    abc_xyz = rc.frames.get(K.ABC_XYZ)
    items = rc.frames.get(K.PROCUREMENT_ITEMS)

    if abc is not None and not abc.empty:
        _plot_pareto(abc, out_dir / f"{prefix}ABC_Pareto.png")
        _plot_abc_class_distribution(abc, out_dir / f"{prefix}ABC_class_distribution.png")
        _plot_division_share(abc, out_dir / f"{prefix}CPV_division_share.png")

    if xyz is not None and not xyz.empty:
        _plot_cov_histogram(xyz, out_dir / f"{prefix}XYZ_CoV_histogram.png", cfg)

    if abc_xyz is not None and not abc_xyz.empty:
        _plot_abc_xyz_heatmap(abc_xyz, out_dir / f"{prefix}ABC_XYZ_heatmap.png")

    if items is not None and not items.empty and abc is not None and not abc.empty:
        _plot_top_a_timeline(items, abc, out_dir / f"{prefix}TopA_timeline.png", top_n=8)


def _plot_pareto(abc: pd.DataFrame, path: Path) -> None:
    df = abc.sort_values("total_value", ascending=False).reset_index(drop=True)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(range(len(df)), df["total_value"], color="#4C72B0", alpha=0.7)
    ax1.set_xlabel("CPV codes (sorted by value, descending)")
    ax1.set_ylabel("Total value")
    ax2 = ax1.twinx()
    ax2.plot(range(len(df)), df["cumulative_share"] * 100, color="#C44E52", linewidth=2)
    ax2.axhline(_A_BOUNDARY * 100, color="gray", linestyle="--", linewidth=0.8)
    ax2.axhline(_B_BOUNDARY * 100, color="gray", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Cumulative share (%)")
    ax2.set_ylim(0, 105)
    plt.title("ABC Pareto curve")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_abc_class_distribution(abc: pd.DataFrame, path: Path) -> None:
    grp = abc.groupby("ABC", as_index=False).agg(
        total_value=("total_value", "sum"),
        n_codes=("cpv_code", "nunique"),
    ).sort_values("ABC")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.barplot(data=grp, x="ABC", y="total_value", hue="ABC", legend=False, ax=axes[0])
    axes[0].set_title("Value by ABC class")
    sns.barplot(data=grp, x="ABC", y="n_codes", hue="ABC", legend=False, ax=axes[1])
    axes[1].set_title("# CPV codes by ABC class")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_division_share(abc: pd.DataFrame, path: Path) -> None:
    grp = abc.groupby("cpv_division", as_index=False).agg(
        total_value=("total_value", "sum"),
    ).sort_values("total_value", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=grp, x="cpv_division", y="total_value", hue="cpv_division", legend=False, ax=ax)
    ax.set_title("Spend share by CPV division (top 15)")
    ax.set_xlabel("CPV division")
    ax.set_ylabel("Total value")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_cov_histogram(xyz: pd.DataFrame, path: Path, cfg: Config) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    valid = xyz["cov_value"].dropna()
    if cfg.xyz_method == "relative_cov":
        max_cov = float(valid.max()) if not valid.empty else 0.0
        cov_x = cfg.xyz_relative_cov_x * max_cov
        cov_y = cfg.xyz_relative_cov_y * max_cov
    else:
        cov_x = cfg.xyz_cov_x_threshold
        cov_y = cfg.xyz_cov_y_threshold
    # Clip wide enough that both boundary lines stay on-screen regardless
    # of method (relative_cov's boundaries scale with the dataset's own
    # max CoV, so a fixed clip of 3.0 could hide them).
    clip_upper = max(3.0, cov_y * 1.2)
    if not valid.empty:
        sns.histplot(valid.clip(upper=clip_upper), bins=30, ax=ax, color="#4C72B0")
    ax.axvline(cov_x, color="gray", linestyle="--", linewidth=0.8, label="X/Y boundary")
    ax.axvline(cov_y, color="gray", linestyle="--", linewidth=0.8, label="Y/Z boundary")
    ax.set_xlabel(f"Coefficient of variation (CoV, clipped at {clip_upper:.1f})")
    ax.set_ylabel("# CPV codes")
    ax.set_title("XYZ CoV distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_abc_xyz_heatmap(abc_xyz: pd.DataFrame, path: Path) -> None:
    counts = abc_xyz.groupby(["ABC", "XYZ"]).size().unstack(fill_value=0)
    # Ensure all 9 cells exist
    for r in "ABC":
        if r not in counts.index:
            counts.loc[r] = 0
    for c in "XYZ":
        if c not in counts.columns:
            counts[c] = 0
    counts = counts.loc[list("ABC"), list("XYZ")]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(counts, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title("ABC x XYZ — # CPV codes per cell")
    ax.set_xlabel("XYZ")
    ax.set_ylabel("ABC")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_top_a_timeline(items: pd.DataFrame, abc: pd.DataFrame, path: Path, top_n: int = 8) -> None:
    a_codes = (abc[abc["ABC"] == "A"]
               .sort_values("total_value", ascending=False)
               .head(top_n)["cpv_code"].tolist())
    if not a_codes:
        return
    sub = items[items["cpv_code"].isin(a_codes)].copy()
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    for code, grp in sub.groupby("cpv_code"):
        label = code
        # Use the first non-empty label if available
        lab_series = grp["cpv_label"].dropna()
        if not lab_series.empty:
            label = f"{code} — {lab_series.iloc[0][:40]}"
        ax.plot(grp["period"], grp["total_value"], marker="o", linewidth=1.2, label=label)
    ax.set_title(f"Top-{len(a_codes)} A-class CPV codes — value over time")
    ax.set_xlabel("Period")
    ax.set_ylabel("Value")
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
