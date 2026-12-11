"""XYZ analysis on the long-format procurement_items frame.

Five methods are supported (Config.xyz_method):

  "relative_cov"    -- CoV of spend per period, thresholded relative to the
                       *dataset's own* maximum CoV — the manuscript's
                       derivation, and the default.
                         X: CoV <= 0.5 * max(CoV)
                         Y: 0.5 * max(CoV) < CoV <= 0.8 * max(CoV)
                         Z: CoV >  0.8 * max(CoV)
  "hybrid"          -- presence ratio (primary) + transaction-count CoV (secondary).
                       Robust to price volatility, directly measures
                       procurement regularity (Bacchetti & Saccani 2012).
                         X: presence >= x_threshold AND txn_cov <= cov_x_threshold
                         Z: presence <  y_threshold
                         Y: everything else
  "presence_ratio"  -- fraction of periods the item is purchased at all.
                         X: presence >= x_threshold
                         Z: presence <  y_threshold
                         Y: between
  "transaction_cov" -- CoV of transaction count per period, fixed absolute
                       thresholds.
                         X: CoV <= cov_x_threshold
                         Y: CoV <= cov_y_threshold
                         Z: CoV >  cov_y_threshold
  "spend_cov"       -- CoV of spend per period, fixed absolute thresholds
                       (cov_x=0.50, cov_y=1.00). Same CoV basis as
                       "relative_cov" but without the dataset-relative
                       rescaling.

Every CoV uses the sample standard deviation (ddof=1, SD_DDOF) over all periods,
periods without spend counted as 0, as in P1. Until 2026-12-10 it was ddof=0.

Default thresholds for the non-relative methods (all configurable in Config):
  presence_x = 0.66, presence_y = 0.33
  cov_x      = 0.50, cov_y      = 1.00
"""
from __future__ import annotations

import pandas as pd

# Degrees of freedom of the standard deviation behind every CoV in this module: 1 = sample SD (as in P1).
SD_DDOF = 1


def xyz_analysis(
    procurement_items: pd.DataFrame,
    *,
    method: str = "relative_cov",
    presence_x: float = 0.66,
    presence_y: float = 0.33,
    cov_x: float = 0.50,
    cov_y: float = 1.00,
    relative_cov_x: float = 0.5,
    relative_cov_y: float = 0.8,
) -> pd.DataFrame:
    """Classify CPV codes by procurement regularity.

    `relative_cov_x`/`relative_cov_y` only apply to method="relative_cov":
    they're multipliers against this dataset's own maximum spend-CoV
    (`cov_value`), not absolute thresholds — see module docstring.

    Returns one row per cpv_code with diagnostic columns and the XYZ class.
    """
    if procurement_items.empty:
        return pd.DataFrame(columns=[
            "cpv_division", "cpv_code", "cpv_label",
            "n_periods", "n_periods_active", "presence_ratio",
            "mean_txn_count", "std_txn_count", "cov_txn_count",
            "mean_value", "std_value", "cov_value", "XYZ",
        ])

    all_periods = sorted(procurement_items["period"].dropna().unique())
    n_periods = len(all_periods)
    if n_periods == 0:
        return pd.DataFrame()

    code_meta = (
        procurement_items[["cpv_division", "cpv_code", "cpv_label"]]
        .drop_duplicates(subset=["cpv_code"])
    )

    # Pivot spend and transaction count
    wide_val = (
        procurement_items
        .pivot_table(index="cpv_code", columns="period",
                     values="total_value", aggfunc="sum", fill_value=0.0)
        .reindex(columns=all_periods, fill_value=0.0)
    )
    wide_txn = (
        procurement_items
        .pivot_table(index="cpv_code", columns="period",
                     values="line_count", aggfunc="sum", fill_value=0)
        .reindex(columns=all_periods, fill_value=0)
    )

    n_active = (wide_val > 0).sum(axis=1)
    presence = n_active / n_periods

    # Sample standard deviation (ddof=1) over all periods, zero periods included, as in P1
    # (Wil 2026-12-10, claim sheet section 7). Thresholds are unchanged.
    mean_val = wide_val.mean(axis=1)
    std_val  = wide_val.std(axis=1, ddof=SD_DDOF)
    cov_val  = (std_val / mean_val).where(mean_val > 0, other=pd.NA)

    mean_txn = wide_txn.mean(axis=1)
    std_txn  = wide_txn.std(axis=1, ddof=SD_DDOF)
    cov_txn  = (std_txn / mean_txn).where(mean_txn > 0, other=pd.NA)

    out = pd.DataFrame({
        "cpv_code":          wide_val.index,
        "n_periods":         n_periods,
        "n_periods_active":  n_active.values,
        "presence_ratio":    presence.values,
        "mean_txn_count":    mean_txn.values,
        "std_txn_count":     std_txn.values,
        "cov_txn_count":     pd.to_numeric(cov_txn.values, errors="coerce"),
        "mean_value":        mean_val.values,
        "std_value":         std_val.values,
        "cov_value":         pd.to_numeric(cov_val.values, errors="coerce"),
    })

    effective_method = method
    effective_cov_x = cov_x
    effective_cov_y = cov_y
    if method == "relative_cov":
        max_cov = out["cov_value"].max(skipna=True)
        max_cov = float(max_cov) if pd.notna(max_cov) else 0.0
        effective_cov_x = relative_cov_x * max_cov
        effective_cov_y = relative_cov_y * max_cov
        # Classification logic is identical to spend_cov once the absolute
        # thresholds are resolved relative to this dataset's own max CoV.
        effective_method = "spend_cov"

    out["XYZ"] = out.apply(
        lambda r: _classify(r, effective_method, presence_x, presence_y, effective_cov_x, effective_cov_y),
        axis=1,
    )

    out = out.merge(code_meta, on="cpv_code", how="left")
    cols = [
        "cpv_division", "cpv_code", "cpv_label",
        "n_periods", "n_periods_active", "presence_ratio",
        "mean_txn_count", "std_txn_count", "cov_txn_count",
        "mean_value", "std_value", "cov_value", "XYZ",
    ]
    return out[cols].sort_values(["cpv_division", "cpv_code"]).reset_index(drop=True)


def _classify(
    row: pd.Series,
    method: str,
    presence_x: float,
    presence_y: float,
    cov_x: float,
    cov_y: float,
) -> str:
    pres = float(row["presence_ratio"]) if pd.notna(row["presence_ratio"]) else 0.0
    cov_t = float(row["cov_txn_count"]) if pd.notna(row["cov_txn_count"]) else float("inf")
    cov_s = float(row["cov_value"]) if pd.notna(row["cov_value"]) else float("inf")

    if method == "hybrid":
        if pres >= presence_x and cov_t <= cov_x:
            return "X"
        if pres < presence_y:
            return "Z"
        return "Y"
    if method == "presence_ratio":
        if pres >= presence_x:
            return "X"
        if pres < presence_y:
            return "Z"
        return "Y"
    if method == "transaction_cov":
        if cov_t <= cov_x:
            return "X"
        if cov_t <= cov_y:
            return "Y"
        return "Z"
    # spend_cov
    if cov_s <= cov_x:
        return "X"
    if cov_s <= cov_y:
        return "Y"
    return "Z"
