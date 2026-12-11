"""ABC analysis on the long-format procurement_items frame.

Cumulative-value method with class boundaries derived from a
geometric-progression constraint, following the paper's own extension of
Pareto (1897) / Juran (1954): classes must exhaust the total (A+B+C=1) and
form a geometric progression (A/B = B/C), so each class is the same
multiple smaller than the one before it. Solving C = B^2/A together with
A+B+C=1 gives, for the free choice A=0.5:

    A = 0.500000  (the vital few)
    B = 0.309017  (= 0.5 * (sqrt(5)-1)/2, the golden-ratio conjugate)
    C = 0.190983  (= 1 - A - B)

Class boundaries are cumulative: A = [0, 0.5), B = [0.5, 0.809017),
C = [0.809017, 1].
"""
from __future__ import annotations

import math

import pandas as pd

# A is the paper's free choice; B and C follow from A/B = B/C and A+B+C=1,
# i.e. B^2 + A*B - A*(1-A) = 0 solved for the positive root.
_A_SHARE = 0.5
_B_SHARE = (-_A_SHARE + math.sqrt(_A_SHARE**2 + 4 * _A_SHARE * (1 - _A_SHARE))) / 2
_C_SHARE = 1 - _A_SHARE - _B_SHARE

_A_BOUNDARY = _A_SHARE
_B_BOUNDARY = _A_SHARE + _B_SHARE


def _segment(entry_cumulative_pct: float) -> str:
    """Classify a code by the cumulative share *at its entry point* — i.e.
    the running cumulative BEFORE this code is added. This is the standard
    Pareto convention: a code that straddles a boundary is assigned to the
    lower (more important) band, so the single largest contributor is always
    A even when it alone exceeds the A boundary of the total.
    """
    if entry_cumulative_pct < _A_BOUNDARY:
        return "A"
    if entry_cumulative_pct < _B_BOUNDARY:
        return "B"
    return "C"


def abc_by_value(procurement_items: pd.DataFrame) -> pd.DataFrame:
    """Return one row per cpv_code with annual value, share, cumulative
    share, and the ABC class.

    Input is the procurement_items long-format frame.
    """
    if procurement_items.empty:
        return pd.DataFrame(columns=[
            "cpv_division", "cpv_code", "cpv_label",
            "total_value", "line_count",
            "value_share", "cumulative_share", "ABC",
        ])

    per_code = (
        procurement_items
        .groupby(["cpv_division", "cpv_code", "cpv_label"], dropna=False, as_index=False)
        .agg(total_value=("total_value", "sum"),
             line_count=("line_count", "sum"))
        # Ties (equal spend) are ordered by cpv_code, with a stable sort, so the
        # order and the cumulative shares do not depend on the platform.
        .sort_values(["total_value", "cpv_code"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )

    total = per_code["total_value"].sum()
    if total <= 0:
        per_code["value_share"] = 0.0
        per_code["cumulative_share"] = 0.0
        per_code["ABC"] = "C"
        return per_code

    per_code["value_share"] = per_code["total_value"] / total
    per_code["cumulative_share"] = per_code["value_share"].cumsum()
    entry_cum = per_code["cumulative_share"] - per_code["value_share"]
    per_code["ABC"] = entry_cum.map(_segment)
    return per_code


def abc_by_co2(procurement_items: pd.DataFrame) -> pd.DataFrame:
    """ABC ranked by total CO2 estimate (kg CO2-eq) across all periods.

    Only CPV codes with at least one non-null co2_estimate contribute.
    Returns the same schema as abc_by_value but with co2 columns instead of
    value columns, plus a `co2_coverage_eur` column showing what share of
    total spend is covered by CO2 estimates.
    """
    if "co2_estimate" not in procurement_items.columns:
        return pd.DataFrame(columns=[
            "cpv_division", "cpv_code", "cpv_label",
            "total_co2_kg", "line_count",
            "co2_share", "cumulative_co2_share", "ABC_CO2",
        ])

    per_code = (
        procurement_items
        .groupby(["cpv_division", "cpv_code", "cpv_label"], dropna=False, as_index=False)
        .agg(
            total_co2_kg=("co2_estimate", "sum"),
            total_value=("total_value", "sum"),
            line_count=("line_count", "sum"),
        )
    )

    # Keep only codes with a CO2 estimate
    has_co2 = per_code["total_co2_kg"].notna() & (per_code["total_co2_kg"] > 0)
    per_code = per_code[has_co2].copy()

    if per_code.empty:
        return per_code.assign(co2_share=0.0, cumulative_co2_share=0.0, ABC_CO2="C")

    per_code = per_code.sort_values(["total_co2_kg", "cpv_code"], ascending=[False, True],
                                    kind="mergesort").reset_index(drop=True)
    total_co2 = per_code["total_co2_kg"].sum()
    total_val_covered = per_code["total_value"].sum()
    total_val_all = procurement_items["total_value"].sum()

    per_code["co2_share"] = per_code["total_co2_kg"] / total_co2
    per_code["cumulative_co2_share"] = per_code["co2_share"].cumsum()
    entry_cum = per_code["cumulative_co2_share"] - per_code["co2_share"]
    per_code["ABC_CO2"] = entry_cum.map(_segment)
    per_code["co2_coverage_eur_pct"] = (
        round(100.0 * total_val_covered / total_val_all, 1) if total_val_all > 0 else 0.0
    )
    return per_code[[
        "cpv_division", "cpv_code", "cpv_label",
        "total_co2_kg", "co2_share", "cumulative_co2_share", "ABC_CO2",
        "total_value", "line_count", "co2_coverage_eur_pct",
    ]]
