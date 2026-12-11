"""Build the canonical `procurement_items` long-format frame.

One row per (municipality, period, cpv_code), with `total_value`,
`line_count`, an optional `quantity_g`, and `sample_raw_texts` that lists
the original item descriptions that were aggregated into this row.

Feeds both ABC and XYZ.
"""
from __future__ import annotations

import pandas as pd

from .cpv.codebook import cpv_division


def _join_unique(s: pd.Series, max_items: int = 10) -> str:
    seen: list[str] = []
    for v in s:
        sv = str(v).strip() if pd.notna(v) else ""
        if sv and sv not in seen:
            seen.append(sv)
        if len(seen) >= max_items:
            break
    return " | ".join(seen)


def build_procurement_items(
    df_with_cpv: pd.DataFrame,
    *,
    cost_col: str,
    date_col: str,
    date_format: str,
    period: str = "M",       # "M" month, "Q" quarter or "Y" year
    municipality: str = "",
    raw_text_col: str = "",  # original pre-normalization text column (e.g. "raw_text")
    quantity_col: str = "",  # optional raw column with physical quantity in grams
) -> pd.DataFrame:
    """Aggregate transaction-level data into one row per (period, cpv_code).

    Items without a CPV code are kept under "UNCLASSIFIED" (one label per
    product term) and services under "SERVICE", so no spend disappears.

    Warning: rows with a non-positive cost or an unparseable date are
    dropped here.
    """
    df = df_with_cpv.copy()

    df[date_col] = pd.to_datetime(df[date_col], format=date_format, errors="coerce")
    df = df.dropna(subset=[date_col])

    # Drop negative or zero costs (refunds, corrections)
    df[cost_col] = pd.to_numeric(df[cost_col], errors="coerce").fillna(0)
    df = df[df[cost_col] > 0]

    df["period"] = df[date_col].dt.to_period(period).dt.to_timestamp()

    # Map decision to a grouping code so services/unclassified stay visible
    def _effective_code(row: pd.Series) -> str:
        decision = str(row.get("decision", "")).upper()
        raw = row.get("cpv_code", "")
        # A missing code arrives as NaN; treat NaN, "nan" and "" as unclassified.
        code = "" if (raw is None or (isinstance(raw, float) and pd.isna(raw))) else str(raw).strip()
        if code.lower() == "nan":
            code = ""
        if decision == "SERVICE":
            return "SERVICE"
        return code if code else "UNCLASSIFIED"

    df["cpv_code"] = df.apply(_effective_code, axis=1)
    df["cpv_label"] = df["cpv_label"].fillna("").astype(str)

    # One UNCLASSIFIED row per product term, so what was missed stays visible.
    term_col = ("product_norm" if "product_norm" in df.columns
                else raw_text_col if (raw_text_col and raw_text_col in df.columns)
                else None)
    if term_col:
        unk = df["cpv_code"] == "UNCLASSIFIED"
        df.loc[unk, "cpv_label"] = (
            "UNCLASSIFIED: " + df.loc[unk, term_col].astype(str)
        )

    df["cpv_division"] = df["cpv_code"].map(
        lambda c: cpv_division(c) if c not in ("UNCLASSIFIED", "SERVICE") else c
    )

    # line_count counts invoice lines, not split rows.
    agg_spec: dict = {
        "total_value": (cost_col, "sum"),
    }
    if "split_parent" in df.columns:
        agg_spec["line_count"] = ("split_parent", "nunique")
    else:
        agg_spec["line_count"] = (cost_col, "size")
    raw_col_present = raw_text_col and raw_text_col in df.columns
    if raw_col_present:
        agg_spec["sample_raw_texts"] = (raw_text_col, _join_unique)

    # min_count=1 keeps a group with no recorded quantity NaN, not 0.
    qty_present = bool(quantity_col) and quantity_col in df.columns
    if qty_present:
        df["_quantity_g"] = pd.to_numeric(df[quantity_col], errors="coerce")
        agg_spec["quantity_g"] = ("_quantity_g", lambda s: s.sum(min_count=1))
        # Spend of rows without a weight, so the CO2 step can estimate it from
        # spend even when other rows of the same group carry a weight.
        df["_value_no_weight"] = df[cost_col].where(~(df["_quantity_g"] > 0), 0.0)
        agg_spec["value_no_weight"] = ("_value_no_weight", "sum")

    grouped = (
        df.groupby(["cpv_code", "cpv_label", "cpv_division", "period"], dropna=False, as_index=False)
          .agg(**agg_spec)
    )
    grouped["municipality"] = municipality

    cols = ["municipality", "period", "cpv_division", "cpv_code", "cpv_label"]
    if raw_col_present:
        cols.append("sample_raw_texts")
    cols += ["total_value", "line_count"]
    if qty_present:
        cols += ["quantity_g", "value_no_weight"]

    return grouped[cols].sort_values(["cpv_division", "cpv_code", "period"]).reset_index(drop=True)
