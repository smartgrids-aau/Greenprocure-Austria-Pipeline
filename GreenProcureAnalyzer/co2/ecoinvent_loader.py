"""Ecoinvent Cumulative LCIA file loader.

Reads the official ecoinvent "Cumulative LCIA" xlsx (cut-off system model,
v3.8 specifically tested but layout has been stable across 3.x versions)
and exposes a tidy DataFrame for downstream matching:

    activity_name | reference_product | location | unit | gwp100_ipcc_2013

Column-name detection is fuzzy because ecoinvent's xlsx column headers
vary between minor versions and partial exports. The loader looks for:

  * Activity:    Activity Name / Activity UUID & Reference Product / ...
  * Reference:   Reference Product / Product
  * Location:    Geography / Location
  * Unit:        Unit / Reference Unit
  * GWP100:      a column whose header mentions "IPCC", "GWP", and "100"
                 (or "climate change" + "100"); we prefer "IPCC 2013" if
                 multiple matches exist, otherwise the first.

If none of the GWP columns are found, the loader raises with a list of
candidate columns so the user can re-export the xlsx with the right
LCIA method enabled.
"""
from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


def _find_column(df: pd.DataFrame, *patterns: str) -> str | None:
    """Return the first column whose header (case-insensitive, trimmed)
    matches ANY of the regex patterns."""
    for col in df.columns:
        s = str(col).strip().lower()
        for pat in patterns:
            if re.search(pat, s):
                return col
    return None


def _find_gwp_column(df: pd.DataFrame) -> str | None:
    """Find the GWP100 climate-change column.

    ecoinvent ships many impact categories; we want the one named like
    'IPCC 2013, climate change, GWP 100a' or 'climate change: IPCC 2021
    GWP100' or similar.
    """
    candidates: list[tuple[str, int]] = []
    for col in df.columns:
        s = str(col).strip().lower()
        score = 0
        if "gwp" in s or "global warming" in s or "climate change" in s:
            score += 1
        if "100" in s:
            score += 1
        if "ipcc" in s:
            score += 1
        if "co2" in s:
            score += 1
        if score >= 2:
            candidates.append((col, score))
    if not candidates:
        return None
    # Sort by score descending, then prefer IPCC 2013 by default
    candidates.sort(key=lambda x: (-x[1], "2013" not in str(x[0]).lower()))
    return candidates[0][0]


def load_ecoinvent_lcia(path: str | Path) -> pd.DataFrame:
    """Load the ecoinvent LCIA xlsx and return a tidy frame.

    Returned columns:
        activity_name      str
        reference_product  str
        location           str
        unit               str
        gwp100             float    -- kg CO2-eq per unit of activity
        source_method      str      -- e.g. 'ecoinvent_3.8/cutoff IPCC 2013 GWP100'
        ecoinvent_id       int      -- row index (lets us merge back later)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"ecoinvent LCIA file not found: {p}")

    sheets = pd.ExcelFile(p).sheet_names
    target_sheet = "LCIA" if "LCIA" in sheets else 0

    # Try simple single-row header first
    raw = pd.read_excel(p, sheet_name=target_sheet)

    # If activity column not found, the file has multi-row headers (ecoinvent
    # cumulative-LCIA exports have 4 meta rows before actual column names).
    # Detect the header row by scanning for the row that contains "Activity Name".
    if not _find_column(raw, r"activity[\s_-]*name", r"^activity$", r"^name$"):
        raw_nh = pd.read_excel(p, sheet_name=target_sheet, header=None)
        header_row_idx = None
        for idx in range(min(10, len(raw_nh))):
            if any("Activity Name" in str(v) for v in raw_nh.iloc[idx] if pd.notna(v)):
                header_row_idx = idx
                break
        if header_row_idx is not None:
            # The indicator row (e.g. "GWP 100a", "GWP 500a") sits one row above
            indicator_row = (
                raw_nh.iloc[header_row_idx - 1]
                if header_row_idx > 0
                else pd.Series([None] * raw_nh.shape[1])
            )
            raw = pd.read_excel(p, sheet_name=target_sheet, header=header_row_idx)
            # Rename ambiguous repeated column names using the indicator label
            # e.g. "kg CO2-Eq.2" + indicator "GWP 100a" → "kg CO2-Eq [GWP 100a]"
            new_cols = []
            for i, col in enumerate(raw.columns):
                col_s = str(col)
                ind = str(indicator_row.iloc[i]) if i < len(indicator_row) and pd.notna(indicator_row.iloc[i]) else ""
                if ind and ind != "nan" and ("Eq" in col_s or "SO2" in col_s or "CO2" in col_s):
                    col_s = f"{col_s.split('.')[0]} [{ind}]"
                new_cols.append(col_s)
            raw.columns = new_cols

    # Find columns by fuzzy match
    activity_col = _find_column(raw, r"activity[\s_-]*name", r"^activity$", r"^name$")
    refprod_col = _find_column(raw, r"^reference[\s_-]*product$", r"^product$", r"reference product")
    location_col = _find_column(raw, r"^geography$", r"^location$")
    unit_col = _find_column(raw, r"^unit$", r"^reference[\s_-]*unit$", r"reference.*unit", r"product.*unit")
    gwp_col = _find_gwp_column(raw)

    if not activity_col:
        raise ValueError(
            f"ecoinvent loader: could not find activity-name column in {p}. "
            f"Available columns: {list(raw.columns)[:30]}"
        )
    if not gwp_col:
        raise ValueError(
            f"ecoinvent loader: could not find a GWP100 / climate-change column in {p}. "
            f"Make sure the xlsx export includes IPCC 2013 GWP100 (or equivalent). "
            f"Available columns: {list(raw.columns)[:30]}"
        )

    out = pd.DataFrame({
        "activity_name": raw[activity_col].astype(str).str.strip(),
        "reference_product": raw[refprod_col].astype(str).str.strip() if refprod_col else "",
        "location": raw[location_col].astype(str).str.strip() if location_col else "",
        "unit": raw[unit_col].astype(str).str.strip() if unit_col else "",
        "gwp100": pd.to_numeric(raw[gwp_col], errors="coerce"),
    })
    out["source_method"] = f"ecoinvent_3.8/cutoff [{gwp_col}]"
    out = out.dropna(subset=["gwp100"]).reset_index(drop=True)
    out["ecoinvent_id"] = out.index
    return out


def activity_search_text(row: pd.Series) -> str:
    """Build the searchable text used for fuzzy matching.

    Uses only the reference_product (lowercased) — the physical product being
    bought — rather than the full 'activity | product | location' string.
    Shorter, more focused text gives better partial_ratio and token_set_ratio
    scores when matching against English CPV labels.
    """
    prod = str(row.get("reference_product", "") or "").strip()
    return prod.lower() if prod and prod != "nan" else str(row.get("activity_name", "") or "").strip().lower()
