"""Restrict transactions to the year window [Config.min_year, Config.max_year].

The year column may hold integer or float years, or Excel serial dates; values
above 3000 are treated as serial dates and converted.
"""
from __future__ import annotations

import pandas as pd

from ..config import Config
from ..tableConfig import TableRunConfig


def _coerce_year(value) -> float:
    """Coerce a year-column cell to a Gregorian year (float).

    Values above 3000 are Excel serial dates (days since 1899-12-30).
    """
    if value is None or pd.isna(value):
        return float("nan")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if v > 3000:
        # Looks like an Excel serial date; convert
        ts = pd.to_datetime(v, unit="D", origin="1899-12-30", errors="coerce")
        if pd.isna(ts):
            return float("nan")
        return float(ts.year)
    return v


def filter_time(rc: TableRunConfig, df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Return `df` restricted to rows whose year column is in
    [cfg.min_year, cfg.max_year]."""
    year_col = rc.year_col
    if not year_col or year_col not in df.columns:
        print(f"  [time_filter] no year column for {rc.table_name}, skipping")
        return df

    n_before = len(df)
    coerced = df[year_col].map(_coerce_year)
    mask = coerced.between(cfg.min_year, cfg.max_year, inclusive="both")
    out = df.loc[mask].copy()
    n_after = len(out)
    n_dropped = n_before - n_after
    print(f"  [time_filter] {rc.table_name}: kept {n_after}/{n_before} rows in [{cfg.min_year}, {cfg.max_year}] (dropped {n_dropped})")
    return out
