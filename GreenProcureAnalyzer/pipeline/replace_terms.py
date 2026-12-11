"""Canonicalise product text with the replace maps from the JSON config.

    "replace": {"Text": {"<canonical>": ["<variant>", ...], ...}}

Every cell containing a variant (case-insensitive substring) is replaced by
the canonical key. A bucket can instead be an object:

    "<canonical>": {"variants": [...], "weak_variants": [...], "exclude": [...]}

``variants`` always match; ``weak_variants`` match only if no ``exclude``
term is present in the cell.

Warning: the column is re-read after every bucket, so bucket order decides
which rule wins when several match.
"""
from __future__ import annotations

import re
import pandas as pd

from .normalize import normalize_text


def _alternation(terms: list) -> str | None:
    alt = "|".join(re.escape(str(t)) for t in terms if t)
    return alt or None


def apply_replace_map(df: pd.DataFrame, replace_map: dict[str, dict[str, list[str] | dict]]) -> pd.DataFrame:
    """Apply the JSON-config `replace` map to `df` and return a new DataFrame.

    `replace_map` is keyed by column name; each value is a dict of
    {canonical: [variants...]} or {canonical: {variants, weak_variants, exclude}}
    (see module docstring).
    """
    if not replace_map:
        return df

    out = df.copy()
    # Trim spaces and a trailing comma.
    out = out.replace(r"^ +| +$", r"", regex=True)
    out = out.replace(r",$", r"", regex=True)

    for column, mapping in replace_map.items():
        if column not in out.columns:
            print(f"  [replace_terms] WARNING: column '{column}' not in data, skipping")
            continue

        col = out[column].astype(str)

        for canonical, spec in mapping.items():
            if isinstance(spec, dict):
                variants = spec.get("variants") or []
                weak_variants = spec.get("weak_variants") or []
                exclude = spec.get("exclude") or []
            else:
                variants, weak_variants, exclude = (spec or []), [], []

            mask = pd.Series(False, index=out.index)

            strong_alt = _alternation(variants)
            if strong_alt:
                mask |= col.str.contains(strong_alt, case=False, regex=True, na=False)

            weak_alt = _alternation(weak_variants)
            if weak_alt:
                weak_mask = col.str.contains(weak_alt, case=False, regex=True, na=False)
                exclude_alt = _alternation(exclude)
                if exclude_alt:
                    weak_mask &= ~col.str.contains(exclude_alt, case=False, regex=True, na=False)
                mask |= weak_mask

            if mask.any():
                out.loc[mask, column] = canonical
                col = out[column].astype(str)

    return out


def add_norm_column(df: pd.DataFrame, product_col: str, out_col: str = "product_norm") -> pd.DataFrame:
    """Add a normalized product-text column for use as a join key."""
    out = df.copy()
    out[out_col] = out[product_col].map(normalize_text)
    return out
