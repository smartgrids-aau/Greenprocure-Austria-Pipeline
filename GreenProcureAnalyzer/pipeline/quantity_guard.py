"""Flag rows whose recorded weight probably covers more than one product.

A safety net behind ``item_split.py`` for multi-product lines the splitter
could not separate. A row is flagged only when BOTH hold:

  1. Text mismatch: the first segment of the raw text does not match the
     row's classified product term (fuzzy score below ``text_threshold``),
     and is not one of that term's ``compatible_terms``.
  2. Magnitude outlier: the recorded weight exceeds ``outlier_multiple``
     times the median of other rows with the same product term
     (``strict_outlier_multiple`` for terms that have ``compatible_terms``).

Either condition alone produces false positives.

Input: a frame with raw text, product term and recorded weight in grams.
Output: a boolean mask. The caller nulls the recorded weight of flagged rows
so they fall back to the spend-based estimate; ``quantity_recorded_g`` keeps
the pre-guard value.
"""
from __future__ import annotations

import re

import pandas as pd
from rapidfuzz import fuzz

_SEGMENT_SPLIT = re.compile(r",(?!\d)|\+|\bund\b|/")


def flag_ambiguous_quantity(
    df: pd.DataFrame,
    raw_col: str = "raw_text",
    norm_col: str = "product_norm",
    qty_col: str = "Menge (in Gramm)",
    text_threshold: float = 55.0,
    outlier_multiple: float = 4.0,
    compatible_terms: dict[str, set[str]] | None = None,
    strict_outlier_multiple: float = 2.0,
) -> pd.Series:
    """Boolean mask, True where both conditions in the module docstring hold."""
    if qty_col not in df.columns:
        return pd.Series(False, index=df.index)

    compatible_terms = compatible_terms or {}

    def _first_segment_mismatch(row) -> bool:
        raw = str(row.get(raw_col, "") or "")
        segs = [s.strip() for s in _SEGMENT_SPLIT.split(raw) if s.strip()]
        if len(segs) < 2:
            return False
        norm = str(row.get(norm_col, "") or "")
        if not norm:
            return False
        first = segs[0].lower()
        if fuzz.partial_ratio(first, norm.lower()) >= text_threshold:
            return False
        # Substring, not fuzzy, match: partial_ratio over-scores short strings.
        for companion in compatible_terms.get(norm, ()):
            if companion.lower() in first:
                return False
        return True

    text_mismatch = df.apply(_first_segment_mismatch, axis=1)

    qty = pd.to_numeric(df[qty_col], errors="coerce")
    bucket_median = df.groupby(norm_col)[qty_col].transform(
        lambda s: pd.to_numeric(s, errors="coerce").median()
    )
    # Terms with compatible_terms use the stricter multiple.
    effective_multiple = df[norm_col].map(
        lambda n: strict_outlier_multiple if n in compatible_terms else outlier_multiple
    )
    is_outlier = qty.notna() & (bucket_median > 0) & (qty > bucket_median * effective_multiple)

    return text_mismatch & is_outlier
