"""Text normaliser used by every stage.

NFKC normalisation, non-breaking spaces to spaces, whitespace collapsed and
trimmed around punctuation.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd


def normalize_text(value) -> str:
    """Normalize a single string. Returns '' for None/NaN."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([,;:/()\-])\s*", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text_lower(value) -> str:
    return normalize_text(value).lower()
