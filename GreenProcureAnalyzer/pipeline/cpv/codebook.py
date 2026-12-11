"""Load the EU CPV 2008 / ver 2013 codebook and build an index for
token-overlap matching.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_codebook(path: str | Path, language_column: str = "DE") -> pd.DataFrame:
    """Load the CPV codebook and return a 3-column frame:

        cpv_code | cpv_label_de | cpv_label_en

    The full codebook has labels in 23 languages; we only carry DE and EN
    forward to keep memory and prompt size manageable.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CPV codebook not found: {p}")

    raw = pd.read_excel(p)
    raw.columns = [str(c).strip() for c in raw.columns]

    if "CODE" not in raw.columns:
        raise ValueError(f"CPV codebook missing CODE column: {p}. Found: {list(raw.columns)}")

    has_de = "DE" in raw.columns
    has_en = "EN" in raw.columns
    if not has_de and not has_en:
        raise ValueError(f"CPV codebook needs at least one of DE/EN columns: {p}")

    df = pd.DataFrame({
        "cpv_code": raw["CODE"].astype(str).str.strip(),
        "cpv_label_de": raw["DE"].astype(str).str.strip() if has_de else "",
        "cpv_label_en": raw["EN"].astype(str).str.strip() if has_en else "",
    })
    df = df[df["cpv_code"].ne("")].drop_duplicates(subset=["cpv_code"]).reset_index(drop=True)
    return df


def cpv_division(cpv_code: str) -> str:
    """Return the 2-digit CPV division for a code like '03100000-2'.

    The first two digits identify the division.
    """
    if not cpv_code:
        return ""
    s = str(cpv_code).strip()
    return s[:2] if len(s) >= 2 else s
