"""Estimated weights and cost shares for split procurement lines.

The weights in the source spreadsheets are not measurements, so the pipeline
replaces them with estimates built by tools/weight_curator.py:

  dataset-pipeline/weight_estimates.json  -- model output, per distinct product text
                                    (``items``) and per multi-product line
                                    (``shares``)
  dataset-pipeline/weight_overrides.xlsx  -- reviewed corrections; always win

Per row, after ``item_split``:
  1. A multi-product line's cost is divided by the stored shares instead of
     equally. Shares sum to 1, so the line total is conserved.
  2. The weight is, in order: a mass stated in the text; a stated count or
     volume times ``unit_mass_kg``; cost / the price observed on other ledger
     lines of the same product that state a quantity; otherwise cost /
     the model's ``price_eur_per_kg``. A reviewed price overrides both prices.

All arithmetic happens here; the model only supplies the parameters.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .normalize import normalize_text_lower

MASS_UNITS = {"kg": 1.0, "g": 0.001, "t": 1000.0}
COUNT_UNITS = {"piece", "pack", "l", "m3", "m2", "m"}

ITEM_FIELDS = ("stated_quantity", "stated_unit", "unit_mass_kg", "price_eur_per_kg")


_NUM = r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?|\d+\.\d+)"
_QTY_PATTERNS = (
    # No bare "g": in these ledgers it is a paper grammage ("A4 80 g"), not a quantity.
    # Not after "über"/"bis"/"max": "Fahrverbot über 8 t" is a road sign.
    (re.compile(r"(?<!über )(?<!bis )(?<!max )(?<!max\. )" + _NUM + r"\s*(t|to|tonnen|kg)\b\.?", re.I), "mass"),
    (re.compile(_NUM + r"\s*(m³|m3|cbm)(?![\w²])", re.I), "m3"),
    # The unit must not run into a letter: "800x600 St.M" is a spec, not 600 pieces.
    (re.compile(_NUM + r"\s*(stk|stück|stueck|st|pkg|pack|packung|karton|sack|säcke|rolle|rollen|paar)(?:\.(?![a-zäöüß])|\b(?!\.))", re.I), "count"),
)
# A bare leading number is a count ("4.000 Müllsäcke") unless a unit follows it
# ("60 l Müllsäcke" is a capacity, "2 m Kette" a length).
_LEADING = re.compile(r"^\s*" + _NUM + r"\s+(?!(?:l|ltr|liter|m|cm|mm|x|%|°|mal)\b)[a-zäöüß]", re.I)


def _de_number(s: str) -> float:
    """German number format: '4.000' -> 4000, '26,72' -> 26.72, '1.234,5' -> 1234.5."""
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", s):
        s = s.replace(".", "")
    return float(s.replace(",", "."))


def parse_quantity(text) -> tuple[float, str]:
    """(quantity, unit) stated in a product text; (0, 'none') if none.

    Units: kg (masses converted), m3, piece. Deterministic on purpose: a
    language model asked for this invents counts that are not in the text.
    """
    t = str(text or "")
    for pat, kind in _QTY_PATTERNS:
        m = pat.search(t)
        if not m:
            continue
        v = _de_number(m.group(1))
        if v <= 0:
            continue
        if kind == "mass":
            return v * MASS_UNITS[{"to": "t", "tonnen": "t"}.get(m.group(2).lower(), m.group(2).lower())], "kg"
        return v, ("m3" if kind == "m3" else "piece")
    m = _LEADING.match(t)
    if m:
        v = _de_number(m.group(1))
        if v > 0:
            return v, "piece"
    return 0.0, "none"


def item_key(text) -> str:
    return normalize_text_lower(text)


def line_key(raw_text, n_segments: int) -> str:
    return f"{normalize_text_lower(raw_text)}||{int(n_segments)}"


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else f


def weight_kg(params: dict | None, spend: float) -> tuple[float | None, str]:
    """(kg, method) for one row from its item parameters and its spend."""
    if not params:
        return None, "none"
    if spend is not None and spend < 0:
        # A credit note returns money, not goods: it carries no weight, as the
        # spend routes below already do (a stated count must not add mass).
        return None, "credit"
    q = _num(params.get("stated_quantity"))
    unit = str(params.get("stated_unit") or "none").strip().lower()
    unit_mass = _num(params.get("unit_mass_kg"))
    price = _num(params.get("price_eur_per_kg"))
    if q and q > 0 and unit in MASS_UNITS:
        return q * MASS_UNITS[unit], "stated_mass"
    if q and q > 0 and unit in COUNT_UNITS and unit_mass and unit_mass > 0:
        return q * unit_mass, "count_x_unit_mass"
    observed = _num(params.get("observed_price_eur_per_kg"))
    if observed and observed > 0 and spend and spend > 0:
        return spend / observed, "spend_div_observed_price"
    if price and price > 0 and spend and spend > 0:
        return spend / price, "spend_div_price"
    return None, "none"


def spend_based_kg(params: dict | None, spend: float) -> float | None:
    """The spend route alone, used to cross-check count-based weights."""
    price = _num((params or {}).get("price_eur_per_kg"))
    return spend / price if price and price > 0 and spend and spend > 0 else None


def _parse_shares(v) -> list[float] | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (list, tuple)):
        vals = [_num(x) for x in v]
    else:
        vals = [_num(str(x).strip().replace(",", ".")) for x in str(v).split(";") if str(x).strip()]
    if not vals or any(x is None or x < 0 for x in vals):
        return None
    total = sum(vals)
    return [x / total for x in vals] if total > 0 else None


def load_estimates(dataset_dir: Path, model_price_factor: float | None = None) -> tuple[dict, dict]:
    """(items, shares) with reviewed overrides applied on top.

    Model prices are net; they are scaled by ``model_price_factor`` (default
    ``Config.model_price_vat_factor``) to the gross basis of the amounts.
    """
    if model_price_factor is None:
        from ..config import CONFIG
        model_price_factor = float(getattr(CONFIG, "model_price_vat_factor", 1.0) or 1.0)
    items: dict = {}
    shares: dict = {}
    p = Path(dataset_dir) / "weight_estimates.json"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        items = {k: dict(v) for k, v in data.get("items", {}).items()}
        shares = {k: dict(v) for k, v in data.get("shares", {}).items()}
        for rec in items.values():
            price = _num(rec.get("price_eur_per_kg"))
            if price:
                rec["price_eur_per_kg"] = price * model_price_factor
            # Quantities are re-parsed from the text on every load, so a parser
            # fix takes effect without re-running the model.
            if rec.get("text") is not None:
                q, unit = parse_quantity(rec["text"])
                rec["stated_quantity"], rec["stated_unit"] = q, unit
                if unit == "m3":
                    rec["unit_mass_kg"] = (_num(rec.get("bulk_density_t_per_m3")) or 0) * 1000.0
                elif unit == "piece":
                    rec["unit_mass_kg"] = _num(rec.get("piece_mass_kg")) or 0

    ov = Path(dataset_dir) / "weight_overrides.xlsx"
    if ov.exists():
        df = pd.read_excel(ov)
        for _, r in df.iterrows():
            kind = str(r.get("kind", "")).strip().lower()
            key = str(r.get("key", "")).strip()
            if not key:
                continue
            src = str(r.get("source", "") or "override")
            if kind == "item":
                rec = items.setdefault(key, {})
                for f in ITEM_FIELDS:
                    v = r.get(f)
                    if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip() != "":
                        rec[f] = v
                        if f == "price_eur_per_kg":
                            # a reviewed price beats the ledger-observed one
                            rec.pop("observed_price_eur_per_kg", None)
                rec["source"] = src
            elif kind == "share":
                s = _parse_shares(r.get("shares"))
                if s:
                    shares[key] = dict(shares.get(key, {}), shares=s, source=src)
    return items, shares


def apply_weights(df: pd.DataFrame, dataset_dir: Path, *, product_col: str,
                  cost_col: str, quantity_col: str,
                  raw_text_col: str = "raw_text") -> pd.DataFrame:
    """Rewrite split-row costs from the stored shares and set estimated weights.

    Expects the output of ``split_multi_item_lines`` (``split_parent``,
    ``segment_count``). The spreadsheet weight moves to ``quantity_excel_g``;
    ``quantity_col`` receives the estimate in grams (NaN where none exists).
    """
    items, shares = load_estimates(dataset_dir)
    out = df.copy()
    cost = pd.to_numeric(out[cost_col], errors="coerce")
    seg_idx = out.groupby("split_parent").cumcount()
    line_total = cost.groupby(out["split_parent"]).transform("sum")

    share_col, share_src = [], []
    for raw, n, i, c in zip(out[raw_text_col], out["segment_count"], seg_idx, cost):
        n = int(n)
        if n <= 1:
            share_col.append(1.0); share_src.append("single")
            continue
        rec = shares.get(line_key(raw, n))
        s = _parse_shares(rec.get("shares")) if rec else None
        if s and len(s) == n:
            share_col.append(s[i]); share_src.append(rec.get("source", "model"))
        else:
            share_col.append(1.0 / n); share_src.append("equal")
    out["segment_share"] = share_col
    out["share_source"] = share_src
    multi = out["segment_count"] > 1
    out.loc[multi, cost_col] = line_total[multi] * out.loc[multi, "segment_share"]

    if quantity_col in out.columns:
        out["quantity_excel_g"] = pd.to_numeric(out[quantity_col], errors="coerce")
    else:
        out["quantity_excel_g"] = float("nan")

    keys = out[product_col].map(item_key)
    spend = pd.to_numeric(out[cost_col], errors="coerce")
    grams, methods, srcs = [], [], []
    for k, sp in zip(keys, spend):
        p = items.get(k)
        kg, method = weight_kg(p, sp)
        grams.append(kg * 1000.0 if kg is not None else float("nan"))
        methods.append(method)
        srcs.append((p or {}).get("source", "model") if p else "")
    out["weight_key"] = keys
    out[quantity_col] = grams
    out["weight_method"] = methods
    out["weight_source"] = srcs
    return out
