"""Check that every reviewed weight override takes effect in the output.

A reviewed row of dataset-pipeline/weight_overrides.xlsx (kind=item) must decide the
mass of every purchase row with its weight key:
  * a row on the count route needs a reviewed ``unit_mass_kg``, and its mass
    is a whole multiple of it (``stated_quantity`` x unit mass if given);
  * a row on the price route needs a reviewed ``price_eur_per_kg``, and its
    EUR / kg equals that price.
A reviewed price on a row that goes the count route has no effect (the count
wins), and a reviewed unit mass on a row without a count has none either:
both are a FAIL, as is any other row whose mass does not follow its override.
A row whose text states its mass keeps that mass (a WARN, not a FAIL).
Credit rows (negative amounts) carry no mass and are skipped.

usage: check_overrides_effect.py OUTPUT_DIR DATASET_DIR [--source-prefix review:]
exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

COST = {"A": "Rechnung Brutto", "B": "Betrag in Hauswährung"}
GOODS = {"consumable", "capital_good"}
COUNT_UNITS = {"piece", "pack", "l", "m3", "m2", "m"}


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(x) else x


def load_overrides(dataset: Path, prefix: str) -> dict:
    wo = pd.read_excel(dataset / "weight_overrides.xlsx")
    wo = wo[(wo.kind.astype(str).str.lower() == "item") & wo.source.astype(str).str.startswith(prefix)]
    out = {}
    for _, r in wo.iterrows():
        out[str(r.key).strip()] = {f: r.get(f) for f in ("stated_quantity", "stated_unit", "unit_mass_kg", "price_eur_per_kg")} | {"source": r.source}
    return out


def check_row(ov: dict, eur: float, kg: float | None, method: str) -> tuple[str, str]:
    um, price, q = _num(ov.get("unit_mass_kg")), _num(ov.get("price_eur_per_kg")), _num(ov.get("stated_quantity"))
    unit = str(ov.get("stated_unit") or "").strip().lower()
    if method == "stated_mass":
        return "WARN", "text states the mass; the override does not apply"
    if kg is None or not kg > 0:
        return "FAIL", "no mass"
    if method == "count_x_unit_mass":
        if not (um and um > 0):
            return "FAIL", f"price {price} EUR/kg has no effect: the row went the count route"
        n = kg / um
        if q and unit in COUNT_UNITS:
            if abs(n - q) > 1e-6 * max(1, q):
                return "FAIL", f"{kg:.3f} kg is not {q:g} x {um} kg"
        elif abs(n - round(n)) > 1e-6 * max(1, n):
            return "FAIL", f"{kg:.3f} kg is not a whole multiple of {um} kg"
        return "PASS", f"count route, {n:g} x {um} kg"
    if method == "spend_div_price":
        if not (price and price > 0):
            return "FAIL", f"unit mass {um} kg has no effect: the row went the price route on an unreviewed price"
        if abs(eur / kg - price) > 0.005 * price:
            return "FAIL", f"{eur / kg:.2f} EUR/kg, not the reviewed {price}"
        return "PASS", f"price route, {price} EUR/kg"
    if (um and um > 0) or (price and price > 0):
        return "FAIL", f"the row went {method}, not the reviewed unit mass or price"
    return "WARN", "override has neither a unit mass nor a price"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("output"); ap.add_argument("dataset")
    ap.add_argument("--source-prefix", default="review:")
    a = ap.parse_args(argv)
    ov = load_overrides(Path(a.dataset), a.source_prefix)
    n = {"PASS": 0, "WARN": 0, "FAIL": 0}
    seen = set()
    for m in "AB":
        p = next(Path(a.output).glob(f"Municipality{m}_*/Mun{m}_transactions_with_cpv.xlsx"))
        t = pd.read_excel(p)
        t = t[t.item_type.isin(GOODS) & t.weight_key.astype(str).isin(ov)]
        for _, r in t.iterrows():
            eur = _num(r[COST[m]])
            if eur is None or eur <= 0:
                continue
            g = _num(r["Menge (in Gramm)"])
            st, why = check_row(ov[str(r.weight_key)], eur, g / 1000 if g else None, str(r.weight_method))
            n[st] += 1; seen.add(str(r.weight_key))
            if st != "PASS":
                print(f"{st} {m} [{r.weight_key}] EUR {eur:.0f}: {why}")
    print(f"overrides ({a.source_prefix}*): {len(ov)}; used by purchase rows: {len(seen)}; rows PASS {n['PASS']} WARN {n['WARN']} FAIL {n['FAIL']}")
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
