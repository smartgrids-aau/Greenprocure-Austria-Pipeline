"""Pre-run check from T8.6: implied prices per kg of weighted rows must lie in a plausible band for their material.

    python check_weight_prices.py <Output dir of a run>        # prints one line per municipality; exit 1 on FAIL

The author spot check (T14.1) found masses that were wrong by a factor 2-100 because a unit mass or a price was
wrong: copy paper counted at 25 g per ream, paper towels at 10 g per roll, water meters at 1.5 kg. Every such row
has an implied price (spend / kg) far outside what the material costs. The check groups rows by material (CPV code
or weight key) and fails when rows worth more than MIN_EUR in a group fall outside the band. Only codes, keys and
sums are printed; ledger texts stay in the run's files.

Meant to join GreenProcureAnalyzer/tools/prerun_checks.py (same Result shape); written standalone because the
pre-run checks live in the code branch.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

MIN_EUR = 200.0  # spend outside the band above which the check fails (below: WARN)
SEVERE = 10.0    # a row priced below band-min / SEVERE (mass >10x too high) fails whatever its spend (T16.1e: EUR 88, 16 t)
WEIGHED = ("count_x_unit_mass", "stated_mass", "spend_div_observed_price", "spend_div_price")

WATER_METER_KEY = r"^(?!\d+ (dichtung|f\. ))(?!.*(strom|16 m3)).*(wasserzähler|tauschzähler|neuzähler)"
# name, CPV codes (prefix match), weight-key pattern, min EUR/kg, max EUR/kg (gross); sources in reviews/weight_correction.md
BANDS = [
    ("copy paper", (), r"kopierpa|karton a[34]\b", 0.5, 4.0),
    ("tissue paper", ("33761000", "33763000", "33764000"), r"papierhandt|handtuchrol|rollen handt|falthandt|wc-papier|toilettenpap|klopapier", 1.5, 12.0),
    ("envelopes, letter paper", (), r"kuvert|briefpapier", 0.5, 30.0),
    ("domestic water meters", (), WATER_METER_KEY, 40.0, 300.0),
    ("water meters rated 16 m3/h", (), r"zähler.*16 m3", 20.0, 300.0),  # T16.1e: a stale entry read 16 m3 as 16 t
    ("iron(II) chloride", (), r"eisen.{0,4}chl", 0.3, 1.5),
]


@dataclass
class Result:
    name: str
    status: str
    summary: str
    details: list = field(default_factory=list)


def band_of(key: str, cpv: str) -> tuple | None:
    k, c = str(key).lower(), str(cpv)
    for b in BANDS:
        if (b[1] and c.startswith(b[1])) or re.search(b[2], k):
            return b
    return None


def check_price_bands(muni: str, tx: pd.DataFrame, cost: str, min_eur: float = MIN_EUR) -> Result:
    d = tx[tx["weight_method"].isin(WEIGHED) & (tx["Menge (in Gramm)"] > 0) & (tx[cost] > 0)].copy()
    d["band"] = [band_of(k, c) for k, c in zip(d["weight_key"], d["cpv_code"])]
    d = d[d["band"].notna()]
    d["eur_per_kg"] = d[cost] / (d["Menge (in Gramm)"] / 1000.0)
    d["lo"] = [b[3] for b in d["band"]]
    d["hi"] = [b[4] for b in d["band"]]
    d["name"] = [b[0] for b in d["band"]]
    bad = d[(d["eur_per_kg"] < d["lo"]) | (d["eur_per_kg"] > d["hi"])]
    det, fail = [], False
    for name, g in bad.groupby("name"):
        eur = float(g[cost].sum())
        severe = (g["eur_per_kg"] < g["lo"] / SEVERE).any()  # mass more than SEVERE x too high
        fail |= eur > min_eur or bool(severe)
        b = next(x for x in BANDS if x[0] == name)
        det.append(f"{name} (band {b[3]}-{b[4]} EUR/kg): {len(g)} rows, EUR {eur:,.0f}, "
                   f"{g['eur_per_kg'].min():.2f}-{g['eur_per_kg'].max():.2f} EUR/kg, "
                   f"keys {sorted(set(map(str, g['weight_key'])))[:5]}")
    return Result(f"weight price bands {muni}", "FAIL" if fail else ("WARN" if det else "PASS"),
                  f"{muni}: {len(d)} rows in {d['name'].nunique()} material bands; {len(bad)} outside "
                  f"(EUR {float(bad[cost].sum()):,.0f})", det)


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:])[0])
    rc = 0
    for m, cost in (("A", "Rechnung Brutto"), ("B", None)):
        f = out / f"Municipality{m}_2018_2022" / f"Mun{m}_transactions_with_cpv.xlsx"
        tx = pd.read_excel(f)
        if cost is None:  # B: the cost column named in its dataset json
            import json
            cost = json.loads((out.parent / "dataset-pipeline" / f"Municipality{m}.json").read_text(encoding="utf-8"))["columns"]["Cost"]
        r = check_price_bands(m, tx, cost)
        print(f"{r.status:4} {r.name}: {r.summary}")
        for x in r.details:
            print("      " + x)
        rc |= r.status == "FAIL"
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
