"""T10.4 (sensitivity part): recompute the goods emissions of the final run under low and high assumptions.

Usage: python sensitivity.py RUN_ROOT OUT_DIR

Read-only on RUN_ROOT (the final run's pipeline folder). Writes OUT_DIR/sensitivity.json and
OUT_DIR/sensitivity.md with aggregates only: totals per municipality and track, changes in %, and the
codes that change their emission class. No factor values are written, only factor changes in %.

Row rule as in co2/bridge.py attach_co2_factors (see code/tools/validation_sample.py); the base case
reproduces the run's category totals and ABC_CO2 classes (checked at start). ABC as in pipeline/abc.py:
per track (consumables, capital goods), codes with CO2 > 0, sorted by CO2 then cpv_code, class by the
cumulative share at entry (A < 0.5, B < 0.809017, C rest).

Scenarios (low, high); each changes one assumption, 'all' combines every low or every high:
  floc_polymer  polymer flocculant 24958200-6: active polyacrylamide 33 % / 45 % (base 40 %, water takes the
                difference); range from data sheets of comparable products (curated note)
  floc_pac      polyaluminium chloride 24312123-2: 7 % / 10 % Al (base 9 %), factor proportional to Al
  salt_activity de-icing salt 34927100-2: 'sodium chloride production, powder' RER (no global market
                transport) / base 'market for sodium chloride, powder' GLO (no higher salt activity exists)
  salt_price_A  A's salt mass (amount / observed price): price = lowest / highest EUR per kg of B's bulk salt
                deliveries (>= 1 t) with stated mass (B's salt masses are stated, A's come from one observed price)
  plants        ornamental plants 03441000-3, 03451000-6: low = unheated instead of heated greenhouse
                (tomato production, ES); high = base + CO2 from the decay of the peat share after use
                (50 % carbon in dry peat, 50 % moisture as sold, full oxidation: 0.917 kg CO2 per kg peat)
  model_mass    masses from model prices or model unit masses (weight_source 'model', methods
                spend_div_price and count_x_unit_mass): mass x 0.5 / x 2
  cap           spend-intensity cap 2.5 / 10 kg CO2e per EUR (base 5); affects spend-based rows only
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, outdir = Path(sys.argv[1]), Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from GreenProcureAnalyzer.config import Config  # noqa: E402

CAP0 = Config().co2_spend_intensity_cap
COST = {"A": "Rechnung Brutto", "B": "Betrag in Hauswährung"}
TRACK = {"consumable": "consumables", "capital_good": "capital"}
B_BOUND = 0.5 + (-0.5 + math.sqrt(0.25 + 4 * 0.5 * 0.5)) / 2

lcia = pd.read_excel(root / "dataset-pipeline/ecoinvent_cumulative_lcia.xlsx")
GWP = lcia.columns[-1]


def gwp(name, geo):
    r = lcia[(lcia["Activity Name"] == name) & (lcia["Geography"] == geo)]
    assert len(r) == 1, (name, geo, len(r))
    return float(r[GWP].iloc[0])


PAM = gwp("market for polyacrylamide", "GLO")
WATER = gwp("market for tap water", "Europe without Switzerland")
SALT_RER = gwp("sodium chloride production, powder", "RER")
TOM_HEAT = gwp("tomato production, fresh grade, in heated greenhouse", "NL")
TOM_UNHEAT = gwp("tomato production, fresh grade, in unheated greenhouse", "ES")
PEAT_DECAY = 0.5 * 0.5 * 44 / 12          # kg CO2 per kg peat as sold
POLY, PAC, SALT, PLANTS = "24958200-6", "24312123-2", "34927100-2", ("03441000-3", "03451000-6")


def num(v):
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def load(mu):
    out = root / f"Output/Municipality{mu}_2018_2022"
    t = pd.read_excel(out / f"Mun{mu}_transactions_with_cpv.xlsx")
    fac = pd.concat([pd.read_excel(out / f"Mun{mu}_{k}.xlsx").assign(item_type=it)
                     for k, it in (("capital_goods", "capital_good"), ("consumables", "consumable"))])
    fac["cpv_code"] = fac.cpv_code.astype(str)
    t["cpv_code"] = t.cpv_code.astype(str)
    g = t[t.item_type.isin(TRACK)].copy()
    g["amount"] = pd.to_numeric(g[COST[mu]], errors="coerce")
    g["mass_g"] = pd.to_numeric(g["Menge (in Gramm)"], errors="coerce")
    fu = fac.drop_duplicates(["cpv_code", "item_type"])[["cpv_code", "item_type", "co2_factor", "co2_unit", "co2_eur_factor"]]
    g = g.merge(fu, on=["cpv_code", "item_type"], how="left", validate="many_to_one")
    g = g[~g.cpv_code.isin(["UNCLASSIFIED", "SERVICE"])]
    return g, fac


def co2(g, cap):
    f = pd.to_numeric(g.co2_factor, errors="coerce")
    e = pd.to_numeric(g.co2_eur_factor, errors="coerce")
    m, v = g.mass_g, g.amount.fillna(0)
    kg = (g.co2_unit == "kg") & f.notna() & (m > 0)
    eurp = ~kg & (g.co2_unit == "EUR") & f.notna() & (v > 0)
    sp = ~kg & ~eurp & e.notna() & (v > 0)
    r = pd.Series(np.nan, index=g.index)
    r[kg] = m[kg] / 1000 * f[kg]
    r[eurp] = v[eurp] * f[eurp]
    r[sp] = v[sp] * (e[sp].clip(upper=cap) if cap is not None else e[sp])
    return r


def abc(g, c):
    out = {}
    for it, tr in TRACK.items():
        s = c[g.item_type == it].groupby(g.cpv_code[g.item_type == it]).sum(min_count=1)
        s = s[s.notna() & (s > 0)]
        s = s.reset_index().sort_values([0, "cpv_code"], ascending=[False, True], kind="mergesort")
        share = s[0] / s[0].sum()
        entry = share.cumsum() - share
        cls = np.where(entry < 0.5, "A", np.where(entry < B_BOUND, "B", "C"))
        out[tr] = dict(zip(s.cpv_code, cls))
    return out


def scenario(g0, name, side):
    """Return (frame, cap) for one scenario side; side in ('low', 'high', 'base')."""
    g, cap = g0.copy(), CAP0
    lo = side == "low"
    if side == "base":
        return g, cap
    if name in ("floc_polymer", "all"):
        m = g.cpv_code == POLY
        g.loc[m, "co2_factor"] = g.loc[m, "co2_factor"] + ((0.33 if lo else 0.45) - 0.40) * (PAM - WATER)
        g.loc[m, "co2_eur_factor"] = g.loc[m, "co2_eur_factor"] * g.loc[m, "co2_factor"] / g0.loc[m, "co2_factor"]
    if name in ("floc_pac", "all"):
        m = g.cpv_code == PAC
        k = (7 if lo else 10) / 9
        g.loc[m, ["co2_factor", "co2_eur_factor"]] = g.loc[m, ["co2_factor", "co2_eur_factor"]] * k
    if name in ("salt_activity", "all") and lo:
        m = g.cpv_code == SALT
        k = SALT_RER / g.loc[m, "co2_factor"]
        g.loc[m, ["co2_factor", "co2_eur_factor"]] = g.loc[m, ["co2_factor", "co2_eur_factor"]].mul(k, axis=0)
    if name in ("salt_price_A", "all") and g.attrs["mu"] == "A":
        m = (g.cpv_code == SALT) & (g.weight_method == "spend_div_observed_price")
        p_obs = (g.loc[m, "amount"] / (g.loc[m, "mass_g"] / 1000))
        p_new = g.attrs["salt_price_range"][1 if lo else 0]   # higher price -> less mass -> low side
        g.loc[m, "mass_g"] = g.loc[m, "mass_g"] * p_obs / p_new
    if name in ("plants", "all"):
        m = g.cpv_code.isin(PLANTS)
        new = g.loc[m, "co2_factor"] + (0.3 * (TOM_UNHEAT - TOM_HEAT) if lo else 0.6 * PEAT_DECAY)
        g.loc[m, "co2_eur_factor"] = g.loc[m, "co2_eur_factor"] * new / g.loc[m, "co2_factor"]
        g.loc[m, "co2_factor"] = new
    if name in ("model_mass", "all"):
        m = (g.weight_source == "model") & g.weight_method.isin(["spend_div_price", "count_x_unit_mass"])
        g.loc[m, "mass_g"] = g.loc[m, "mass_g"] * (0.5 if lo else 2.0)
    if name in ("cap", "all"):
        cap = 2.5 if lo else 10.0
    return g, cap


# B's salt prices (stated masses) give the price range for A's salt masses
gB, _ = load("B")
sb = gB[(gB.cpv_code == SALT) & (gB.mass_g >= 1e6) & (gB.amount > 0)]   # bulk deliveries (>= 1 t), as A's
pB = sb.amount / (sb.mass_g / 1000)
salt_range = (float(pB.min()), float(pB.max()))

NAMES = ["floc_polymer", "floc_pac", "salt_activity", "salt_price_A", "plants", "model_mass", "cap", "all"]
res = {"meta": {"run_root": str(root), "cap_base": CAP0, "salt_price_range_eur_per_kg": [round(x, 4) for x in salt_range],
                "factor_change_pct": {}}, "base": {}, "scenarios": {}}
for mu in "AB":
    g0, fac = load(mu)
    g0.attrs.update(mu=mu, salt_price_range=salt_range)
    c0 = co2(g0, CAP0)
    tot_run = fac.co2_estimate.sum()
    assert abs(c0.sum() - tot_run) < 1e-6 * tot_run, (mu, c0.sum(), tot_run)
    cls0 = abc(g0, c0)
    for tr, f in (("consumables", "ABC_CO2"), ("capital", "ABC_CO2_capital")):
        run = pd.read_excel(root / f"Output/Municipality{mu}_2018_2022/Mun{mu}_{f}.xlsx")
        assert dict(zip(run.cpv_code.astype(str), run.ABC_CO2)) == cls0[tr], (mu, tr)
    base = {tr: float(c0[g0.item_type == it].sum() / 1000) for it, tr in TRACK.items()}
    base["goods"] = float(c0.sum() / 1000)
    res["base"][mu] = {k: round(v, 3) for k, v in base.items()}
    print(f"{mu}: base reproduces the run (CO2 {base['goods']:,.1f} t, ABC classes equal)")
    for name in NAMES:
        for side in ("low", "high"):
            g, cap = scenario(g0, name, side)
            c = co2(g, cap)
            cls = abc(g, c)
            r = {}
            for it, tr in TRACK.items():
                t = float(c[g.item_type == it].sum() / 1000)
                moved = sorted(k for k in set(cls0[tr]) | set(cls[tr]) if cls0[tr].get(k, "-") != cls[tr].get(k, "-"))
                r[tr] = {"t": round(t, 3), "pct": round(100 * (t / base[tr] - 1), 2),
                         "class_changes": [f"{k} {cls0[tr].get(k, '-')}->{cls[tr].get(k, '-')}" for k in moved],
                         "A_set_changed": sorted(k for k, v in cls0[tr].items() if v == "A") != sorted(k for k, v in cls[tr].items() if v == "A"),
                         "A_in": sorted(k for k, v in cls[tr].items() if v == "A" and cls0[tr].get(k) != "A"),
                         "A_out": sorted(k for k, v in cls0[tr].items() if v == "A" and cls[tr].get(k) != "A"),
                         "top": next(iter(cls[tr]), None)}
            t = float(c.sum() / 1000)
            r["goods"] = {"t": round(t, 3), "pct": round(100 * (t / base["goods"] - 1), 2)}
            res["scenarios"].setdefault(name, {}).setdefault(side, {})[mu] = r

# factor changes in % (no values)
g0A, _ = load("A")
f_poly = float(g0A.loc[g0A.cpv_code == POLY, "co2_factor"].iloc[0])
f_salt = float(g0A.loc[g0A.cpv_code == SALT, "co2_factor"].iloc[0])
f_pl = float(g0A.loc[g0A.cpv_code.isin(PLANTS), "co2_factor"].iloc[0])
res["meta"]["factor_change_pct"] = {
    "floc_polymer": [round(100 * d * (PAM - WATER) / f_poly, 1) for d in (-0.07, 0.05)],
    "floc_pac": [round(100 * (k - 1), 1) for k in (7 / 9, 10 / 9)],
    "salt_activity": [round(100 * (SALT_RER / f_salt - 1), 1), 0.0],
    "plants": [round(100 * 0.3 * (TOM_UNHEAT - TOM_HEAT) / f_pl, 1), round(100 * 0.6 * PEAT_DECAY / f_pl, 1)],
}
(outdir / "sensitivity.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

L = ["# Sensitivity of the goods emissions (T10.4, sensitivity part)", "",
     f"Final run, base: A {res['base']['A']['goods']:,.1f} t, B {res['base']['B']['goods']:,.1f} t CO2e (goods: consumables + capital goods). "
     "Each scenario changes one assumption (definitions in sensitivity.py); 'all' combines every low or every high. "
     f"A's salt price range from B's bulk salt deliveries: EUR {salt_range[0]:.3f}-{salt_range[1]:.3f} per kg. "
     f"Factor changes: {res['meta']['factor_change_pct']}.", "",
     "| Scenario | side | A goods t (%) | A cons. % | A cap. % | A class changes | B goods t (%) | B cons. % | B cap. % | B class changes |",
     "|---|---|---:|---:|---:|---|---:|---:|---:|---|"]
for name in NAMES:
    for side in ("low", "high"):
        cells = []
        for mu in "AB":
            r = res["scenarios"][name][side][mu]
            ch = r["consumables"]["class_changes"] + [f"cap {x}" for x in r["capital"]["class_changes"]]
            a = " (A set changes)" if r["consumables"]["A_set_changed"] or r["capital"]["A_set_changed"] else ""
            cells += [f"{r['goods']['t']:,.1f} ({r['goods']['pct']:+.1f})", f"{r['consumables']['pct']:+.1f}",
                      f"{r['capital']['pct']:+.1f}", (f"{len(ch)}{a}: " + ", ".join(ch[:6]) + (" ..." if len(ch) > 6 else "")) if ch else "0"]
        L.append(f"| {name} | {side} | " + " | ".join(cells) + " |")
L += ["", "Class A per track: base members, and codes entering (+) or leaving (-) class A per scenario; top = largest code.", ""]
for mu in "AB":
    g0, _ = load(mu); g0.attrs.update(mu=mu, salt_price_range=salt_range)
    c0 = abc(g0, co2(g0, CAP0))
    for tr in ("consumables", "capital"):
        L.append(f"- {mu} {tr}, base A: {', '.join(k for k, v in c0[tr].items() if v == 'A')}")
        for name in NAMES:
            for side in ("low", "high"):
                r = res["scenarios"][name][side][mu][tr]
                if r["A_in"] or r["A_out"] or r["top"] != next(iter(c0[tr])):
                    L.append(f"  - {name} {side}: " + " ".join([f"+{k}" for k in r["A_in"]] + [f"-{k}" for k in r["A_out"]]) + f" (top {r['top']})")
(outdir / "sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
