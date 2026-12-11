"""Fuel emissions next to the goods

Fuels stay outside ABC/XYZ (claim and scope sheet, Q7 option a). For every row of the fuel track (item_type == "fuel")
and for the card-fee segments split off fuel lines, the fuel type is read from the ledger TEXT (raw_text), not from the
CPV code: in A the motor fuel sits under the petrol code although most lines say "Diesel".

Quantity: a stated quantity in the text (litres, kg) where there is one (times the segment share of a split line),
else expenditure / yearly average Austrian price (EC Weekly Oil Bulletin). Emissions: quantity x factor (Umweltbundesamt
REP-0888, direct + upstream, GWP100, biogenic CO2 excluded). Parameters in fuel_parameters.json.

Usage:
    python fuel_estimate.py --output <run>/Output --dataset <run>/dataset-pipeline --params fuel_parameters.json --out <dir>
Writes <out>/fuel_rows_{A,B}.csv (row level, contains ledger texts; stays on the project server),
<out>/fuel_summary.csv and <out>/fuel_summary.json (aggregates only).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MUNIS = {"A": "MunicipalityA_2018_2022/MunA_", "B": "MunicipalityB_2018_2022/MunB_"}
COMBUSTED = ("diesel", "petrol", "alkylate", "mixed_dp", "motor_unspec", "heating_oil", "pellets", "lpg")

# ---------------------------------------------------------------- classification (order matters)
_NONCOMB = re.compile(r"adblue|add ?blue|motor[öo]l|hydraulik|2-?takt[ -]?[öo]l|getriebe|bremsfl|brakefluid|schmier|"
                      r"castrol|[öo]lbes|ölbinde|altspeise|druckschlauch|korrosion|isolier|fett\b|\böl\b|^öl", re.I)
_HEATOIL = re.compile(r"heiz[öo]l|heizoel|petroleum", re.I)
_WOOD = re.compile(r"pellet|hackgut|hackschnitzel|brennholz|holzbrikett", re.I)
_LPG = re.compile(r"propan|butan|flüssiggas|fluessiggas|gasflasche", re.I)
_DIESEL = re.compile(r"diesel|dieseel|\bdk\b", re.I)
_PETROL = re.compile(r"super|suuper|benzin|benzing|gemisch|sprit|alkylat|aspen|fuel xp", re.I)
_MOTOR = re.compile(r"treibstoff|kraftstoff|tanken|tankstelle|tankst|brennstoff", re.I)
_FEE = re.compile(r"kartengeb", re.I)
# goods that the pipeline filed under the fuel track: equipment, containers, welding gas, office items
_GOODS = re.compile(r"trimmer|benzinmotors[äa]ge|motors[äa]ge ms|benzinkanister|k[f]?raftstoffkanister|benzinhahn|"
                    r"superpad|supersticks|laminator|ferroline|k[üu]hlerschutz|frostschutz|baustellengitter", re.I)
# ready-mixed alkylate fuel for small two-stroke tools (Aspen, Husqvarna XP Power, "Motorsägensprit"); T8.6 / author
# check T14.1 item 30. A 200 l drum of "2-Takt Öl" at ~3.5 EUR/l is ready-mix too: two-stroke oil costs ~10 EUR/l.
_ALKYLATE = re.compile(r"aspen|xp ?power|fuel xp|alkylat|motors[äa]gensprit|sonderkraftstoff", re.I)
_DRUM = re.compile(r"(2-?takt|zweitakt).{0,12}(200|208) ?l", re.I)
AUTHOR_READY_MIX = {"umb. blg. 4086 2-takt motoröl"}  # T14.1 item 30: Husqvarna XP Power 2-TA, a ready-mixed fuel
_NONCOMB2 = re.compile(r"zweitakt[öo]l|kettenhaft[öo]l|ketten[öo]l|s[äa]geketten[öo]l|rasenm[äa]her[öo]l|schal[öo]l|add ?blu\b", re.I)


def classify(raw: str, cpv_code: str, item_type: str, product_norm: str) -> str:
    """Fuel class of one row from its ledger text; the CPV code only breaks ties for empty texts."""
    t = str(raw)
    if _FEE.search(str(product_norm)):            # the card-fee segment of a split fuel line
        return "card_fee"
    if _GOODS.search(t):
        return "not_fuel"
    if _ALKYLATE.search(t) or _DRUM.search(t) or t.strip().lower() in AUTHOR_READY_MIX:
        return "alkylate"
    if (_NONCOMB.search(t) or _NONCOMB2.search(t)) and not _HEATOIL.search(t):
        return "not_combusted"
    if _HEATOIL.search(t):
        return "heating_oil"
    if _WOOD.search(t):
        return "pellets"
    if _LPG.search(t):
        return "lpg"
    d, p = bool(_DIESEL.search(t)), bool(_PETROL.search(t))
    if d and p:
        return "mixed_dp"
    if d:
        return "diesel"
    if p:
        return "petrol"
    if _MOTOR.search(t):
        return "motor_unspec"
    return "not_fuel"


# ---------------------------------------------------------------- stated quantities
_QTY = re.compile(r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)\s*(l|lt|ltr|liter|kg)\b", re.I)


def _num(s: str) -> float:
    if "," in s:                                   # German: 3.204,0 -> 3204.0 ; 22,50 -> 22.5
        return float(s.replace(".", "").replace(",", "."))
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):      # 3.200 -> 3200
        return float(s.replace(".", ""))
    return float(s)


def stated_quantity(raw: str) -> tuple[float, str] | None:
    """(amount, unit 'l' or 'kg') if the text states exactly one quantity, else None."""
    hits = _QTY.findall(str(raw))
    if len(hits) != 1:
        return None
    amount, unit = hits[0]
    unit = "kg" if unit.lower() == "kg" else "l"
    return _num(amount), unit


# ---------------------------------------------------------------- the estimate
def load_rows(output_dir: Path, dataset_dir: Path, muni: str) -> pd.DataFrame:
    tx = pd.read_excel(output_dir / f"{MUNIS[muni]}transactions_with_cpv.xlsx")
    cfg = json.loads((dataset_dir / f"Municipality{muni}.json").read_text(encoding="utf-8"))
    cost = cfg["columns"]["Cost"]
    year = cfg["columns"].get("Year", "Jahr")
    tx["eur"] = pd.to_numeric(tx[cost], errors="coerce").fillna(0.0)
    tx["year"] = pd.to_numeric(tx[year], errors="coerce").astype("Int64").astype(str)
    fuel_line = tx["raw_text"].astype(str).str.contains(_DIESEL.pattern + "|" + _MOTOR.pattern, case=False, regex=True)
    fee = tx["product_norm"].astype(str).str.contains("Kartengeb", case=False) & fuel_line
    sel = tx[(tx["item_type"] == "fuel") | fee].copy()
    sel["fuel_class"] = [classify(r, c, i, p) for r, c, i, p in
                         zip(sel["raw_text"], sel["cpv_code"], sel["item_type"], sel["product_norm"])]
    return sel


def estimate(sel: pd.DataFrame, par: dict, variant: dict | None = None) -> pd.DataFrame:
    """Adds litres/kg and t CO2e per row. variant: diesel_share_mixed, diesel_share_unspec, fee_as_fuel,
    price_factor (scales all prices), factor_set ('blend', 'fossil', 'rep0989')."""
    v = {"diesel_share_mixed": 0.5, "diesel_share_unspec": None, "fee_as_fuel": True,
         "price_factor": 1.0, "factor_set": "blend"} | (variant or {})
    df = sel.copy()
    price = par["price_eur_per_l"]
    fac = {k: d["value"] for k, d in par["factor_kg_co2e_per_unit"].items()}
    if v["factor_set"] == "fossil":
        fac.update({k: par["factor_fossil_kg_co2e_per_l"][k] for k in ("diesel", "petrol")})
    elif v["factor_set"] == "rep0989":
        for k, g in par["factor_rep0989_g_per_kwh"].items():
            if k in par["energy_kwh_per_l"]:
                fac[k] = g * par["energy_kwh_per_l"][k] / 1000.0

    # diesel share for unspecified motor fuel: the municipality's own EUR share among rows that name the fuel
    known = df[df.fuel_class.isin(["diesel", "petrol"])].groupby("fuel_class").eur.sum()
    ds_unspec = v["diesel_share_unspec"]
    if ds_unspec is None:
        ds_unspec = float(known.get("diesel", 0) / max(known.sum(), 1e-9))

    # pellet price (EUR/kg) from the ledger's own rows with stated kg; same for all years if a year has none
    pel = df[df.fuel_class == "pellets"].copy()
    q = pel.raw_text.map(stated_quantity)
    pel_kg = pel[q.map(lambda x: x is not None and x[1] == "kg")]
    pel_price = (pel_kg.eur.sum() / sum(stated_quantity(r)[0] * s for r, s in
                                        zip(pel_kg.raw_text, pel_kg.segment_share.fillna(1.0)))) if len(pel_kg) else np.nan

    out_q, out_unit, out_src, out_kg = [], [], [], []
    for r in df.itertuples():
        cls, eur, yr = r.fuel_class, r.eur, r.year
        share = r.segment_share if pd.notna(r.segment_share) else 1.0
        if cls == "card_fee":
            cls = "motor_unspec" if v["fee_as_fuel"] else "card_fee"
            if _DIESEL.search(str(r.raw_text)):
                cls = "diesel" if v["fee_as_fuel"] else "card_fee"
        mix = {"diesel": 1.0} if cls == "diesel" else {"petrol": 1.0} if cls in ("petrol", "alkylate") else \
              {"diesel": v["diesel_share_mixed"], "petrol": 1 - v["diesel_share_mixed"]} if cls == "mixed_dp" else \
              {"diesel": ds_unspec, "petrol": 1 - ds_unspec} if cls == "motor_unspec" else \
              {"heating_oil": 1.0} if cls == "heating_oil" else {"pellets": 1.0} if cls == "pellets" else \
              {"lpg": 1.0} if cls == "lpg" else {}
        st = stated_quantity(r.raw_text) if mix else None
        qty, kg, src = 0.0, 0.0, "excluded"
        if mix:
            unit_needed = "kg" if set(mix) <= {"pellets", "lpg"} else "l"
            if st and st[1] == unit_needed and eur > 0 and len(mix) == 1:
                qty = st[0] * share
                kg = qty * fac[next(iter(mix))]
                src = "stated"
            else:
                for f, w in mix.items():
                    if cls == "alkylate":
                        p = par["alkylate_price_eur_per_l"]["value"] * v["price_factor"]
                    elif f in price:
                        p = price[f][yr] * v["price_factor"]
                    elif f == "pellets":
                        p = pel_price * v["price_factor"]
                    else:
                        p = par["lpg_price_eur_per_kg"]["value"] * v["price_factor"]
                    qf = eur * w / p
                    qty += qf
                    kg += qf * fac[f]
                src = "price"
        out_q.append(qty); out_unit.append(("kg" if set(mix) <= {"pellets", "lpg"} else "l") if mix else "")
        out_src.append(src); out_kg.append(kg)
    df["quantity"] = out_q
    df["unit"] = out_unit
    df["quantity_source"] = out_src
    df["t_co2e"] = np.array(out_kg) / 1000.0
    df.attrs.update(diesel_share_unspec=ds_unspec, pellet_price=pel_price)
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("fuel_class").agg(rows=("eur", "size"), eur=("eur", "sum"), quantity=("quantity", "sum"),
                                     t_co2e=("t_co2e", "sum"))
    return g.sort_values("eur", ascending=False)


VARIANTS = {
    "base": {},
    "mixed_all_diesel": {"diesel_share_mixed": 1.0},
    "mixed_all_petrol": {"diesel_share_mixed": 0.0},
    "unspec_all_diesel": {"diesel_share_unspec": 1.0},
    "unspec_all_petrol": {"diesel_share_unspec": 0.0},
    "card_fee_split_as_in_pipeline": {"fee_as_fuel": False},
    "price_minus_10pct": {"price_factor": 0.9},
    "price_plus_10pct": {"price_factor": 1.1},
    "factors_fossil": {"factor_set": "fossil"},
    "factors_rep0989": {"factor_set": "rep0989"},
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--params", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    par = json.loads(a.params.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    summary_rows, js = [], {}
    for m in MUNIS:
        sel = load_rows(a.output, a.dataset, m)
        base = estimate(sel, par)
        base.drop(columns=[c for c in base.columns if c.startswith("Unnamed")]).to_csv(
            a.out / f"fuel_rows_{m}.csv", index=False)
        s = summarise(base)
        for cls, r in s.iterrows():
            summary_rows.append({"municipality": m, "fuel_class": cls, **r.to_dict()})
        comb = base[base.fuel_class.isin(COMBUSTED + ("card_fee",))]
        st = base[base.quantity_source == "stated"]
        js[m] = {
            "fuel_track_eur": round(float(base[base.item_type == "fuel"].eur.sum()), 2),
            "card_fee_segments_eur": round(float(base[base.fuel_class == "card_fee"].eur.sum()), 2),
            "combusted_eur": round(float(comb.eur.sum()), 2),
            "not_combusted_eur": round(float(base[base.fuel_class == "not_combusted"].eur.sum()), 2),
            "not_fuel_eur": round(float(base[base.fuel_class == "not_fuel"].eur.sum()), 2),
            "t_co2e": round(float(base.t_co2e.sum()), 2),
            "t_co2e_by_year": {y: round(float(v), 2) for y, v in base.groupby("year").t_co2e.sum().items()},
            "eur_with_stated_quantity": round(float(st.eur.sum()), 2),
            "diesel_share_unspec": round(base.attrs["diesel_share_unspec"], 4),
            "pellet_price_eur_per_kg": None if np.isnan(base.attrs["pellet_price"]) else round(base.attrs["pellet_price"], 4),
            "variants_t_co2e": {k: round(float(estimate(sel, par, v).t_co2e.sum()), 2) for k, v in VARIANTS.items()},
        }
    pd.DataFrame(summary_rows).to_csv(a.out / "fuel_summary.csv", index=False)
    (a.out / "fuel_summary.json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    print(json.dumps(js, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------- pre-run check (added to tools/prerun_checks.py)
def check_fuel(muni: str, est: pd.DataFrame, tx: pd.DataFrame, abc_tables: dict[str, pd.DataFrame],
               fee_max_share: float = 0.02):
    """Two results (name, status, summary, details), in the form of prerun_checks.Result.

    "fuel estimate <m>" FAILs if
      (a) the estimate does not cover the fuel track: EUR of the estimated rows != EUR of item_type 'fuel' rows plus the
          card-fee segments split off fuel lines (rows dropped or counted twice);
      (b) the fuel type contradicts the text: a row whose text names only diesel is not costed as diesel, or only
          petrol and not as petrol (the old state costed A's 'Diesel' lines under the petrol CPV code);
      (c) a combusted row with spend has no quantity or no emissions;
      (d) a fuel code (CPV division 09) appears in an ABC/XYZ table (fuels stay outside ABC/XYZ, Q7 a).
    "fuel track content <m>" WARNs on goods filed in the fuel track, on card-fee segments above fee_max_share of their
    line, and on rows outside the fuel track whose text states litres of diesel or petrol.
    """
    det, warn = [], []
    fuel_line = tx["raw_text"].astype(str).str.contains(_DIESEL.pattern + "|" + _MOTOR.pattern, case=False, regex=True)
    fee = tx["product_norm"].astype(str).str.contains("Kartengeb", case=False) & fuel_line
    expected = float(tx.loc[(tx["item_type"] == "fuel") | fee, "eur"].sum())
    got = float(est["eur"].sum())
    if abs(expected - got) > 0.01:
        det.append(f"(a) estimate covers EUR {got:,.2f}, fuel track + card-fee segments EUR {expected:,.2f}")
    t = est["raw_text"].astype(str)
    only_d = t.str.contains(_DIESEL) & ~t.str.contains(_PETROL) & est["fuel_class"].isin(["diesel", "petrol", "mixed_dp", "motor_unspec"])
    only_p = t.str.contains(_PETROL) & ~t.str.contains(_DIESEL) & est["fuel_class"].isin(["diesel", "petrol", "mixed_dp", "motor_unspec"])
    bad = est[(only_d & (est["fuel_class"] != "diesel")) | (only_p & ~est["fuel_class"].isin(["petrol", "alkylate"]))]
    if len(bad):
        det.append(f"(b) {len(bad)} rows / EUR {bad.eur.sum():,.0f} costed against their text, e.g. "
                   f"{bad.fuel_class.iloc[0]} for a {'diesel' if only_d.loc[bad.index[0]] else 'petrol'} text")
    comb = est[est["fuel_class"].isin(COMBUSTED) & (est["eur"] > 0)]
    nq = comb[(comb["quantity"] <= 0) | (comb["t_co2e"] <= 0)]
    if len(nq):
        det.append(f"(c) {len(nq)} combusted rows / EUR {nq.eur.sum():,.0f} without quantity or emissions")
    for name, tab in abc_tables.items():
        c = tab["cpv_code"].astype(str)
        if c.str.startswith("09").any():
            det.append(f"(d) {name}: {int(c.str.startswith('09').sum())} fuel codes (division 09) in an ABC/XYZ table")
    r1 = (f"fuel estimate {muni}", "FAIL" if det else "PASS",
          f"{len(est)} rows, EUR {got:,.0f}, {est['t_co2e'].sum():,.1f} t CO2e" if not det else f"{len(det)} problems", det)

    nf = est[est["fuel_class"] == "not_fuel"]
    if len(nf):
        warn.append(f"goods in the fuel track: {len(nf)} rows / EUR {nf.eur.sum():,.0f}")
    fs = est[(est["fuel_class"] == "card_fee") & (est["segment_share"].fillna(0) > fee_max_share)]
    if len(fs):
        warn.append(f"card-fee segments above {fee_max_share:.0%} of their line: {len(fs)} rows / EUR {fs.eur.sum():,.0f} "
                    f"(shares {fs.segment_share.min():.2f}-{fs.segment_share.max():.2f}); the estimate counts them as fuel")
    out = tx[(tx["item_type"] != "fuel") & ~fee]
    lit = out["raw_text"].astype(str).map(lambda s: bool(stated_quantity(s)) and bool(_DIESEL.search(s) or _PETROL.search(s))
                                          and not _GOODS.search(s) and not _NONCOMB.search(s) and not _NONCOMB2.search(s))
    if lit.any():
        warn.append(f"fuel outside the fuel track (stated litres of diesel/petrol): {int(lit.sum())} rows / "
                    f"EUR {out.loc[lit, 'eur'].sum():,.0f}")
    r2 = (f"fuel track content {muni}", "WARN" if warn else "PASS", f"{len(warn)} items" if warn else "clean", warn)
    return [r1, r2]


def run_checks(output_dir: Path, dataset_dir: Path, params: Path):
    par = json.loads(params.read_text(encoding="utf-8"))
    res = []
    for m, pre in MUNIS.items():
        sel = load_rows(output_dir, dataset_dir, m)
        est = estimate(sel, par)
        tx = pd.read_excel(output_dir / f"{pre}transactions_with_cpv.xlsx")
        cfg = json.loads((dataset_dir / f"Municipality{m}.json").read_text(encoding="utf-8"))
        tx["eur"] = pd.to_numeric(tx[cfg["columns"]["Cost"]], errors="coerce").fillna(0.0)
        abc = {p.name: pd.read_excel(p) for p in sorted((output_dir / pre.split("/")[0]).glob("*ABC*.xlsx"))}
        res += check_fuel(m, est, tx, abc, par.get("card_fee_max_share", 0.02))
    return res
