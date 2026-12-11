"""T10.2: draw a reproducible stratified random sample of goods rows for the author check (T10.3).

Usage: python validation_sample.py RUN_ROOT OUT_XLSX [--seed 20261210] [--per-cell 10]

RUN_ROOT is the pipeline folder of the final run (holds dataset-pipeline/ and Output/). Read-only on it.

Population, per municipality: the rows of Mun{X}_transactions_with_cpv.xlsx (one row per product after
splitting) with item_type capital_good or consumable and a positive amount. Fuels, services, unclassified
rows and credit notes are not in the population.

CO2 per row is computed with the rule of co2/bridge.py attach_co2_factors, applied to the single row:
mass basis (kg factor x mass) if the code has a kg factor and the row a mass; else the EUR factor of the
curator (unit EUR); else the derived per-EUR factor, capped at the run's co2_spend_intensity_cap. The factors
are those of the code in Mun{X}_capital_goods.xlsx / Mun{X}_consumables.xlsx. The script checks that the row
values add up to the category totals of the run.

Strata, per municipality: emission class E1/E2/E3 (rows sorted by CO2, cumulative share of the
municipality's goods emissions up to 50 %, up to 80 %, rest, rows without estimate in E3) crossed with spend
class S1/S2/S3 (same on the amount). Each non-empty cell gets min(N_h, per_cell) rows, drawn without
replacement with numpy's default_rng(seed). Weight w = N_h / n_h for population estimates; emission- or
spend-weighted accuracy uses w x CO2 or w x amount.

Writes: sheet 'sample' (data and empty verdict columns), 'strata' (N_h, n_h, CO2 and EUR per cell),
'instructions'. Prints aggregates only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("run_root")
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=20261210)
ap.add_argument("--per-cell", type=int, default=10)
a = ap.parse_args()
root = Path(a.run_root)
sys.path.insert(0, str(root))
from GreenProcureAnalyzer.config import Config  # noqa: E402

CAP = Config().co2_spend_intensity_cap
COST = {"A": "Rechnung Brutto", "B": "Betrag in Hauswährung"}
GOODS = ("capital_good", "consumable")
rng = np.random.default_rng(a.seed)


def num(v):
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def row_co2(r):
    f, eur, unit = num(r.co2_factor), num(r.co2_eur_factor), str(r.co2_unit or "")
    m, v = num(r.mass_g), num(r.amount_eur) or 0.0
    if f is not None and unit == "kg" and m and m > 0:
        return m / 1000 * f, "mass"
    if f is not None and unit == "EUR" and v > 0:
        return v * f, "eur_proxy"
    if eur is not None and v > 0:
        return (v * min(eur, CAP), "spend_capped" if CAP is not None and eur > CAP else "spend") if CAP is not None else (v * eur, "spend")
    return np.nan, "none"


def cls(x, cuts=(0.5, 0.8)):
    """Cumulative-share class of each value (largest first); NaN and 0 go to the last class."""
    x = x.fillna(0).clip(lower=0)
    order = x.sort_values(ascending=False, kind="mergesort")
    cum = order.cumsum() / order.sum()
    prev = cum.shift(fill_value=0)          # a row belongs to the class where its share starts
    c = pd.Series(3, index=order.index)
    c[prev < cuts[1]] = 2
    c[prev < cuts[0]] = 1
    c[order == 0] = 3
    return c.reindex(x.index)


rows, strata = [], []
for mu in "AB":
    out = root / f"Output/Municipality{mu}_2018_2022"
    t = pd.read_excel(out / f"Mun{mu}_transactions_with_cpv.xlsx")
    src = pd.read_excel(root / f"dataset-pipeline/Municipality{mu}.xlsx")
    fac = pd.concat([pd.read_excel(out / f"Mun{mu}_{k}.xlsx").assign(item_type=it)
                     for k, it in (("capital_goods", "capital_good"), ("consumables", "consumable"))])
    fcols = ["co2_activity", "co2_factor", "co2_unit", "co2_eur_factor", "co2_source"]
    fac["cpv_code"] = fac.cpv_code.astype(str)
    t["cpv_code"] = t.cpv_code.astype(str)
    g = t[t.item_type.isin(GOODS)].copy()
    g["amount_eur"] = pd.to_numeric(g[COST[mu]], errors="coerce")
    g["mass_g"] = pd.to_numeric(g["Menge (in Gramm)"], errors="coerce")
    fu = fac.drop_duplicates(["cpv_code", "item_type"])[["cpv_code", "item_type"] + fcols]  # tables are per year
    g = g.merge(fu, on=["cpv_code", "item_type"], how="left", validate="many_to_one")
    est = g.apply(row_co2, axis=1, result_type="expand")
    g["co2_kg"], g["co2_basis_row"] = est[0], est[1]
    # check against the run's category totals (all goods rows, credit notes included)
    tot_rows, tot_cat = g.co2_kg.sum(), fac.co2_estimate.sum()
    print(f"{mu}: goods rows {len(g)}, CO2 from rows {tot_rows/1000:,.1f} t, run categories {tot_cat/1000:,.1f} t "
          f"({100*(tot_rows/tot_cat-1):+.3f} %)")
    g["line_text_public"] = src["Text"].astype(str).reindex(g.split_parent.astype(int)).values
    g["municipality"] = mu
    pop = g[g.amount_eur > 0].copy()
    pop["E"] = cls(pop.co2_kg)
    pop["S"] = cls(pop.amount_eur)
    pop["stratum"] = mu + "-E" + pop.E.astype(str) + "S" + pop.S.astype(str)
    for h, grp in pop.groupby("stratum", sort=True):
        n = min(len(grp), a.per_cell)
        pick = grp.loc[rng.choice(grp.index.to_numpy(), size=n, replace=False)].copy()
        pick["weight"] = len(grp) / n
        rows.append(pick)
        strata.append({"stratum": h, "N_rows": len(grp), "n_sample": n, "weight": len(grp) / n,
                       "CO2_t": grp.co2_kg.sum() / 1000, "EUR": grp.amount_eur.sum()})
    print(f"{mu}: population {len(pop)} rows, EUR {pop.amount_eur.sum():,.0f}, CO2 {pop.co2_kg.sum()/1000:,.1f} t")

s = pd.concat(rows)
s = s.sort_values(["municipality", "stratum", "Buchungsdatum"]).reset_index(drop=True)
s.insert(0, "id", [f"V{i+1:03d}" for i in range(len(s))])
s["mass_kg"] = s.mass_g / 1000
keep = {
    "id": "id", "municipality": "municipality", "stratum": "stratum", "weight": "weight",
    "Buchungsdatum": "booking_date", "line_text_public": "line_text", "raw_text": "product_text",
    "segment_share": "share_of_line", "amount_eur": "amount_eur",
    "cpv_code": "cpv_code", "cpv_label": "cpv_label", "tier": "cpv_source", "confidence": "cpv_confidence",
    "item_type": "durability", "weight_method": "mass_basis", "weight_source": "mass_source", "mass_kg": "mass_kg",
    "co2_activity": "material_activity", "co2_factor": "factor", "co2_unit": "factor_unit",
    "co2_eur_factor": "factor_per_eur", "co2_basis_row": "co2_basis", "co2_kg": "co2_kg",
}
sheet = s[list(keep)].rename(columns=keep)
for c in ("CPV_right (y/n/partly)", "CPV_correct_code", "mass_plausible (y/n/?)", "mass_better_kg",
          "material_right (y/n/partly)", "material_better", "comment"):
    sheet[c] = ""
st = pd.DataFrame(strata)
instr = pd.DataFrame({"text": [
    "Validation sample T10.2 (decisions/claim_scope_sheet.md Q4a). One row per product after splitting a booking line.",
    f"Drawn by validation_sample.py, seed {a.seed}, up to {a.per_cell} rows per stratum; final run commit 5f98237.",
    "Strata per municipality: E1/E2/E3 = rows carrying the first 50 %, the next 30 % and the rest of the goods CO2; "
    "S1/S2/S3 the same for spend. 'weight' = rows in the stratum / rows drawn.",
    "line_text = booking text in the public data set; product_text = the part of the line this row stands for.",
    "cpv_source: lookup = curated seed table, token = lexical match on the CPV codebook, llm = local language model "
    "(answers cached from the run). mass_basis: stated_mass = mass in the text, count_x_unit_mass = count times a "
    "unit mass, spend_div_price / spend_div_observed_price = amount divided by a price per kg, none = no mass.",
    "Please mark: CPV_right (y / n / partly = right division, wrong detail) and, if not y, the right code or words; "
    "mass_plausible (y / n / ? = cannot judge) and, if n, a better mass in kg; material_right (is the material or "
    "ecoinvent activity right for the product?) and, if not, the better material. comment is free.",
    "Factor values come from ecoinvent 3.8 (licensed): this sheet stays inside the project.",
]})
with pd.ExcelWriter(a.out) as w:
    sheet.to_excel(w, sheet_name="sample", index=False)
    st.to_excel(w, sheet_name="strata", index=False)
    instr.to_excel(w, sheet_name="instructions", index=False)
print(f"sample: {len(sheet)} rows ({(sheet.municipality=='A').sum()} A, {(sheet.municipality=='B').sum()} B), "
      f"{len(st)} strata -> {a.out}")

# layout for the checker: frozen header, widths, verdict columns highlighted
from openpyxl import load_workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402

wb = load_workbook(a.out)
ws = wb["sample"]
ws.freeze_panes = "C2"
wide = {"line_text": 40, "product_text": 32, "cpv_label": 30, "material_activity": 50, "comment": 40,
        "CPV_correct_code": 18, "material_better": 30}
fill = PatternFill("solid", fgColor="FFF2CC")
for cell in ws[1]:
    cell.font = Font(bold=True)
    cell.alignment = Alignment(wrap_text=True, vertical="top")
    col = cell.column_letter
    ws.column_dimensions[col].width = wide.get(cell.value, 14)
    if cell.value in sheet.columns[-7:]:
        for c in ws[col]:
            c.fill = fill
for r in ws.iter_rows(min_row=2):
    for c in r:
        c.alignment = Alignment(wrap_text=True, vertical="top")
wb["instructions"].column_dimensions["A"].width = 140
wb.save(a.out)
