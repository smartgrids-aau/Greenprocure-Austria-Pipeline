"""Every number, table and figure of the manuscript from one finished run (T9.10).

usage: python code/tools/paper_outputs.py RUN_ROOT FUEL_DIR --out OUT [--manuscript TEX ...]

RUN_ROOT  the repository folder of the run (holds Output/, dataset-pipeline/, GreenProcureAnalyzer/, code/);
          only read, never written (the final run folder is read-only).
FUEL_DIR  the output folder of code/tools/fuel_estimate.py for the same run (fuel_summary.json/.csv).
OUT       receives numbers.json, numbers.tex (one LaTeX macro per number), tables/*.tex,
          figures/*.png, coverage.txt and, with --manuscript, the check that every number of the
          manuscript has an entry.

Each entry of numbers.json names the file and column(s) it is computed from ("source") and how
("how"). "draft" is the value as the manuscript of 9 Dec 2026 prints it (working run 21 Oct 2026),
so the text can be updated entry by entry. Entries the outputs cannot give have "status": "static"
(a method constant or a fact of the review, with its source document) or "status": "open".
Aggregates only: no booking text is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

MUNIS = ("A", "B")
N: dict[str, dict] = {}


# ---------------------------------------------------------------- helpers
def put(key, value, unit, source, how, draft=None, fmt="0", note=None, status="computed"):
    """Register one number. fmt: '0' integer with thousands separator, '1'/'2'/'3' decimals, 's' text."""
    if isinstance(value, (np.integer,)):
        value = int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        tex = "??"
    elif fmt == "s":
        tex = str(value)
    elif fmt == "0":
        tex = f"{value:,.0f}"
    else:
        tex = f"{value:,.{int(fmt)}f}"
    e = {"value": value, "unit": unit, "tex": tex, "source": source, "how": how, "status": status}
    if draft is not None:
        e["draft"] = draft
    if note:
        e["note"] = note
    assert re.fullmatch(r"[A-Za-z]+", key), key
    N[key] = e
    return value


def static(key, value, unit, source, draft=None, fmt="0", note=None):
    return put(key, value, unit, source, "fixed: not computed from the run outputs", draft, fmt, note, "static")


def kg_t(x):
    return float(x) / 1000.0


class Cfg:
    """Stands in for GreenProcureAnalyzer.config.CONFIG in paper_figures (paths only)."""
    output_dir = "Output"
    dataset_dir = "dataset-pipeline"

    def __init__(self, root: Path):
        self.root = root

    def resolve(self, p):
        p = Path(p)
        return p if p.is_absolute() else self.root / p


# ---------------------------------------------------------------- English labels for the tables
EN_EXTRA = {
    "Straßenmarkierungsfarbe": "Road-marking materials",
    "Register, Rechnungsbücher, Ordner, Formulare und anderes bedrucktes Büromaterial aus Papier oder Pappe":
        "Ledgers, binders and forms",
    "Körnungen, Splitt, Steinmehl, Kiesel, Kies, Schotter und Kleinschlag, Steingemische, Kiessandgemische und andere Aggregate":
        "Crushed stone and grit",
    "Rohrleitungen, Rohrleitungssysteme, Leitungen, Ummantelungen, Rohre und zugehörige Artikel":
        "Pipelines and piping systems",
    "Schutz- und Sicherheitskleidung": "Protective and safety clothing",
    "Wörterbücher, kartografische Erzeugnisse, Notenhefte und andere Bücher": "Maps and other books",
    "Weihnachtskarten": "Greeting cards",
    "Grußkarten": "Greeting cards",
    "Eisen": "Cast iron",
    "Eisenchlorid": "Iron(II) chloride",
    "Flockungsmittel": "Polymer flocculant",
    "Schieber": "Gate valves",
    "Kunststoffstäbe": "Plastic rods",
    "Papierhandtücher": "Paper towels",
}

# CPV codes the text names, with a short key for the macros
CODES = {
    "Salt": "34927100-2", "Floc": "24958200-6", "Pac": "24312123-2", "Fecl": "24312122-5",
    "Binliners": "19640000-4", "Ledgers": "22800000-8", "Plants": "03441000-3", "Marking": "44811000-8",
    "Grit": "14212000-0", "Cards": "22321000-6", "Signs": "34992300-0", "Castiron": "14711000-8",
    "Meters": "38421100-3", "Led": "31712341-2", "Pipelines": "44160000-9", "Chains": "44540000-7",
    "Protclothing": "18143000-3", "Aluminium": "14721000-1", "Maps": "22114000-2",
}
WATER_CHEM = ("24958200-6", "24312123-2", "24312122-5")

# Table tab:factors: category, composition (method text, Step 7), CPV code whose factor is applied
FACTOR_ROWS = [
    ("Aluminium", "100 \\% wrought aluminium", "14721000-1"),
    ("Helmets", "50 \\% polycarbonate, 30 \\% packaging film, 20 \\% polystyrene foam", "18444110-7"),
    ("Work trousers", "78 \\% cotton fibre, 22 \\% polyester fibre", "18234000-8"),
    ("Protective clothing", "100 \\% polyester fibre", "18143000-3"),
    ("Polyethylene bin liners", "100 \\% low-density polyethylene packaging film", "19640000-4"),
    ("Reusable gloves", "100 \\% latex", "18424000-7"),
    ("Cast iron", "100 \\% cast iron", "14711000-8"),
    ("Printed books", "70 \\% coated woodfree paper, 20 \\% printing ink, 10 \\% adhesive", "22110000-4"),
    ("Polymer flocculant", "emulsion: 40 \\% polyacrylamide, 28 \\% white spirit, 6 \\% surfactant, water", "24958200-6"),
    ("Polyaluminium chloride", "liquid, 9 \\% Al (0.335 $\\times$ ecoinvent PAC)", "24312123-2"),
    ("Ornamental plants", "30 \\% heated-greenhouse tomato, 60 \\% peat, 10 \\% polypropylene", "03441000-3"),
    ("De-icing salt", "100 \\% sodium chloride", "34927100-2"),
    ("Iron(II) chloride", "100 \\% iron(II) chloride", "24312122-5"),
    ("Concrete", "concrete, 25~MPa, 2,400~kg/m$^3$", "44114000-2"),
    ("Crushed stone and grit", "60 \\% gravel, 30 \\% sand, 10 \\% limestone", "14212000-0"),
]
FACTOR_DRAFT = {}   # draft factors of tab:factors are not published (licence decision D1)
STEEL = "14622000-7"   # "low-alloyed steel" of the intensity paragraph


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tex_esc(s: str) -> str:
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


# ---------------------------------------------------------------- per municipality
def municipality(root: Path, m: str, en, out_lists: dict):
    O = root / "Output" / f"Municipality{m}_2018_2022"
    p = lambda n: O / f"Mun{m}_{n}"
    rel = lambda n: f"Output/Municipality{m}_2018_2022/Mun{m}_{n}"
    cfgj = json.loads((root / "dataset-pipeline" / f"Municipality{m}.json").read_text(encoding="utf-8"))
    cost = cfgj["columns"]["Cost"]
    tx = pd.read_excel(p("transactions_with_cpv.xlsx"))
    tx["v"] = pd.to_numeric(tx[cost], errors="coerce")
    met = pd.read_excel(p("pipeline_metrics.xlsx")).set_index("metric")["value"]
    cons = pd.read_excel(p("consumables.xlsx"))
    cap = pd.read_excel(p("capital_goods.xlsx"))
    fuels = pd.read_excel(p("fuels.xlsx"))
    abc = pd.read_excel(p("ABC_CO2.xlsx"))
    abck = pd.read_excel(p("ABC_CO2_capital.xlsx"))
    spend = pd.read_excel(p("ABC_spend.xlsx"))
    xyz = pd.read_excel(p("XYZ.xlsx"))
    TX = rel("transactions_with_cpv.xlsx")
    d = {"A": {}, "B": {}}  # draft values per municipality, filled below where the text has one
    draft = lambda a, b: a if m == "A" else b

    # --- records (tab:descriptives)
    put(f"ledgerLines{m}", int(met["raw_rows_loaded"]), "lines", rel("pipeline_metrics.xlsx") + " metric=raw_rows_loaded",
        "rows read from the export", draft("7,401", "1,862"))
    put(f"ledgerLinesPositive{m}", tx.split_parent.nunique(), "lines", TX + " split_parent",
        "ledger lines with positive cost (distinct split_parent)",
        note="rows_dropped_negative_cost = %s" % met["rows_dropped_negative_cost"])
    put(f"rowsSplit{m}", len(tx), "rows", TX, "rows after splitting multi-product lines", draft("10,025", "2,489"))
    put(f"totalEur{m}", tx.v.sum(), "EUR", f"{TX} {cost}", "sum of the cost column", draft("1,851,382", "454,740"))
    by_type = tx.groupby("item_type").v.sum()
    rows_type = tx.item_type.value_counts()
    for it, k in (("consumable", "Cons"), ("capital_good", "Cap"), ("fuel", "Fuel"), ("service", "Service"),
                  ("unclassified", "Unclassified")):
        put(f"eurType{k}{m}", float(by_type.get(it, 0.0)), "EUR", f"{TX} {cost}, item_type={it}", "sum")
        put(f"rowsType{k}{m}", int(rows_type.get(it, 0)), "rows", f"{TX} item_type={it}", "count")
    N[f"eurTypeService{m}"]["draft"] = draft("42,048", "23,932")
    put(f"nCatCons{m}", len(abc), "categories", rel("ABC_CO2.xlsx"), "rows (CPV codes with an emission estimate)",
        draft("460", "228"))
    put(f"nCatCap{m}", len(abck), "categories", rel("ABC_CO2_capital.xlsx"), "rows", draft("638", "307"))
    put(f"nCat{m}", len(abc) + len(abck), "categories", "ABC_CO2 + ABC_CO2_capital", "rows, both tracks",
        draft("1,098", "535"))

    # --- tracks (tab:tracks)
    g = pd.concat([cons.assign(track="consumables"), cap.assign(track="capital_goods")])
    est_mask = g.co2_basis != "none"
    for t, df, a, k, dr in (("consumables", cons, abc, "Cons", draft(("710,579", "302,001", "97.1", "302.0"),
                                                                     ("148,748", "99,273", "99.3", "99.3"))),
                            ("capital_goods", cap, abck, "Cap", draft(("641,007", "83,589", "99.7", "83.6"),
                                                                      ("180,619", "18,504", "99.7", "18.5")))):
        f = rel(f"{t}.xlsx")
        e = df.loc[df.co2_basis != "none", "total_value"].sum()
        put(f"eurEst{k}{m}", e, "EUR", f"{f} total_value where co2_basis != none",
            "expenditure with an emission estimate", dr[0],
            note=f"equals sum of {('ABC_CO2' if k == 'Cons' else 'ABC_CO2_capital')}.total_value: "
                 f"{abs(e - a.total_value.sum()) < 1}")
        put(f"eurGoods{k}{m}", df.total_value.sum(), "EUR", f"{f} total_value", "all expenditure of the track")
        put(f"em{k}{m}", a.total_co2_kg.sum(), "kg CO2e", rel(("ABC_CO2" if k == "Cons" else "ABC_CO2_capital") + ".xlsx")
            + " total_co2_kg", "sum", dr[1])
        put(f"em{k}T{m}", kg_t(a.total_co2_kg.sum()), "t CO2e", "as em" + k + m, "kg / 1000", dr[3], fmt="1")
        put(f"cov{k}{m}", float(a.co2_coverage_eur_pct.iloc[0]), "%", rel(("ABC_CO2" if k == "Cons" else "ABC_CO2_capital")
            + ".xlsx") + " co2_coverage_eur_pct", "share of the track's expenditure with an estimate", dr[2], fmt="1")
    tot = abc.total_co2_kg.sum() + abck.total_co2_kg.sum()
    put(f"emGoodsT{m}", kg_t(tot), "t CO2e", "ABC_CO2 + ABC_CO2_capital total_co2_kg", "sum / 1000",
        draft("385.6", "117.8"), fmt="1")
    ge, gt = g.loc[est_mask, "total_value"].sum(), g.total_value.sum()
    put(f"eurGoods{m}", gt, "EUR", "consumables + capital_goods total_value", "goods with a CPV code",
        draft("1,374,463", "331,045"))
    put(f"eurGoodsEst{m}", ge, "EUR", "consumables + capital_goods total_value where co2_basis != none", "sum",
        draft("1,351,586", "329,367"))
    put(f"covGoods{m}", 100 * ge / gt, "%", "eurGoodsEst / eurGoods", "ratio", draft("98.3", "99.5"), fmt="1")
    fv = fuels.total_value.sum()
    put(f"eurFuels{m}", fv, "EUR", rel("fuels.xlsx") + " total_value", "fuel track", draft("301,087", "89,768"))
    put(f"covWithFuels{m}", 100 * ge / (gt + fv), "%", "eurGoodsEst / (eurGoods + eurFuels)", "ratio",
        draft("80.7", "78.3"), fmt="1")
    put(f"shareEmCons{m}", 100 * abc.total_co2_kg.sum() / tot, "%", "ABC_CO2 / (ABC_CO2 + capital) total_co2_kg",
        "consumables' share of goods emissions", fmt="0")
    put(f"shareEurCons{m}", 100 * abc.total_value.sum() / (abc.total_value.sum() + abck.total_value.sum()), "%",
        "ABC_CO2 / (ABC_CO2 + capital) total_value", "consumables' share of expenditure with estimate", fmt="0")

    # --- without estimate, without CPV, services, no-product lines
    cat = g.groupby(["track", "cpv_code"]).agg(eur=("total_value", "sum"),
                                               none=("co2_basis", lambda s: (s == "none").all()),
                                               div=("cpv_division", "first"))
    no = cat[cat.none]
    put(f"noEstCat{m}", len(no), "categories", "consumables/capital_goods: codes with co2_basis = none in every row",
        "count", draft("33", "17"))
    put(f"noEstEur{m}", no.eur.sum(), "EUR", "same, total_value", "sum", draft("22,877", "1,678"))
    food = no[no["div"].astype(str).str.zfill(2).str[:2] == "15"].eur.sum()
    put(f"noEstFoodEur{m}", food, "EUR", "same, cpv_division 15 (food and drinks)", "sum", draft("18,459", None))
    un = tx[tx.item_type == "unclassified"]
    put(f"noCpvEur{m}", un.v.sum(), "EUR", f"{TX} {cost}, item_type=unclassified", "goods without a CPV code",
        draft("109,503", "25,134"))
    put(f"noCpvRows{m}", len(un), "rows", f"{TX} item_type=unclassified", "count", draft("776", "218"))
    post = un[un.raw_text.astype(str).str.contains(r"porto|postgeb|briefmarke|frankier", case=False, regex=True)].v.sum()
    put(f"noCpvPostageEur{m}", post, "EUR", f"{TX} raw_text matching porto|postgeb|briefmarke|frankier, item_type=unclassified",
        "sum (pattern on the booking text, aggregate only)", draft("51,799", None))
    put(f"noCpvApprox{m}", round(un.v.sum(), -3), "EUR", f"noCpvEur{m}", "rounded to thousands (Threats)",
        draft("59,000", "15,000"))
    un2 = tx[tx.tier == "uninformative"]
    put(f"noProductEur{m}", un2.v.sum(), "EUR", f"{TX} tier=uninformative", "lines that name no product",
        draft("33,325", "318"))
    put(f"noProductRows{m}", len(un2), "rows", f"{TX} tier=uninformative", "count", draft("242", "3"))

    # --- mass basis, cap
    sp = g[g.co2_basis == "spend"]
    put(f"maxSpendIntensity{m}", float((sp.co2_estimate / sp.total_value).max()) if len(sp) else 0.0,
        "kg CO2e/EUR", "consumables/capital_goods co2_estimate / total_value where co2_basis = spend",
        "maximum", draft("2.5", "2.5"), fmt="1")
    for b, k in (("eur_proxy", "EurProxy"), ("mass+spend", "MassSpend")):
        sb = g[g.co2_basis == b]
        put(f"maxIntensity{k}{m}", float((sb.co2_estimate / sb.total_value).max()) if len(sb) else 0.0, "kg CO2e/EUR",
            f"consumables/capital_goods co2_estimate / total_value where co2_basis = {b}", "maximum", fmt="1",
            note="mass+spend rows mix a mass-based and a spend-based part" if b == "mass+spend" else None)
    put(f"spendCappedRows{m}", int((g.co2_basis == "spend_capped").sum()), "rows",
        "consumables/capital_goods co2_basis = spend_capped", "count")
    for b in ("mass", "mass+spend", "eur_proxy", "spend", "none"):
        k = {"mass": "Mass", "mass+spend": "MassSpend", "eur_proxy": "EurProxy", "spend": "Spend", "none": "None"}[b]
        put(f"basisRows{k}{m}", int((g.co2_basis == b).sum()), "rows (CPV x period)",
            "consumables/capital_goods co2_basis", "count")

    # --- concentration
    s = cat.join(g.groupby(["track", "cpv_code"]).co2_estimate.sum().rename("co2")).co2.sort_values(ascending=False)
    cs = s.cumsum() / s.sum()
    put(f"codesNinetyFive{m}", int((cs < .95).sum() + 1), "codes", "consumables/capital_goods co2_estimate by (track, code)",
        "codes carrying 95 % of goods emissions")
    put(f"codesNinetySeven{m}", int((cs < .97).sum() + 1), "codes", "same", "codes carrying 97 % of goods emissions",
        note="the review of factors covered the 120 codes carrying 97 % in the working run (static: reviewCodes)")
    both = pd.concat([abc.assign(track="c"), abck.assign(track="k")])
    se = both.total_co2_kg.sort_values(ascending=False)
    cum = 100 * se.cumsum() / se.sum()
    n80 = int(np.searchsorted(cum.values, 80) + 1)
    put(f"paretoEmN{m}", n80, "categories", "ABC_CO2 + ABC_CO2_capital total_co2_kg, pooled",
        "categories carrying 80 % of emissions (as fig_abc_pareto)", draft("14", "4"))
    put(f"paretoN{m}", len(se), "categories", "same", "categories pooled", draft("1,098", "535"))
    sv = both.total_value.sort_values(ascending=False)
    cumv = 100 * sv.cumsum() / sv.sum()
    put(f"paretoEurN{m}", int(np.searchsorted(cumv.values, 80) + 1), "categories",
        "ABC_CO2 + ABC_CO2_capital total_value, pooled", "categories carrying 80 % of expenditure (same codes)",
        note="asked for by the Note in Evaluation (T9.10)")

    # --- classes
    for lab, df, col, k in (("consumables, emissions", abc, "ABC_CO2", "ClsCons"),
                            ("investment goods, emissions", abck, "ABC_CO2", "ClsCap"),
                            ("consumables, expenditure", spend, "ABC", "ClsSpend")):
        vc = df[col].value_counts()
        for c in "ABC":
            put(f"n{k}{c}{m}", int(vc.get(c, 0)), "categories", f"{rel('ABC_CO2.xlsx' if k == 'ClsCons' else 'ABC_CO2_capital.xlsx' if k == 'ClsCap' else 'ABC_spend.xlsx')} {col}",
                f"count of class {c} ({lab})")
    for c, dr in zip("ABC", (draft("2", "1"), draft("4", "0"), draft("454", "227"))):
        N[f"nClsCons{c}{m}"]["draft"] = dr
    ax = abc[["cpv_code", "cpv_label", "total_co2_kg", "total_value", "ABC_CO2"]].merge(
        xyz[["cpv_code", "XYZ"]], on="cpv_code", how="left").merge(spend[["cpv_code", "ABC"]], on="cpv_code", how="left")
    ct = pd.crosstab(ax.ABC_CO2, ax.XYZ).reindex(index=list("ABC"), columns=list("XYZ"), fill_value=0)
    for a_ in "ABC":
        for x_ in "XYZ":
            put(f"abcxyz{a_}{x_}{m}", int(ct.loc[a_, x_]), "categories", "ABC_CO2.ABC_CO2 x XYZ.XYZ (cpv_code)",
                "consumable categories in the cell")
    ct2 = pd.crosstab(ax.ABC_CO2, ax.ABC).reindex(index=list("ABC"), columns=list("ABC"), fill_value=0)
    for a_ in "ABC":
        for b_ in "ABC":
            put(f"emspend{a_}{b_}{m}", int(ct2.loc[a_, b_]), "categories",
                "ABC_CO2.ABC_CO2 x ABC_spend.ABC (cpv_code)", f"emission class {a_}, expenditure class {b_}")
    hot = ax[(ax.ABC == "C") & ax.ABC_CO2.isin(["A", "B"])]
    put(f"hotCount{m}", len(hot), "categories", "same", "expenditure class C with emission class A or B", draft("0", "0"))
    out_lists[f"consumables_classA_B_{m}"] = {
        "source": "ABC_CO2.xlsx (ABC_CO2, total_co2_kg, total_value) + XYZ.xlsx (XYZ) + ABC_spend.xlsx (ABC)",
        "rows": [{"cpv_code": r.cpv_code, "label_en": en(r.cpv_label), "kg": float(r.total_co2_kg),
                  "eur": float(r.total_value), "ABC_CO2": r.ABC_CO2, "XYZ": r.XYZ, "ABC_spend": r.ABC}
                 for r in ax[ax.ABC_CO2.isin(["A", "B"])].itertuples()]}
    capx = abck.merge(xyz[["cpv_code", "XYZ"]], on="cpv_code", how="left")
    out_lists[f"investment_classA_B_{m}"] = {
        "source": "ABC_CO2_capital.xlsx (ABC_CO2, total_co2_kg, total_value); XYZ.xlsx covers consumables only",
        "rows": [{"cpv_code": r.cpv_code, "label_en": en(r.cpv_label), "kg": float(r.total_co2_kg),
                  "eur": float(r.total_value), "ABC_CO2": r.ABC_CO2}
                 for r in capx[capx.ABC_CO2.isin(["A", "B"])].itertuples()]}

    # XYZ: which standard deviation? recompute the CV of yearly expenditure per code
    cy = tx[tx.item_type == "consumable"].groupby(["cpv_code", "Jahr"]).v.sum().unstack(fill_value=0.0)
    years = sorted(int(y) for y in tx["Jahr"].dropna().unique())
    cy = cy.reindex(columns=years, fill_value=0.0)
    chk = xyz.set_index("cpv_code").join(pd.DataFrame({
        "cv0": cy.std(axis=1, ddof=0) / cy.mean(axis=1), "cv1": cy.std(axis=1, ddof=1) / cy.mean(axis=1)}), how="inner")
    e0 = float((chk.cov_value - chk.cv0).abs().median())
    e1 = float((chk.cov_value - chk.cv1).abs().median())
    put(f"xyzDdof{m}", 0 if e0 < e1 else 1, "ddof", rel("XYZ.xlsx") + " cov_value vs yearly sums from " + TX,
        f"recomputed CV with ddof 0 / 1, median abs. difference {e0:.4f} / {e1:.4f}; n_periods = "
        f"{int(xyz.n_periods.iloc[0])}", note="manuscript says sample SD; Note says population SD")

    # --- named categories of the text
    allc = pd.concat([abc.assign(track="consumables", cls=abc.ABC_CO2), abck.assign(track="investment", cls=abck.ABC_CO2)])
    allc = allc.set_index("cpv_code")
    for short, code in CODES.items():
        if code not in allc.index:
            continue
        r = allc.loc[code]
        f = "ABC_CO2.xlsx" if r.track == "consumables" else "ABC_CO2_capital.xlsx"
        put(f"kg{short}{m}", r.total_co2_kg, "kg CO2e", f"{rel(f)} total_co2_kg, cpv_code={code}", "value")
        put(f"t{short}{m}", kg_t(r.total_co2_kg), "t CO2e", f"{rel(f)} total_co2_kg, cpv_code={code}", "kg/1000", fmt="1")
        put(f"eur{short}{m}", r.total_value, "EUR", f"{rel(f)} total_value, cpv_code={code}", "value")
        put(f"cls{short}{m}", r.cls, "class", f"{rel(f)} ABC_CO2, cpv_code={code}", "value", fmt="s")
        trk_tot = (abc if r.track == "consumables" else abck).total_co2_kg.sum()
        put(f"shareTrack{short}{m}", 100 * r.total_co2_kg / trk_tot, "%", f"{rel(f)} total_co2_kg", "share of its track", fmt="0")
        put(f"shareGoods{short}{m}", 100 * r.total_co2_kg / tot, "%", "ABC_CO2 + capital total_co2_kg",
            "share of goods emissions", fmt="0")
        put(f"intensity{short}{m}", r.total_co2_kg / r.total_value if r.total_value else None, "kg CO2e/EUR",
            f"{rel(f)} total_co2_kg / total_value", "ratio", fmt="2")
    wc = allc.loc[[c for c in WATER_CHEM if c in allc.index]].total_co2_kg.sum()
    put(f"tWaterChem{m}", kg_t(wc), "t CO2e", "ABC_CO2 total_co2_kg, codes " + ", ".join(WATER_CHEM), "sum / 1000",
        draft("98.3", None), fmt="1")
    put(f"shareWaterChem{m}", 100 * wc / abc.total_co2_kg.sum(), "%", "same / ABC_CO2 total_co2_kg", "share of consumables",
        fmt="0")
    if f"intensityMeters{m}" in N:
        N[f"intensityMeters{m}"]["draft"] = "0.1" if m == "B" else None
    sec = abc.sort_values("total_co2_kg", ascending=False).iloc[1]
    put(f"kgSecondCons{m}", sec.total_co2_kg, "kg CO2e", rel("ABC_CO2.xlsx") + " total_co2_kg, rank 2",
        f"second consumable ({sec.cpv_code})", note="B: 'no other consumable exceeds 2.5 tonnes'")
    # drafts of the named values (manuscript 9 Dec)
    dmap = {"A": {"kgSalt": "110,660", "eurSalt": "63,659", "shareTrackSalt": "37", "kgFloc": "67,882", "eurFloc": "120,677",
                  "kgPac": "17,212", "kgFecl": "13,161", "kgBinliners": "24,666", "kgLedgers": "11,094",
                  "kgPlants": "9,061", "eurPlants": "53,191", "kgMarking": "8,791", "kgSigns": "18,892",
                  "kgCastiron": "10,999", "eurMeters": "119,082", "kgMeters": "4,783", "kgLed": "4,632",
                  "kgPipelines": "3,586", "tSalt": "110.7", "tFloc": "67.9", "tPac": "17.2", "tFecl": "13.2",
                  "tSigns": "18.9", "tCastiron": "11.0", "tMeters": "4.8"},
            "B": {"kgSalt": "86,482", "eurSalt": "47,677", "shareTrackSalt": "87", "shareGoodsSalt": "73",
                  "kgLedgers": "2,390", "kgBinliners": "2,365", "kgGrit": "1,811", "kgCards": "1,139",
                  "kgSigns": "4,643", "kgMeters": "2,266", "kgChains": "1,824", "kgProtclothing": "1,485",
                  "kgLed": "1,174", "kgAluminium": "952", "eurAluminium": "986", "tSalt": "86.5",
                  "intensityAluminium": "1"}}[m]
    for k, v in dmap.items():
        if k + m in N:
            N[k + m]["draft"] = v

    # --- top tables
    for t, df, n in (("consumables", abc, "ABC_CO2.xlsx"), ("investment", abck, "ABC_CO2_capital.xlsx")):
        top = df.nlargest(8, "total_co2_kg")
        out_lists[f"top8_{t}_{m}"] = {"source": f"{rel(n)} cpv_code, cpv_label, total_value, total_co2_kg (nlargest 8)",
                                      "rows": [{"cpv_code": r.cpv_code, "label_de": r.cpv_label, "label_en": en(r.cpv_label),
                                                "eur": float(r.total_value), "kg": float(r.total_co2_kg),
                                                "ABC_CO2": r.ABC_CO2} for r in top.itertuples()]}
    top10 = both.nlargest(10, "total_co2_kg")
    out_lists[f"top10_pooled_{m}"] = {"source": "ABC_CO2 + ABC_CO2_capital (fig_top_categories)",
                                      "rows": [{"cpv_code": r.cpv_code, "label_en": en(r.cpv_label),
                                                "track": "consumables" if r.track == "c" else "investment",
                                                "kg": float(r.total_co2_kg)} for r in top10.itertuples()]}

    # factors (by code, either municipality)
    fac = g.dropna(subset=["co2_factor"]).groupby("cpv_code").agg(f=("co2_factor", "first"), u=("co2_unit", "first"),
                                                                  a=("co2_activity", "first"))
    return {"tx": tx, "cost": cost, "abc": abc, "abck": abck, "fac": fac, "tot": tot, "spend": spend}


# ---------------------------------------------------------------- durability shares (Step 6)
def durability(root: Path, res):
    dj = json.loads((root / "dataset-pipeline" / "cpv_durability.json").read_text(encoding="utf-8"))["entries"]
    ov = json.loads((root / "dataset-pipeline" / "cpv_durability_overrides.json").read_text(encoding="utf-8"))["entries"]
    static("durMapCodes", len(dj), "codes", "dataset-pipeline/cpv_durability.json entries", "1,343")
    put("durSeedCodes", sum(1 for v in dj.values() if v.get("source") == "seed:warentypen"), "codes",
        "dataset-pipeline/cpv_durability.json entries with source=seed:warentypen", "count", "165")
    put("durOverrideCodes", len(ov), "codes", "dataset-pipeline/cpv_durability_overrides.json entries", "count")

    def src(code):
        if code in ov:
            return "checked"
        r = dj.get(code)
        if r is None:
            return "default"
        return {"seed:warentypen": "seeded", "human:curated": "checked"}.get(r.get("source"), "model")

    eur = {"seeded": 0.0, "checked": 0.0, "model": 0.0, "default": 0.0}
    dflt = {}
    for m in MUNIS:
        tx = res[m]["tx"]
        gtx = tx[tx.item_type.isin(["consumable", "capital_good"])]
        for code, v in gtx.groupby("cpv_code").v.sum().items():
            eur[src(str(code))] += v
            if src(str(code)) == "default":
                dflt[str(code)] = dflt.get(str(code), 0.0) + v
    t = sum(eur.values())
    how = ("goods expenditure of both municipalities (transactions item_type consumable/capital_good) by the source of "
           "its code's class: overrides and human:curated = checked, seed:warentypen = seeded, llm:draft = model, "
           "no entry = default (consumable)")
    put("durShareSeededChecked", 100 * (eur["seeded"] + eur["checked"]) / t, "%",
        "transactions_with_cpv (A+B) + dataset-pipeline/cpv_durability*.json", how, "84.9", fmt="1")
    put("durShareModel", 100 * eur["model"] / t, "%", "same", how, "15.0", fmt="1")
    top = sorted(dflt.items(), key=lambda kv: -kv[1])[:6]
    put("durShareDefault", 100 * eur["default"] / t, "%", "same", how, "0.11", fmt="1",
        note="codes not in the map (class consumable by default), largest: " +
             ", ".join(f"{c} EUR {v:,.0f}" for c, v in top))


# ---------------------------------------------------------------- fuels
def fuel(root: Path, fuel_dir: Path, res):
    js = json.loads((fuel_dir / "fuel_summary.json").read_text(encoding="utf-8"))
    cs = pd.read_csv(fuel_dir / "fuel_summary.csv")
    sys.path.insert(0, str(root / "code" / "tools"))
    import fuel_estimate as fe  # noqa: E402  (the run's own module)
    par = json.loads((root / "code" / "tools" / "fuel_parameters.json").read_text(encoding="utf-8"))
    low = {"fee_as_fuel": False, "price_factor": 1.1, "diesel_share_mixed": 0.0, "diesel_share_unspec": 0.0,
           "factor_set": "rep0989"}
    high = {"price_factor": 0.9, "diesel_share_mixed": 1.0, "diesel_share_unspec": 1.0, "factor_set": "fossil"}
    for m in MUNIS:
        j = js[m]
        F = "fuel/fuel_summary.json"
        put(f"fuelT{m}", j["t_co2e"], "t CO2e", f"{F} {m}.t_co2e", "value", None, fmt="0")
        put(f"fuelTOne{m}", j["t_co2e"], "t CO2e", f"{F} {m}.t_co2e", "value, one decimal", fmt="1")
        N[f"fuelT{m}"]["draft"] = "750" if m == "A" else "195"
        sel = fe.load_rows(root / "Output", root / "dataset-pipeline", m)
        lo = float(fe.estimate(sel, par, low).t_co2e.sum())
        hi = float(fe.estimate(sel, par, high).t_co2e.sum())
        put(f"fuelLow{m}", lo, "t CO2e", "fuel_estimate.estimate on the run outputs, variant " + json.dumps(low),
            "all assumptions pushed down (card fees as split by the pipeline, prices +10 %, unspecified/mixed as petrol, "
            "REP 0989 factors)", "639" if m == "A" else "184")
        put(f"fuelHigh{m}", hi, "t CO2e", "same, variant " + json.dumps(high),
            "all assumptions pushed up (prices -10 %, unspecified/mixed as diesel, fossil factors)",
            "865" if m == "A" else "206")
        put(f"fuelRange{m}", f"{lo:,.0f}--{hi:,.0f}", "t CO2e", "fuelLow, fuelHigh", "text", fmt="s",
            draft="639--865" if m == "A" else "184--206")
        goods = res[m]["tot"] / 1000
        put(f"fuelPerGoods{m}", j["t_co2e"] / goods, "ratio", f"{F} t_co2e / emGoodsT{m}", "ratio",
            "1.9" if m == "A" else "1.65", fmt="2")
        put(f"fuelShareAll{m}", 100 * j["t_co2e"] / (j["t_co2e"] + goods), "%", "same", "fuels / (fuels + goods)", fmt="0")
        dz = cs[(cs.municipality == m) & (cs.fuel_class == "diesel")].t_co2e.sum()
        put(f"fuelDiesel{m}", dz, "t CO2e", "fuel/fuel_summary.csv fuel_class=diesel t_co2e", "lines naming diesel alone",
            "485" if m == "A" else "165")
        ho = cs[(cs.municipality == m) & (cs.fuel_class == "heating_oil")].t_co2e.sum()
        put(f"fuelHeatingOil{m}", ho, "t CO2e", "fuel/fuel_summary.csv fuel_class=heating_oil t_co2e", "sum",
            "96" if m == "A" else None)
        put(f"fuelStatedShare{m}", 100 * j["eur_with_stated_quantity"] / j["combusted_eur"], "%",
            f"{F} eur_with_stated_quantity / combusted_eur", "share of combusted fuel expenditure with a stated quantity",
            "4" if m == "A" else "82")
        put(f"fuelCombustedEur{m}", j["combusted_eur"], "EUR", f"{F} combusted_eur", "value", "301,820" if m == "A" else "77,044")
        put(f"fuelCardFeeEur{m}", j["card_fee_segments_eur"], "EUR", f"{F} card_fee_segments_eur", "value")
        for y, v in j["t_co2e_by_year"].items():
            put(f"fuelYear{['Eighteen','Nineteen','Twenty','TwentyOne','TwentyTwo'][int(y) - 2018]}{m}", v, "t CO2e",
                f"{F} t_co2e_by_year.{y}", "value")
        lpg = cs[(cs.municipality == m) & (cs.fuel_class == "lpg")].eur.sum()
        put(f"fuelLpgEur{m}", lpg, "EUR", "fuel/fuel_summary.csv fuel_class=lpg eur", "sum", "263" if m == "A" else None,
            note="an earlier draft gave EUR 263 for both together")
    # B's bulk diesel deliveries state litres: their price against the yearly Oil Bulletin mean
    rb = pd.read_csv(fuel_dir / "fuel_rows_B.csv")
    st = rb[(rb.fuel_class == "diesel") & (rb.quantity_source == "stated") & (rb.quantity > 0)]
    dev = {}
    for y, gy in st.groupby("year"):
        pl = gy.eur.sum() / gy.quantity.sum()
        ref = par["price_eur_per_l"]["diesel"][str(y)] if str(y) in par["price_eur_per_l"]["diesel"] else \
            par["price_eur_per_l"]["diesel"][y]
        dev[int(y)] = 100 * (pl - ref) / ref
    early = [abs(v) for y, v in dev.items() if y <= 2021]
    put("fuelPriceDevEarly", max(early) if early else None, "%", "fuel/fuel_rows_B.csv diesel, quantity_source=stated: "
        "eur/quantity per year vs code/tools/fuel_parameters.json price_eur_per_l.diesel",
        "largest absolute deviation 2018-2021 (" + ", ".join(f"{y}: {v:+.1f}" for y, v in sorted(dev.items())) + ")",
        "5", fmt="0")
    put("fuelPriceDevTwentyTwo", abs(dev[2022]) if 2022 in dev else None, "%", "same", "absolute deviation 2022", "8",
        fmt="0", note="the T8.6 fuel note said 13 % for 2022; the manuscript says 8 %")
    put("fuelLpgEur", N["fuelLpgEurA"]["value"] + N["fuelLpgEurB"]["value"], "EUR", "fuelLpgEurA + fuelLpgEurB", "sum", "263")


# ---------------------------------------------------------------- static facts
def statics(root: Path):
    log = root.parent / "adapt.log"
    if log.exists():
        t = log.read_text(encoding="utf-8")
        mt = re.search(r"B: booked EUR ([\d,.]+), after gross-up EUR ([\d,.]+)", t)
        if mt:
            a_, b_ = (float(x.replace(",", "")) for x in mt.groups())
            put("grossUpEurB", b_ - a_, "EUR", "adapt.log of the run ('B: booked EUR ..., after gross-up EUR ...')",
                "difference", "7,618")
            put("grossUpShareB", 100 * (b_ - a_) / b_, "%", "same / after gross-up", "share of B's expenditure", "1.7",
                fmt="1")
    static("reviewShare", 97, "%", "Step 8: factor review covered the codes carrying 97 % (working run)", "97")
    static("massReviewShare", 95, "%", "Step 8: mass review covered the booking texts carrying 95 %", "95")
    put("noCpvInstalmentsEurB", None, "EUR", "not separable from the outputs without reading booking texts",
        "B: instalments and cost-centre references among goods without CPV", "9,724", status="open")
    w = pd.read_excel(root / "dataset-pipeline" / "weight_overrides.xlsx")
    put("weightOverrides", len(w), "rows", "dataset-pipeline/weight_overrides.xlsx (all source=review:*)",
        "count of reviewed weight corrections in the final run", "367",
        note="367 was the count of the first review; the final table also holds the T8.x and T9.x corrections")
    lca = pd.read_excel(root / "dataset-pipeline" / "cpv_lca_overrides.xlsx")
    put("lcaOverrideRows", len(lca), "rows", "dataset-pipeline/cpv_lca_overrides.xlsx", "count")
    static("authorCheckItems", 40, "items", "reviews (T8.6, author check of the weight review)", "40")
    static("authorCheckConfirmed", 28, "items", "same", "28")
    static("authorCheckChanged", 9, "items", "same", "9")
    static("authorCheckOpen", 3, "items", "same", "3",
           note="the changes of this check are in the final run (T8.6); the Note in Step 8 can go")
    static("reviewCodes", 120, "codes", "factor review (working run): 120 codes carrying 97 %", "120",
           note="final run: codesNinetySevenA/B give the codes carrying 97 % now")
    static("ipccFlows", 226, "CFs", "dataset-pipeline/ecoinvent_cumulative_lcia.xlsx build notes (IPCC 2021 CFs of LCIA v3.9)", "226")
    static("spendCap", 5, "kg CO2e/EUR", "GreenProcureAnalyzer co2 cap (Step 7)", "5")
    static("modelPriceFactor", 1.2, "-", "Step 3: net model prices to gross", "1.2", fmt="1")
    put("accountMismatchT", None, "t CO2e", "not in the run outputs (account x CPV-division check, T7.x)",
        "needs the account check to be re-run on the final outputs", "4.8", status="open")
    static("plantsShares", "30/60/10", "%", "cpv_lca_overrides (composition of 03441000-3)", fmt="s")
    static("flocActive", "40 (33--45)", "%", "cpv_lca_overrides note, review 2026-10-02", fmt="s")
    static("flocRangeFactor", "-14 to +10", "%", "Threats: factor of the polymer flocculant over the active-content range",
           fmt="s")
    static("pacRangeFactor", "-22 to +11", "%", "Threats: factor of PAC over 7-10 % Al", fmt="s")


# ---------------------------------------------------------------- tables
def write_tables(out: Path, res, lists, en):
    T = out / "tables"
    T.mkdir(parents=True, exist_ok=True)
    v = lambda k: N[k]["tex"]
    (T / "tab_descriptives.tex").write_text(
        "% generated by code/tools/paper_outputs.py -- do not edit\n"
        "\\begin{tabular}{lrr}\n\\toprule\n & Municipality A & Municipality B \\\\\n\\midrule\n"
        f"Ledger lines & {v('ledgerLinesA')} & {v('ledgerLinesB')} \\\\\n"
        f"Rows after splitting multi-product lines & {v('rowsSplitA')} & {v('rowsSplitB')} \\\\\n"
        f"Total expenditure (\\eurosymb) & {v('totalEurA')} & {v('totalEurB')} \\\\\n"
        f"Consumable categories & {v('nCatConsA')} & {v('nCatConsB')} \\\\\n"
        f"Investment-good categories & {v('nCatCapA')} & {v('nCatCapB')} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    rows = ""
    for m in MUNIS:
        rows += (f"{m} & Consumables      & {v('eurEstCons' + m)} & {v('emCons' + m)} & {v('covCons' + m)} \\\\\n"
                 f"{m} & Investment goods & {v('eurEstCap' + m)} & {v('emCap' + m)} & {v('covCap' + m)} \\\\\n")
    (T / "tab_tracks.tex").write_text(
        "% generated by code/tools/paper_outputs.py -- do not edit\n"
        "\\begin{tabular}{llrrr}\n\\toprule\nMunicipality & Track & Expenditure with estimate (\\eurosymb) & "
        "Emissions (kg CO$_2$e) & Coverage (\\%) \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8")
    body = "".join(f"{c} & {v('nClsCons' + c + 'A')} & {v('nClsCons' + c + 'B')} & {v('nClsCap' + c + 'A')} & "
                   f"{v('nClsCap' + c + 'B')} \\\\\n" for c in "ABC")
    (T / "tab_abcclasses.tex").write_text(
        "% generated by code/tools/paper_outputs.py -- do not edit\n"
        "% columns 2-3 as in the draft (consumables); columns 4-5 add investment goods (Note in Methods)\n"
        "\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{Consumables} & \\multicolumn{2}{c}{Investment goods} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nEmission class & A & B & A & B \\\\\n\\midrule\n" + body +
        "\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    for t, name in (("investment", "tab_topcap.tex"), ("consumables", "tab_topcons.tex")):
        s = ("% generated by code/tools/paper_outputs.py -- do not edit\n"
             "\\begin{tabular}{llrr}\n\\toprule\nCPV code & Category & Expenditure (\\eurosymb) & Emissions (kg CO$_2$e) \\\\\n\\midrule\n")
        for i, m in enumerate(MUNIS):
            if i:
                s += "\\addlinespace\n"
            s += f"\\multicolumn{{4}}{{l}}{{\\textit{{Municipality {m}}}}} \\\\\n"
            for r in lists[f"top8_{t}_{m}"]["rows"]:
                lab = EN_EXTRA.get(r["label_de"], r["label_en"])
                flag = ""
                if r["cpv_code"] == "22114000-2" and m == "B":
                    flag = "$^{a}$"
                s += f"{r['cpv_code']} & {tex_esc(lab)}{flag} & {r['eur']:,.0f} & {r['kg']:,.0f} \\\\\n"
        s += "\\bottomrule\n\\end{tabular}\n"
        if "$^{a}$" in s:
            s += ("% footnote a (IR N8): in class A of B's investment goods only if at least about 82 % of the EUR 8,160 "
                  "booking of hiking maps is print; suggested text: 'Mostly one booking of hiking maps; its class "
                  "depends on the share of printed matter in it.'\n")
        (T / name).write_text(s, encoding="utf-8")
    fac = pd.concat([res[m]["fac"] for m in MUNIS])
    fac = fac[~fac.index.duplicated()]
    s = ("% generated by code/tools/paper_outputs.py -- do not edit\n"
         "\\begin{tabular}{llr}\n\\toprule\nCategory & Inventory composition & Factor \\\\\n\\midrule\n")
    for i, (cat, comp, code) in enumerate(FACTOR_ROWS):
        f = float(fac.loc[code, "f"]) if code in fac.index else float("nan")
        key = "factor" + re.sub(r"[^A-Za-z]", "", cat.title())
        put(key, f, "kg CO2e/kg", f"consumables/capital_goods co2_factor, cpv_code={code}", "value",
            FACTOR_DRAFT.get(code), fmt="3")
        s += f"{cat} & {comp} & {f:.3f} \\\\\n"
    s += "\\bottomrule\n\\end{tabular}\n"
    (T / "tab_factors.tex").write_text(s, encoding="utf-8")
    if STEEL in fac.index and "14721000-1" in fac.index:
        put("ratioAluminiumSteel", float(fac.loc["14721000-1", "f"] / fac.loc[STEEL, "f"]), "ratio",
            f"co2_factor 14721000-1 / co2_factor {STEEL}", "ratio", "seven", fmt="1",
            note="14622000-7 (Stahl) is a composite factor, not ecoinvent 'steel, low-alloyed' itself")
    # crosstabs
    for nm, pre, cols, lab in (("tab_abcxyz.tex", "abcxyz", "XYZ", "Procurement regularity"),
                               ("tab_emspend.tex", "emspend", "ABC", "Expenditure class")):
        s = ("% generated by code/tools/paper_outputs.py -- do not edit (same counts as the heatmap figure)\n"
             "\\begin{tabular}{lrrrcrrr}\n\\toprule\n & \\multicolumn{3}{c}{Municipality A} && \\multicolumn{3}{c}{Municipality B} \\\\\n"
             f"\\cmidrule(lr){{2-4}}\\cmidrule(lr){{6-8}}\nEmission class & {' & '.join(cols)} && {' & '.join(cols)} \\\\\n\\midrule\n")
        for a_ in "ABC":
            s += a_ + " & " + " & ".join(v(f"{pre}{a_}{c}A") for c in cols) + " && " + \
                 " & ".join(v(f"{pre}{a_}{c}B") for c in cols) + " \\\\\n"
        s += "\\bottomrule\n\\end{tabular}\n"
        (T / nm).write_text(s, encoding="utf-8")
    # comparison table (macros of comparison_section.tex)
    return sorted(p.name for p in T.iterdir())


CMP = {"cmpTotA": "totalEurA", "cmpTotB": "totalEurB", "cmpGoodsA": "eurGoodsA", "cmpGoodsB": "eurGoodsB",
       "cmpEstA": "eurGoodsEstA", "cmpEstB": "eurGoodsEstB", "cmpCovA": "covGoodsA", "cmpCovB": "covGoodsB",
       "cmpFuelEurA": "eurFuelsA", "cmpFuelEurB": "eurFuelsB", "cmpEmA": "emGoodsTA", "cmpEmB": "emGoodsTB",
       "cmpEmConsA": "emConsTA", "cmpEmConsB": "emConsTB", "cmpEmDurA": "emCapTA", "cmpEmDurB": "emCapTB",
       "cmpFuelA": "fuelTA", "cmpFuelB": "fuelTB", "cmpFuelRangeA": "fuelRangeA", "cmpFuelRangeB": "fuelRangeB",
       "cmpDieselA": "fuelDieselA", "cmpDieselB": "fuelDieselB", "cmpSaltA": "tSaltA", "cmpSaltB": "tSaltB",
       "cmpFlocA": "tWaterChemA", "cmpFlocPoly": "tFlocA", "cmpFlocPAC": "tPacA", "cmpFlocFe": "tFeclA",
       "cmpSignsA": "tSignsA", "cmpIronA": "tCastironA", "cmpMeterA": "tMetersA"}


def write_macros(out: Path):
    lines = ["% generated by code/tools/paper_outputs.py -- do not edit",
             "% \\pn<Key> holds the value of numbers.json[<Key>] as printed; \\input this file in the preamble.",
             "% The \\cmp... macros replace the working-run values of paper/followup_draft/comparison_section.tex",
             "% (input this file BEFORE comparison_section.tex: that file uses \\providecommand)."]
    for k, e in N.items():
        lines.append(f"\\newcommand{{\\pn{k[0].upper() + k[1:]}}}{{{e['tex']}}}")
    for c, k in CMP.items():
        lines.append(f"\\newcommand{{\\{c}}}{{{N[k]['tex']}}}")
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- manuscript check
def check_manuscript(out: Path, texs: list[Path]):
    """Every numeric token of the manuscript must equal the draft of some entry, lie in a table that a
    generated table replaces, or match a listed constant (paper_outputs_constants.json)."""
    drafts = {}
    for k, e in N.items():
        if e.get("draft"):
            drafts.setdefault(str(e["draft"]), []).append(k)

    def draft_keys(tok, line):
        ks = drafts.get(tok, [])
        if re.fullmatch(r"\d{1,2}", tok):  # short integers need the entry's context word on the line
            ks = [k for k in ks if re.search(SHORT_CTX.get(re.sub(r"[AB]$", "", k), "(?!)"), line)]
        return ks
    const = json.loads((Path(__file__).with_name("paper_outputs_constants.json")).read_text(encoding="utf-8"))
    rep, missing = [], []
    for tex in texs:
        lines = tex.read_text(encoding="utf-8").splitlines()
        # table environments and the generated file that replaces each
        tab_of = {}
        start = None
        for i, line in enumerate(lines):
            if "\\begin{table}" in line:
                start = i
            if "\\end{table}" in line and start is not None:
                lab = next((re.search(r"\\label\{([^}]*)\}", l).group(1) for l in lines[start:i + 1]
                            if "\\label{" in l), "")
                for j in range(start, i + 1):
                    tab_of[j] = lab
                start = None
        body = False
        for ln, line in enumerate(lines, 1):
            if "\\begin{abstract}" in line or tex.name.startswith(("dl_comparison", "comparison")):
                body = True
            if not body or line.lstrip().startswith("%") or "\\providecommand" in line:
                continue
            if "\\ifdefined\\ANNOT" in line:
                body = "annot"
            if body == "annot":
                if line.strip() == "\\fi":
                    body = True
                continue
            if "\\begin{tikzpicture}" in line:
                body = "tikz"
            if body == "tikz":
                if "\\end{tikzpicture}" in line:
                    body = True
                continue
            if "\\includegraphics" in line:
                continue
            lab = tab_of.get(ln - 1, "")
            for mt in re.finditer(r"(?<![\w.\\{-])(\d{8}-\d|\d[\d,]*(?:\.\d+)?(?:--\d[\d,]*(?:\.\d+)?)?)", line):
                tok = mt.group(0).rstrip(",")
                if re.fullmatch(r"\d{8}-\d", tok):
                    continue  # a CPV code, not a number
                ks = draft_keys(tok, line)
                if ks:
                    rep.append(f"{tex.name}:{ln}\t{tok}\t{','.join(ks)}")
                    continue
                if lab in TABLE_FILES:
                    rep.append(f"{tex.name}:{ln}\t{tok}\ttable {lab}: {TABLE_FILES[lab]}")
                    continue
                hit = next((c for c in const if re.fullmatch(c["re"], tok) and re.search(c.get("context", "."), line)
                            and c.get("file", "") in tex.name), None)
                if hit:
                    rep.append(f"{tex.name}:{ln}\t{tok}\t{hit['kind']}: {hit['why']}")
                else:
                    missing.append(f"{tex.name}:{ln}\t{tok}\t{line.strip()[:140]}")
    (out / "manuscript_coverage.tsv").write_text("file:line\ttoken\tentry\n" + "\n".join(rep) + "\n", encoding="utf-8")
    (out / "manuscript_uncovered.tsv").write_text("file:line\ttoken\tcontext\n" + "\n".join(missing) + "\n",
                                                  encoding="utf-8")
    return len(rep), len(missing)


SHORT_CTX = {  # entry (without A/B) -> regex the line must contain for a 1-2 digit draft to count
    "paretoEmN": r"categories (account|do)|of 1,098|of 535", "fuelStatedShare": r"stated quantity|against",
    "noProductRows": r"entries", "authorCheckItems": r"sample of 40|40-item", "intensityAluminium": r"Aluminium contributes", "authorCheckConfirmed": r"confirmed",
    "authorCheckChanged": r"changed", "authorCheckOpen": r"left open", "fuelPriceDevEarly": r"within about",
    "fuelPriceDevTwentyTwo": r"within about", "spendCap": r"capped at", "massReviewShare": r"carry 95",
    "reviewShare": r"97~\\%", "noEstCat": r"categories", "shareTrackSalt": r"consumables emissions",
    "shareGoodsSalt": r"total", "fuelDiesel": r"diesel", "fuelHeatingOil": r"heating oil",
    "noCpvApprox": r"EUR~|eurosymb", "hotCount": r"(?!)",
}

TABLE_FILES = {"tab:descriptives": "tables/tab_descriptives.tex", "tab:tracks": "tables/tab_tracks.tex",
               "tab:abcclasses": "tables/tab_abcclasses.tex", "tab:topcap": "tables/tab_topcap.tex",
               "tab:topcons": "tables/tab_topcons.tex", "tab:factors": "tables/tab_factors.tex"}


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("fuel_dir", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--manuscript", type=Path, nargs="*", default=[])
    a = ap.parse_args(argv)
    root, out = a.root.resolve(), a.out.resolve()
    if out == root or root in out.parents:
        sys.exit("OUT must lie outside the run folder")
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(root))
    # figure code from this repository (layout fixes after the run; the run's package is otherwise identical)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "paper_figures", Path(__file__).resolve().parents[2] / "GreenProcureAnalyzer/tools/paper_figures.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    pf.EN.update(EN_EXTRA)
    en = pf.en

    lists: dict = {}
    res = {m: municipality(root, m, en, lists) for m in MUNIS}
    durability(root, res)
    fuel(root, a.fuel_dir.resolve(), res)
    statics(root)
    tables = write_tables(out, res, lists, en)

    F = out / "figures"
    F.mkdir(exist_ok=True)
    cfg = Cfg(root)
    figs = [pf.fig_expenditure_distribution(cfg, F), pf.fig_shares_by_track(cfg, F), pf.fig_abc_pareto(cfg, F),
            pf.fig_top_categories(cfg, F), pf.fig_abc_xyz(cfg, F), pf.fig_spend_emission(cfg, F), pf.fig_intensity(cfg, F)]
    med = {}
    for m in MUNIS:
        v = pd.to_numeric(res[m]["tx"][res[m]["cost"]], errors="coerce")
        put(f"medianLineEur{m}", float(v[v > 0].median()), "EUR", f"transactions_with_cpv {res[m]['cost']} > 0",
            "median per row (annotation of fig_expenditure_distribution)")
    write_macros(out)

    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    run_commit = (root.parent / "commit.txt").read_text().strip() if (root.parent / "commit.txt").exists() else ""
    inputs = {str(p.relative_to(root)): sha(p) for p in sorted((root / "Output").rglob("*.xlsx"))}
    inputs.update({str(p.relative_to(a.fuel_dir.resolve().parent)): sha(p)
                   for p in sorted(a.fuel_dir.resolve().glob("fuel_summary.*"))})
    meta = {"generated_by": "code/tools/paper_outputs.py", "script_sha256": sha(Path(__file__)),
            "script_commit": commit, "run_root": str(root), "run_commit": run_commit, "inputs_sha256": inputs,
            "tables": tables, "figures": figs,
            "flags": {"N7": "'Teilsicher' (probably Teilsickerrohr) sits in 44114200-4 (A, consumables): quote "
                            "neither half of that booking",
                      "N8": "B's 22114000-2 (maps, books) is in investment-goods class A/B only if >= ~82 % of "
                            "EUR 8,160 of the hiking-map booking is print; flag it wherever that class is listed "
                            "(footnote a in tab_topcap)"}}
    doc = {"meta": meta, "numbers": N, "lists": lists}
    (out / "numbers.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    nc = sum(1 for e in N.values() if e["status"] == "computed")
    print(f"{len(N)} numbers ({nc} computed, {len(N) - nc} static/open), {len(tables)} tables, {len(figs)} figures")
    if a.manuscript:
        ok, miss = check_manuscript(out, a.manuscript)
        print(f"manuscript tokens: {ok} covered, {miss} uncovered (manuscript_uncovered.tsv)")
        return 1 if miss else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
