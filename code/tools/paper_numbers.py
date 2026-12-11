"""Paper numbers not covered by paper_figures.table_numbers (Albert, 2026-10-21). Read-only on Output/.

usage: python code/tools/paper_numbers.py [REPO_ROOT]   (default: the current folder)
Reads REPO_ROOT/Output and REPO_ROOT/dataset-pipeline/Municipality{A,B}.json and prints the numbers;
section 4 of decisions/run_protocol.md compares the printout with the frozen candidate.
(T9.5: folder parameter instead of the hard-coded paths of paper_numbers_20261021.py.)"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
O = str(ROOT / "Output")
for m, cost in (("A", "Rechnung Brutto"), ("B", None)):
    d = f"{O}/Municipality{m}_2018_2022/Mun{m}_"
    if cost is None:
        cost = json.load(open(ROOT / "dataset-pipeline" / f"Municipality{m}.json", encoding="utf-8"))["columns"]["Cost"]
    tx = pd.read_excel(d + "transactions_with_cpv.xlsx")
    tx["v"] = pd.to_numeric(tx[cost], errors="coerce")
    print(f"\n===== Municipality {m}  (cost column {cost})")
    print("total EUR", round(tx.v.sum()), "| by item_type:", tx.groupby("item_type").v.sum().round(0).to_dict())
    print("by tier EUR:", tx.groupby("tier").v.sum().round(0).to_dict(), "| rows:", tx.tier.value_counts().to_dict())
    un = tx[tx.tier == "uninformative"]
    print(f"no-product lines (tier uninformative): {un.split_parent.nunique()} ledger lines / {len(un)} rows, EUR {un.v.sum():,.0f}")
    # long tail on ledger-line level: best window [x, 100x]
    line = tx.groupby("split_parent").v.sum()
    line = line[line > 0].sort_values().values
    j = np.searchsorted(line, line * 100, side="right")
    best = (j - np.arange(len(line))).max()
    i0 = (j - np.arange(len(line))).argmax()
    print(f"long tail: {best}/{len(line)} = {100*best/len(line):.1f} % of positive ledger lines within [EUR {line[i0]:.2f}, {100*line[i0]:.0f}]")
    goods = []
    for t in ("consumables", "capital_goods"):
        x = pd.read_excel(d + t + ".xlsx"); x["track"] = t; goods.append(x)
    g = pd.concat(goods)
    est = g.loc[g.co2_basis != "none", "total_value"].sum()
    fuels = pd.read_excel(d + "fuels.xlsx")
    fv = fuels["total_value"].sum()
    print(f"goods EUR {g.total_value.sum():,.0f}, estimated {est:,.0f} = {100*est/g.total_value.sum():.1f} %; fuels EUR {fv:,.0f}; with fuels in denominator {100*est/(g.total_value.sum()+fv):.1f} %")
    print("basis counts:", g.co2_basis.value_counts().to_dict(), "| spend_capped rows:", (g.co2_basis == "spend_capped").sum())
    cat = g.groupby(["track", "cpv_code"]).agg(eur=("total_value", "sum"), co2=("co2_estimate", "sum"),
                                                none=("co2_basis", lambda s: (s == "none").all()), label=("cpv_label", "first"))
    no = cat[cat.none]
    print(f"categories without estimate: {len(no)} (cons {len(no.loc['consumables']) if 'consumables' in no.index.get_level_values(0) else 0}), EUR {no.eur.sum():,.0f}")
    print(no.sort_values("eur", ascending=False).head(8)[["label", "eur"]].to_string())
    # top codes carrying 97 % of CO2 (both tracks)
    s = cat.co2.sort_values(ascending=False); cs = s.cumsum() / s.sum()
    print(f"codes for 95/97 %: {int((cs < .95).sum()+1)} / {int((cs < .97).sum()+1)} of {len(s)}; top 120 = {100*cs.iloc[119]:.1f} %")
    # ABC x XYZ (consumables, emission classes) and shares by track
    abc = pd.read_excel(d + "ABC_CO2.xlsx"); cap = pd.read_excel(d + "ABC_CO2_capital.xlsx"); xyz = pd.read_excel(d + "XYZ.xlsx")
    ax = abc.merge(xyz[["cpv_code", "XYZ"]], on="cpv_code", how="left")
    print(pd.crosstab(ax.ABC_CO2, ax.XYZ).to_string())
    print(ax[ax.ABC_CO2.isin(["A", "B"])][["cpv_code", "cpv_label", "total_co2_kg", "ABC_CO2", "XYZ"]].to_string())
    print("capital emission classes:", cap.ABC_CO2.value_counts().to_dict() if "ABC_CO2" in cap else cap.columns.tolist())
    both = pd.concat([abc, cap]); s = both.total_co2_kg.sort_values(ascending=False); cum = 100 * s.cumsum() / s.sum()
    print(f"Pareto: 80 % of emissions from {int(np.searchsorted(cum.values, 80) + 1)} of {len(s)} categories")
    tc, tk = abc.total_co2_kg.sum(), cap.total_co2_kg.sum(); sc, sk = abc.total_value.sum(), cap.total_value.sum()
    print(f"CO2 t cons {tc/1000:.1f} cap {tk/1000:.1f} total {(tc+tk)/1000:.1f}; CO2 share cons {100*tc/(tc+tk):.1f} %; spend share cons {100*sc/(sc+sk):.1f} %")
    top = both.nlargest(6, "total_co2_kg")[["cpv_label", "total_co2_kg"]]; top["share"] = 100 * top.total_co2_kg / (tc + tk)
    print(top.round(1).to_string())
