"""T10.4: accuracy of the pipeline's decisions from the author-checked validation sample, plus the sensitivity
results, into one report and one set of paper numbers.

Usage: python validation_eval.py FILLED_XLSX SENSITIVITY_JSON RUN_ROOT OUT_DIR [--seed 20261211] [--boot 10000]

FILLED_XLSX      review/validation_sample.xlsx as checked by the author (T10.3)
SENSITIVITY_JSON output of code/tools/sensitivity.py
RUN_ROOT         final run (read-only), for which codes have a curated factor (cpv_lca_overrides.xlsx)

Writes OUT_DIR/validation_sensitivity.md and OUT_DIR/validation_numbers.json (entries in the format of
paper_outputs/numbers.json). Aggregates only.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("filled")
ap.add_argument("sens")
ap.add_argument("run_root")
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=20261211)
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)

s = pd.read_excel(a.filled, sheet_name="sample")
COLS = {"cpv": "CPV_right (y/n/partly)", "mass": "mass_plausible (y/n/?)", "material": "material_right (y/n/partly)"}


def norm(v):
    t = str(v).strip().lower()
    if t in ("y", "yes", "ja") or t.startswith("ja, wenn"):
        return "y"
    if t in ("n", "no", "nein"):
        return "n"
    if t in ("partly", "p", "teilweise"):
        return "partly"
    if t in ("?", "nan", ""):
        return "?"
    raise ValueError(f"unknown verdict {v!r}")


for k, c in COLS.items():
    s[k] = s[c].map(norm)
cur = set(pd.read_excel(Path(a.run_root) / "dataset-pipeline/cpv_lca_overrides.xlsx").cpv_code.astype(str))
s["material_source"] = np.where(s.cpv_code.astype(str).isin(cur), "curated", "model (bridge)")
s["mass_origin"] = np.where(s.mass_source.astype(str).str.startswith("review"), "reviewed",
                            np.where(s.mass_basis == "none", "no mass", "model"))
s["co2"] = pd.to_numeric(s.co2_kg, errors="coerce").fillna(0)
s["eur"] = pd.to_numeric(s.amount_eur, errors="coerce").fillna(0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def wshare(d, col, right, wcol):
    m = d[col] != "?"
    w = d.loc[m, "weight"] * (d.loc[m, wcol] if wcol else 1)
    return float((w * d.loc[m, col].isin(right)).sum() / w.sum()) if w.sum() > 0 else math.nan


def boot(d, col, right, wcol):
    groups = [g.index.to_numpy() for _, g in d.groupby("stratum")]
    vals = []
    for _ in range(a.boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        vals.append(wshare(d.loc[idx], col, right, wcol))
    v = np.array(vals)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def summary(d, col):
    c = d[col].value_counts()
    n_y, n_p, n_n, n_q = (int(c.get(x, 0)) for x in ("y", "partly", "n", "?"))
    n = n_y + n_p + n_n
    r = {"rows": len(d), "y": n_y, "partly": n_p, "n": n_n, "unknown": n_q, "judged": n,
         "strict": n_y / n if n else math.nan, "strict_ci": wilson(n_y, n),
         "lenient": (n_y + n_p) / n if n else math.nan, "lenient_ci": wilson(n_y + n_p, n)}
    return r


N = {}


def put(key, value, unit, how, fmt):
    assert re.fullmatch(r"[A-Za-z]+", key), key
    tex = "??" if value is None or (isinstance(value, float) and math.isnan(value)) else (
        f"{value:,.0f}" if fmt == "0" else f"{value:,.{int(fmt)}f}")
    N[key] = {"value": value, "unit": unit, "tex": tex, "how": how, "status": "computed",
              "source": "review/validation_sample.xlsx (T10.3) / results/final/validation_sensitivity/sensitivity.json; code/tools/validation_eval.py"}


L = ["# Validation and sensitivity (T10.4)", "",
     "## How the sample was checked", "",
     f"{len(s)} goods rows of the final run ({int((s.municipality == 'A').sum())} of A, {int((s.municipality == 'B').sum())} of B), drawn by `code/tools/validation_sample.py` "
     f"(seed 20261210) in {s.stratum.nunique()} strata in total (A {s.loc[s.municipality == 'A', 'stratum'].nunique()}, "
     f"B {s.loc[s.municipality == 'B', 'stratum'].nunique()}; per municipality emission class x spend class, at most 9 "
     "non-empty cells; up to 10 rows each). "
     "One author pre-assessed every row (columns pre_*); the other author "
     "then decided each row with that pre-assessment visible. The check is therefore neither blind nor a "
     "comparison of two independent raters; only the second author's verdicts are evaluated here. "
     "Whether an AI tool was used for the pre-assessment is not recorded. The deciding author looked at all "
     f"{len(s)} rows; cells he left blank, where he agreed, were filled with 'y' at his request (and '?' for mass in the rows "
     "without a mass) before the last open rows were settled (chat 114/115, 129). "
     "A conditional mass verdict ('ja, wenn nur 1 Pfosten', V046) counts as 'y'.", "",
     "Shares: strict = 'partly' counted as wrong; lenient = 'partly' counted as right; '?' is left out. "
     "Unweighted: share of sample rows with a Wilson 95 % interval. Weighted: estimate for all goods rows "
     f"(sampling weights), for the emissions (weight x CO2) and for the spend (weight x amount), with a "
     f"stratified bootstrap 95 % interval ({a.boot:,} resamples, seed {a.seed}).", ""]

pct = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100*x:.0f} %"
ci = lambda t: f"{pct(t[0])}-{pct(t[1])}"

L += ["## Accuracy per decision type", "",
      "| Decision | judged | y | partly | n | ? | strict (unweighted) | lenient (unweighted) | rows (weighted) | emissions (weighted) | spend (weighted) |",
      "|---|---:|---:|---:|---:|---:|---|---|---|---|---|"]
KEYN = {"cpv": "Cpv", "mass": "Mass", "material": "Material"}
for k in COLS:
    r = summary(s, k)
    w = {wc: (wshare(s, k, ("y",), wc), boot(s, k, ("y",), wc)) for wc in (None, "co2", "eur")}
    L.append(f"| {k} | {r['judged']} | {r['y']} | {r['partly']} | {r['n']} | {r['unknown']} | "
             f"{pct(r['strict'])} ({ci(r['strict_ci'])}) | {pct(r['lenient'])} ({ci(r['lenient_ci'])}) | "
             + " | ".join(f"{pct(v)} ({ci(c)})" for v, c in w.values()) + " |")
    K = KEYN[k]
    put(f"val{K}Judged", r["judged"], "rows", f"{k}: rows with y/partly/n", "0")
    put(f"val{K}Yes", r["y"], "rows", f"{k}: verdict y", "0")
    put(f"val{K}Partly", r["partly"], "rows", f"{k}: verdict partly", "0")
    put(f"val{K}No", r["n"], "rows", f"{k}: verdict n", "0")
    put(f"val{K}Unknown", r["unknown"], "rows", f"{k}: verdict ? (cannot judge)", "0")
    put(f"val{K}Strict", 100 * r["strict"], "%", f"{k}: y / judged", "0")
    put(f"val{K}StrictLo", 100 * r["strict_ci"][0], "%", f"{k}: Wilson 95 % lower bound", "0")
    put(f"val{K}StrictHi", 100 * r["strict_ci"][1], "%", f"{k}: Wilson 95 % upper bound", "0")
    put(f"val{K}Lenient", 100 * r["lenient"], "%", f"{k}: (y + partly) / judged", "0")
    for wc, nm in ((None, "Rows"), ("co2", "Emissions"), ("eur", "Spend")):
        v, (lo, hi) = w[wc]
        put(f"val{K}W{nm}", 100 * v, "%", f"{k}: weighted share y ({nm.lower()})", "0")
        put(f"val{K}W{nm}Lo", 100 * lo, "%", f"{k}: bootstrap 95 % lower bound ({nm.lower()})", "0")
        put(f"val{K}W{nm}Hi", 100 * hi, "%", f"{k}: bootstrap 95 % upper bound ({nm.lower()})", "0")
put("valRows", len(s), "rows", "rows in the validation sample", "0")
put("valRowsA", int((s.municipality == "A").sum()), "rows", "sample rows of A", "0")
put("valRowsB", int((s.municipality == "B").sum()), "rows", "sample rows of B", "0")

L += ["", "## By source of the decision (unweighted, strict)", "",
      "| Decision | group | judged | y | partly | n | ? | strict | 95 % |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
for k, g in (("cpv", "cpv_source"), ("cpv", "municipality"), ("mass", "mass_origin"), ("mass", "mass_basis"),
             ("mass", "municipality"), ("material", "material_source"), ("material", "municipality")):
    for val, d in s.groupby(g):
        r = summary(d, k)
        L.append(f"| {k} | {g} = {val} | {r['judged']} | {r['y']} | {r['partly']} | {r['n']} | {r['unknown']} | "
                 f"{pct(r['strict'])} | {ci(r['strict_ci'])} |")
for val, d in s.groupby("cpv_source"):
    r = summary(d, "cpv")
    put(f"valCpv{str(val).title()}Strict", 100 * r["strict"], "%", f"cpv, source {val}: y / judged", "0")
    put(f"valCpv{str(val).title()}Judged", r["judged"], "rows", f"cpv, source {val}: judged", "0")

# wrong CPV rows that share one assigned code come from one decision; they are not independent
grp = s[s.cpv == "n"].groupby("cpv_code").size().sort_values(ascending=False)
top, ntop = (grp.index[0], int(grp.iloc[0])) if len(grp) else ("", 0)
tr = s[s.cpv_code == top]
mat_ok = int((tr.loc[tr.cpv == "n", "material"] == "y").sum())
src = ", ".join(f"{k} {v}" for k, v in tr.loc[tr.cpv == "n", "cpv_source"].value_counts().items())
rest = s[~((s.cpv == "n") & (s.cpv_code == top))]
r2 = summary(rest, "cpv")
L += ["", "## Notes on the wrong verdicts", "",
      f"- CPV 'n': {int((s.cpv == 'n').sum())} rows under {len(grp)} assigned codes. {ntop} of them share one assigned code "
      f"({top}, {tr.cpv_label.iloc[0] if len(tr) else ''}; source: {src}); the author's category for most of them is copy paper. "
      f"This is one decision of the curated seed table, not {ntop} independent errors; the material of {mat_ok} of these "
      f"{ntop} rows was judged right (paper either way), so their emissions are hardly affected. Without these rows the CPV "
      f"share right is {pct(r2['strict'])} ({ci(r2['strict_ci'])}, {r2['judged']} rows).",
      "- Rows that share one decision are not independent; the intervals treat them as independent and are too narrow."]
put("valCpvNoCodes", len(grp), "codes", "assigned CPV codes among verdict n", "0")
put("valCpvNoLargestGroup", ntop, "rows", "rows of the most frequent assigned code among CPV verdict n", "0")
put("valCpvStrictWithoutGroup", 100 * r2["strict"], "%", "cpv share y without the rows of the largest wrong group", "0")
co2n = s.loc[s.cpv == "n"]
put("valCpvNoCoTwoKg", float(co2n.co2.sum()), "kg CO2e", "CO2 of the sample rows with CPV verdict n (unweighted)", "0")

# sensitivity
S = json.loads(Path(a.sens).read_text(encoding="utf-8"))
L += ["", "## Sensitivity of the goods emissions", "",
      f"Base (final run): A {S['base']['A']['goods']:,.1f} t, B {S['base']['B']['goods']:,.1f} t CO2e. Ranges confirmed by "
      "the writer (chat 115): model masses x0.5/x2; plants high side = decay of the peat share (assumption: 50 % carbon "
      "in dry peat, 50 % moisture, full oxidation; no source); salt activity one-sided (no higher activity in "
      "ecoinvent 3.8); flocculant active contents from data sheets of comparable products.", "",
      "| Assumption | low A | high A | low B | high B | factor change low/high |", "|---|---:|---:|---:|---:|---|"]
KS = {"floc_polymer": "FlocPolymer", "floc_pac": "FlocPac", "salt_activity": "SaltActivity", "salt_price_A": "SaltPrice",
      "plants": "Plants", "model_mass": "ModelMass", "cap": "Cap", "all": "All"}
for nm, K in KS.items():
    sc = S["scenarios"][nm]
    fc = S["meta"]["factor_change_pct"].get(nm)
    L.append(f"| {nm} | {sc['low']['A']['goods']['pct']:+.1f} % | {sc['high']['A']['goods']['pct']:+.1f} % | "
             f"{sc['low']['B']['goods']['pct']:+.1f} % | {sc['high']['B']['goods']['pct']:+.1f} % | "
             + (f"{fc[0]:+.1f} / {fc[1]:+.1f} %" if fc else "") + " |")
    for mu in "AB":
        for side in ("low", "high"):
            put(f"sens{K}{side.title()}{mu}", sc[side][mu]["goods"]["pct"], "%", f"{nm} {side}: change of {mu}'s goods CO2", "1")
            if nm == "all":
                put(f"sensAll{side.title()}{mu}T", sc[side][mu]["goods"]["t"], "t CO2e", f"all {side}: {mu}'s goods CO2", "0")
for nm, K in (("floc_polymer", "FlocPolymer"), ("floc_pac", "FlocPac"), ("salt_activity", "SaltActivity"), ("plants", "Plants")):
    lo, hi = S["meta"]["factor_change_pct"][nm]
    put(f"sens{K}FactorLow", lo, "%", f"{nm}: factor change, low side", "0")
    put(f"sens{K}FactorHigh", hi, "%", f"{nm}: factor change, high side", "0")
put("sensSaltPriceMin", S["meta"]["salt_price_range_eur_per_kg"][0], "EUR/kg", "lowest price of B's bulk salt deliveries", "3")
put("sensSaltPriceMax", S["meta"]["salt_price_range_eur_per_kg"][1], "EUR/kg", "highest price of B's bulk salt deliveries", "3")
stay = {}
for mu in "AB":
    for tr in ("consumables", "capital"):
        out_any = set()
        for nm in KS:
            for side in ("low", "high"):
                out_any |= set(S["scenarios"][nm][side][mu][tr]["A_out"])
        stay[(mu, tr)] = out_any
L += ["", "Class A (ABC by emissions), codes that leave class A in any scenario: "
      + "; ".join(f"{mu} {tr}: {', '.join(sorted(v)) or 'none'}" for (mu, tr), v in stay.items())
      + ". So no consumables code leaves class A, but some capital-goods codes do (under the model-mass scenarios). "
      "The codes entering or leaving class A per scenario and track are listed in "
      "results/final/validation_sensitivity/sensitivity.md.", ""]
for (mu, tr), v in stay.items():
    put(f"sens{'Cons' if tr == 'consumables' else 'Cap'}AOut{mu}", len(v), "codes", f"{tr}: codes leaving class A in any scenario, {mu}", "0")
(out / "validation_sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
(out / "validation_numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False), encoding="utf-8")
print("\n".join(L))
print(f"{len(N)} numbers")
