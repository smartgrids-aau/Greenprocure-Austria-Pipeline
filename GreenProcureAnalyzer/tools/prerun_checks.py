"""Pre-run checks: what a run of the pipeline must pass before its numbers are used.

    python -m GreenProcureAnalyzer.tools.prerun_checks [--json report.json]

Run from the project root after a pipeline run. Reads the Dataset and the Output of that run (paths from config.py)
and prints one line per check: PASS, WARN (look at it; listed in the report) or FAIL (the run must not be used
until it is resolved or the exception is recorded in dataset-pipeline/prerun_allowlist.json with a reason). Exit code 1 if
any check fails.

Every check is a plain function on data frames, so tests/test_prerun_checks.py can feed it a reconstructed past bug
and see it fail. Only aggregates and codes are printed; ledger texts stay in the run's files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from GreenProcureAnalyzer.config import CONFIG
    from GreenProcureAnalyzer.dataset_config import iter_municipality_json_files, load_run_configs
    from GreenProcureAnalyzer.pipeline.abc import abc_by_co2, abc_by_value
else:
    from ..config import CONFIG
    from ..dataset_config import iter_municipality_json_files, load_run_configs
    from ..pipeline.abc import abc_by_co2, abc_by_value

EUR_TOL = 1.0          # EUR: amounts that must reconcile
REL_TOL = 1e-6         # relative: recomputed numbers
GOODS = ("capital_good", "consumable")
TRACKS = ("capital_good", "consumable", "fuel")
EMPTY_TEXTS = {"", "nan", "none", "null", "<na>", "nat"}
ACCOUNT_COL = "Postbezeichnung"   # account label; empty on B's daily subtotals

# Activities a goods category must not be resolved to (model comparison F1): treatment of waste, scrap, used goods.
WASTE_PATTERNS = [r"\bwaste\b", r"\bscrap\b", r"^treatment of\b", r"\bused (?!in\b)", r"\bresidue\b", r"\bsludge\b"]
# Inputs that make no sense as product materials (T8.2: land tenure in a bakery composite, furnace dust).
ARTEFACT_PATTERNS = [r"land tenure", r"\boccupation\b", r"\btransformation, from\b", r"furnace dust"]
BACKUP_NAME = re.compile(r"(backup|bak|copy|kopie|old|alt|orig|\(\d+\)|_\d{8}|\d{8}_)", re.I)


@dataclass
class Result:
    name: str
    status: str            # PASS / WARN / FAIL
    summary: str
    details: list = field(default_factory=list)


def _status(fail: bool, warn: bool = False) -> str:
    return "FAIL" if fail else ("WARN" if warn else "PASS")


# ---------------------------------------------------------------------------
# 1. Spend reconciles with the ledger
# ---------------------------------------------------------------------------

def ledger_total(raw: pd.DataFrame, json_data: dict) -> float:
    """Gross ledger total computed independently of the pipeline: rows without the required columns (B's daily
    subtotals and grand total) removed, net bookings grossed up by their tax code."""
    cols = json_data.get("columns", {})
    df = raw
    for c in json_data.get("drop_rows_missing") or []:
        if c in df.columns:
            df = df[df[c].notna() & (df[c].astype(str).str.strip() != "")]
    amount = pd.to_numeric(df[cols["Cost"]], errors="coerce").fillna(0.0)
    gross = json_data.get("gross_up") or {}
    code_col = gross.get("tax_code_column")
    if code_col in df.columns:
        rates = {str(k): float(v) for k, v in (gross.get("rates") or {}).items()}
        amount = amount * (1.0 + df[code_col].astype(str).str.strip().map(rates).fillna(0.0))
    return float(amount.sum())


def check_reconciliation(muni: str, ledger: float, tx: pd.DataFrame, cost: str, tracks: dict[str, float]) -> Result:
    """The pipeline's rows sum to the ledger; no row without an account carries an amount (subtotals); and the
    track tables (purchases only) plus the refunds of those tracks plus services and unclassified sum to the total."""
    amt = pd.to_numeric(tx[cost], errors="coerce").fillna(0.0)
    total = float(amt.sum())
    det, fail = [], False
    if abs(total - ledger) > EUR_TOL:
        fail = True
        det.append(f"rows sum to EUR {total:,.2f}, ledger EUR {ledger:,.2f} (difference {total - ledger:,.2f})")
    if ACCOUNT_COL in tx.columns:
        acc = tx[ACCOUNT_COL].astype(str).str.strip().str.lower()
        no_acc = acc.isin(EMPTY_TEXTS) & (amt != 0)
        if no_acc.any():
            fail = True
            det.append(f"{int(no_acc.sum())} rows without an account carry EUR {amt[no_acc].sum():,.2f} (subtotal rows?)")
    it = tx["item_type"].astype(str)
    refunds = float(amt[it.isin(TRACKS) & (amt < 0)].sum())
    rest = float(amt[~it.isin(TRACKS)].sum())
    identity = sum(tracks.values()) + refunds + rest
    if abs(identity - total) > EUR_TOL:
        fail = True
        det.append(f"track tables {sum(tracks.values()):,.2f} + track refunds {refunds:,.2f} + other {rest:,.2f} "
                   f"= {identity:,.2f}, not the total {total:,.2f}")
    summ = (f"{muni}: EUR {total:,.0f} = ledger; track tables count purchases only, refunds in the tracks "
            f"EUR {refunds:,.0f}") if not fail else f"{muni}: does not reconcile"
    return Result(f"reconciliation {muni}", _status(fail), summ, det)


# ---------------------------------------------------------------------------
# 2./3. Spend without an estimate; entries without a CPV code
# ---------------------------------------------------------------------------

def check_spend_without_estimate(muni: str, goods: pd.DataFrame, allow: set[str]) -> Result:
    g = goods.groupby(["cpv_code", "cpv_label"], dropna=False).agg(eur=("total_value", "sum"), co2=("co2_estimate", "sum"))
    miss = g[(g.eur > 0) & ~(g.co2 > 0)].sort_values("eur", ascending=False)
    det = [f"{c} EUR {r.eur:,.0f}" + (" (allowed)" if c in allow else "") for (c, _), r in miss.iterrows()]
    return Result(f"spend without estimate {muni}", _status(False, len(miss) > 0),
                  f"{muni}: {len(miss)} codes, EUR {miss.eur.sum():,.0f}", det)


def check_without_cpv(muni: str, tx: pd.DataFrame, cost: str) -> Result:
    code = tx["cpv_code"].astype(str).str.strip().str.lower()
    sel = code.isin(EMPTY_TEXTS)
    amt = pd.to_numeric(tx[cost], errors="coerce").fillna(0.0)[sel]
    by = tx.loc[sel].groupby(tx.loc[sel, "item_type"].astype(str))[cost].sum()
    return Result(f"entries without CPV code {muni}", _status(False, bool(sel.any())),
                  f"{muni}: {int(sel.sum())} rows, EUR {amt.sum():,.0f}", [f"{k} EUR {v:,.0f}" for k, v in by.items()])


# ---------------------------------------------------------------------------
# 4. No empty or "nan" text classified as a product
# ---------------------------------------------------------------------------

def check_nan_text(muni: str, tx: pd.DataFrame, text_cols: list[str], cost: str) -> Result:
    code = tx["cpv_code"].astype(str).str.strip().str.lower()
    classified = ~code.isin(EMPTY_TEXTS) & tx["item_type"].astype(str).isin(TRACKS)
    bad = pd.Series(False, index=tx.index)
    for c in text_cols:
        if c in tx.columns:
            bad |= tx[c].astype(str).str.strip().str.lower().isin(EMPTY_TEXTS)
    hit = bad & classified
    det = tx.loc[hit].groupby("cpv_code")[cost].sum().map(lambda v: f"EUR {v:,.0f}").to_dict()
    return Result(f"empty text classified {muni}", _status(bool(hit.any())),
                  f"{muni}: {int(hit.sum())} rows with empty/'nan' text carry a CPV code",
                  [f"{k} {v}" for k, v in det.items()])


# ---------------------------------------------------------------------------
# 5. Cap hits and implausible intensities
# ---------------------------------------------------------------------------

def check_intensity(muni: str, goods: pd.DataFrame, cap: float, allow: set[str], min_co2_kg: float = 1000.0) -> Result:
    """Codes whose emissions per euro exceed the spend cap. A mass-based estimate is not capped, so a price that is
    far too low (liquids priced like bulk goods) shows up here. FAIL if such a code carries at least min_co2_kg."""
    g = goods.groupby("cpv_code").agg(eur=("total_value", "sum"), co2=("co2_estimate", "sum"),
                                      capped=("co2_basis", lambda s: int((s == "spend_capped").sum())))
    g = g[g.eur > 0]
    g["kg_per_eur"] = g.co2 / g.eur
    high = g[(g.kg_per_eur > cap) & ~g.index.isin(allow)]
    big = high[high.co2 >= min_co2_kg]
    capped = int(g.capped.sum())
    det = [f"{c}: {r.kg_per_eur:.2f} kg CO2e/EUR (EUR {r.eur:,.0f})" for c, r in high.iterrows()]
    det += [f"{c}: {int(r.capped)} cap hits" for c, r in g[g.capped > 0].iterrows()]
    return Result(f"intensity and cap {muni}", _status(len(big) > 0, capped > 0 or len(high) > 0),
                  f"{muni}: {capped} cap hits; {len(high)} codes above {cap} kg CO2e/EUR; "
                  f"max {g.kg_per_eur.max():.2f}", det)


# ---------------------------------------------------------------------------
# 6. spend / price = kg and kg x factor = CO2
# ---------------------------------------------------------------------------

def check_arithmetic(muni: str, tx: pd.DataFrame, cost: str, goods: pd.DataFrame, overrides: pd.DataFrame,
                     cap: float) -> Result:
    det, fail = [], False
    # (a) rows priced by a reviewed override: mass = spend / price
    key = tx.get("weight_key", pd.Series("", index=tx.index)).astype(str)
    price = dict(zip(overrides["key"].astype(str), overrides["price_eur_per_kg"]))
    sel = (tx.get("weight_method", "") == "spend_div_price") & key.map(lambda k: pd.notna(price.get(k)))
    sel &= pd.to_numeric(tx[cost], errors="coerce") > 0
    exp_kg = pd.to_numeric(tx.loc[sel, cost]) / key[sel].map(price).astype(float)
    got_kg = pd.to_numeric(tx.loc[sel, "Menge (in Gramm)"], errors="coerce") / 1000
    off = (exp_kg - got_kg).abs() > exp_kg.abs() * 1e-4 + 1e-6
    if off.any():
        fail = True
        det.append(f"{int(off.sum())} of {int(sel.sum())} override-priced rows: mass != spend / price")
    # (b) per code and period: quantity in the table = sum of the rows' mass; CO2 = kg x factor (+ spend part)
    g = goods.copy()
    rows_g = tx[pd.to_numeric(tx[cost], errors="coerce") > 0].groupby("cpv_code")["Menge (in Gramm)"].sum(min_count=1)
    tab_g = g.groupby("cpv_code")["quantity_g"].sum(min_count=1)
    both = pd.concat([rows_g.rename("rows"), tab_g.rename("table")], axis=1).dropna(subset=["table"]).fillna(0.0)
    bad_q = both[(both.rows - both.table).abs() > both.table.abs() * 1e-6 + 1.0]
    if len(bad_q):
        fail = True
        det.append(f"{len(bad_q)} codes: table quantity != sum of row masses (e.g. {list(bad_q.index[:3])})")
    f, q_g = g["co2_factor"], g["quantity_g"]
    mass = (g["co2_unit"].astype(str) == "kg") & f.notna() & (q_g > 0)
    rate = g["co2_eur_factor"].clip(upper=cap)
    exp = (q_g / 1000 * f) + g["value_no_weight"].fillna(0).where(g["value_no_weight"].fillna(0) > 0, 0) * rate.fillna(0)
    diff = (exp - g["co2_estimate"]).abs()[mass]
    bad_c = diff[diff > g.loc[mass, "co2_estimate"].abs() * REL_TOL + 1e-6]
    if len(bad_c):
        fail = True
        det.append(f"{len(bad_c)} mass-based table rows: CO2 != kg x factor (+ spend part)")
    return Result(f"arithmetic {muni}", _status(fail),
                  f"{muni}: {int(sel.sum())} override-priced rows, {len(both)} codes, {int(mass.sum())} table rows checked",
                  det)


# ---------------------------------------------------------------------------
# 7. No backup config files in dataset-pipeline/
# ---------------------------------------------------------------------------

def check_dataset_configs(dataset_dir: Path) -> Result:
    configs = {}
    for p in iter_municipality_json_files(dataset_dir):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("table"):
            configs[p.name] = d["table"]
    det = [f"{n}: name looks like a backup" for n in configs if BACKUP_NAME.search(Path(n).stem)]
    tables = pd.Series(configs)
    det += [f"{t}: read by {list(tables[tables == t].index)}" for t in tables[tables.duplicated()].unique()]
    det += [f"{n}: table {t} missing" for n, t in configs.items() if not (dataset_dir / t).exists()]
    return Result("dataset configs", _status(bool(det)), f"{len(configs)} municipality configs: {sorted(configs)}", det)


# ---------------------------------------------------------------------------
# 8. Booking account vs CPV division
# ---------------------------------------------------------------------------

def check_account_misfits(muni: str, tx: pd.DataFrame, cost: str, factors: pd.Series, min_share: float = 0.02) -> Result:
    """Heuristic: per account, the CPV divisions that carry at least min_share of its goods spend are its normal
    divisions; goods rows in other divisions are misfits. Reports their spend and estimated CO2."""
    amt = pd.to_numeric(tx[cost], errors="coerce").fillna(0.0)
    g = tx[tx["item_type"].astype(str).isin(GOODS) & (amt > 0) & (ACCOUNT_COL in tx.columns)].copy()
    if g.empty:
        return Result(f"account vs CPV {muni}", "PASS", f"{muni}: no goods rows", [])
    g["eur"] = amt[g.index]
    g["div"] = g["cpv_code"].astype(str).str[:2]
    share = g.groupby([ACCOUNT_COL, "div"]).eur.sum() / g.groupby(ACCOUNT_COL).eur.sum()
    normal = set(share[share >= min_share].index)
    mis = g[[(a, d) not in normal for a, d in zip(g[ACCOUNT_COL], g["div"])]]
    co2 = (pd.to_numeric(mis["Menge (in Gramm)"], errors="coerce").fillna(0) / 1000 * mis["cpv_code"].map(factors).fillna(0)).sum()
    return Result(f"account vs CPV {muni}", _status(False, len(mis) > 0),
                  f"{muni}: {len(mis)} goods rows outside their account's usual divisions, EUR {mis.eur.sum():,.0f}, "
                  f"about {co2 / 1000:.1f} t CO2e", [])


# ---------------------------------------------------------------------------
# 9. Replace map: a later bucket must not overwrite an earlier canonical name
# ---------------------------------------------------------------------------

def check_replace_order(name: str, replace_map: dict) -> Result:
    det = []
    for column, mapping in (replace_map or {}).items():
        items = list(mapping.items())
        for j, (canon_y, spec_y) in enumerate(items):
            variants = (spec_y.get("variants") or []) if isinstance(spec_y, dict) else (spec_y or [])
            for canon_x, _ in items[:j]:
                if canon_x == canon_y:
                    continue
                for v in variants:
                    # Compare as the pipeline matches: case-insensitive substring, spaces kept
                    # ("Schlauch " does not hit "Schlauchwagen"; replace_terms.apply_replace_map).
                    vv = str(v).lower()
                    if vv.strip() and vv in canon_x.lower():
                        det.append(f"{column}: bucket '{canon_y}' (variant '{v}') overwrites the earlier '{canon_x}'")
    return Result(f"replace map order {name}", _status(bool(det)), f"{name}: {len(det)} conflicts", det)


# ---------------------------------------------------------------------------
# 10. Ties in the ABC tables are ordered deterministically
# ---------------------------------------------------------------------------

def check_tie_order(abc_value=abc_by_value, abc_co2=abc_by_co2) -> Result:
    """Codes with equal value must follow each other in cpv_code order. An unstable sort keeps the order of ties
    to chance (on large inputs, numpy's default sort is not stable), so the cumulative shares, and at a class
    boundary the class, could differ between machines. Tested on 400 codes with 8 distinct values."""
    codes = [f"{30000000 + 7919 * i % 9000000:08d}-0" for i in range(400)]
    df = pd.DataFrame({"cpv_code": codes, "cpv_division": [c[:2] for c in codes], "cpv_label": "x",
                       "total_value": [float(1 + i % 8) for i in range(400)], "line_count": 1})
    df["co2_estimate"] = df["total_value"]
    det = []
    for fn, col in ((abc_value, "total_value"), (abc_co2, "total_co2_kg")):
        out = fn(df)
        for v, grp in out.groupby(col, sort=False):
            if list(grp["cpv_code"]) != sorted(grp["cpv_code"]):
                det.append(f"{fn.__name__}: codes tied at {v} are not in cpv_code order")
                break
    return Result("ABC tie order", _status(bool(det)), "tied codes ordered by cpv_code" if not det else "order of ties not fixed", det)


# ---------------------------------------------------------------------------
# 11. Waste/scrap and artefact activities in the bridge cache and the overrides
# ---------------------------------------------------------------------------

def check_activities(entries: dict[str, str], used: set[str], allow: set[str]) -> list[Result]:
    """entries: cpv_code -> activity text (cache and overrides, overrides win). Only codes used in the run count."""
    out = []
    for label, pats in (("waste/scrap activities", WASTE_PATTERNS), ("artefact inputs", ARTEFACT_PATTERNS)):
        rx = re.compile("|".join(pats), re.I)
        hits = {c: a for c, a in entries.items() if c in used and c not in allow
                and any(rx.search(part.strip()) for part in re.split(r"\+|\||:|%", a))}
        det = [f"{c}: {a[:110]}" for c, a in sorted(hits.items())]
        fail = bool(hits) and label.startswith("waste")
        out.append(Result(label, _status(fail, bool(hits)), f"{len(hits)} codes used in this run", det))
    return out


# ---------------------------------------------------------------------------
# 12. Empty weight estimates
# ---------------------------------------------------------------------------

def check_empty_estimates(estimates: dict) -> Result:
    """estimates: the "items" of dataset-pipeline/weight_estimates.json (one model answer per product text)."""
    keys = ("price_eur_per_kg", "unit_mass_kg", "piece_mass_kg", "piece_price_eur", "bulk_price_eur_per_t")

    def empty(e):
        if not isinstance(e, dict):
            return True
        return not any(isinstance(e.get(k), (int, float)) and e.get(k) > 0 for k in keys)
    n = len(estimates)
    k = sum(empty(e) for e in estimates.values())
    return Result("empty weight estimates", _status(False, k > 0), f"{k} of {n} cached weight estimates are empty "
                  f"({100 * k / n if n else 0:.1f} %); their rows fall to the next mass rule", [])


# ---------------------------------------------------------------------------
# 13. Package versions vs the pinned environment
# ---------------------------------------------------------------------------

def check_versions(freeze_text: str, installed: dict[str, str]) -> Result:
    pinned = dict(l.strip().split("==", 1) for l in freeze_text.splitlines() if "==" in l and not l.startswith("#"))
    det = [f"{p}: pinned {v}, installed {installed.get(p.lower())}" for p, v in pinned.items()
           if installed.get(p.lower()) != v]
    return Result("package versions", _status(False, bool(det)), f"{len(pinned)} pinned, {len(det)} differ", det)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _allowlist(dataset_dir: Path) -> dict[str, set[str]]:
    p = dataset_dir / "prerun_allowlist.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: {str(e["code"]) for e in v} for k, v in d.items()}  # each entry: {"code", "reason", "by", "date"}


def run_all(cfg=CONFIG, freeze: Path | None = None) -> list[Result]:
    ds, out = cfg.resolve(cfg.dataset_dir), cfg.resolve(cfg.output_dir)
    allow = _allowlist(ds)
    cap = float(getattr(cfg, "co2_spend_intensity_cap", 5.0) or 5.0)
    overrides = pd.read_excel(cfg.resolve(cfg.weight_overrides_path)) if hasattr(cfg, "weight_overrides_path") \
        else pd.read_excel(ds / "weight_overrides.xlsx")
    res = [check_dataset_configs(ds), check_tie_order()]
    used, entries = set(), {}
    cache_p = cfg.resolve(cfg.co2_llm_cache_path)
    if cache_p.exists():
        for c, e in json.loads(cache_p.read_text(encoding="utf-8")).items():
            entries[c] = str(e.get("lca_proxy_activity") or "")
    lca = pd.read_excel(cfg.resolve(cfg.co2_overrides_path))
    entries.update({str(c): str(a) for c, a in zip(lca["cpv_code"], lca["lca_proxy_activity"])})
    for rc in load_run_configs(cfg):
        m, jd = rc.municipality_label, rc.json_data
        cols = jd.get("columns", {})
        cost = cols["Cost"]
        d = out / rc.out_dir.name
        tx = pd.read_excel(d / f"{m}_transactions_with_cpv.xlsx")
        goods = pd.concat([pd.read_excel(d / f"{m}_consumables.xlsx"), pd.read_excel(d / f"{m}_capital_goods.xlsx")])
        tracks = {"goods": float(goods["total_value"].sum()),
                  "fuel": float(pd.read_excel(d / f"{m}_fuels.xlsx")["total_value"].sum())}
        used |= set(goods.loc[goods["total_value"] > 0, "cpv_code"].astype(str))
        factors = goods.groupby("cpv_code")["co2_factor"].first()
        res += [
            check_reconciliation(m, ledger_total(pd.read_excel(rc.table_file_path), jd), tx, cost, tracks),
            check_spend_without_estimate(m, goods, allow.get("spend_without_estimate", set())),
            check_without_cpv(m, tx, cost),
            check_nan_text(m, tx, [c for c in (cols.get("Products"), "raw_text", "product_norm") if c], cost),
            check_intensity(m, goods, cap, allow.get("intensity", set())),
            check_arithmetic(m, tx, cost, goods, overrides, cap),
            check_account_misfits(m, tx, cost, factors),
            check_replace_order(m, jd.get("replace") or {}),
        ]
    res += check_activities(entries, used, allow.get("activities", set()))
    est_p = ds / "weight_estimates.json"
    if est_p.exists():
        res.append(check_empty_estimates(json.loads(est_p.read_text(encoding="utf-8")).get("items", {})))
    if freeze and freeze.exists():
        from importlib import metadata
        installed = {d.metadata["Name"].lower(): d.version for d in metadata.distributions()}
        res.append(check_versions(freeze.read_text(encoding="utf-8"), installed))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="write the full report (with details) to this file")
    ap.add_argument("--freeze", help="pinned package list (pip freeze) to compare with")
    ap.add_argument("--details", action="store_true", help="print the details of WARN and FAIL checks")
    a = ap.parse_args(argv)
    res = run_all(freeze=Path(a.freeze) if a.freeze else None)
    for r in res:
        print(f"{r.status:4}  {r.name}: {r.summary}")
        if a.details and r.status != "PASS":
            for x in r.details[:40]:
                print(f"        - {x}")
    if a.json:
        Path(a.json).write_text(json.dumps([r.__dict__ for r in res], indent=1, ensure_ascii=False), encoding="utf-8")
    n_fail = sum(r.status == "FAIL" for r in res)
    print(f"{len(res)} checks: {sum(r.status == 'PASS' for r in res)} pass, "
          f"{sum(r.status == 'WARN' for r in res)} warn, {n_fail} fail")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
