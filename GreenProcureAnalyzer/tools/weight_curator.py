"""Estimate the weight of every purchased product with the language model.

Writes ``dataset-pipeline/weight_estimates.json``, read by ``pipeline/weights.py``:

  items   per distinct product text: piece goods get the mass and price of one
          piece, bulk goods a price per tonne and a density; confidence
  shares  per multi-product line: each product's share of the line's cost

Quantities stated in the text are parsed deterministically
(``weights.parse_quantity``), never by the model. Weights are computed in
``pipeline/weights.py``. Reviewed corrections go into
``dataset-pipeline/weight_overrides.xlsx`` (kind, key, fields, source, reason), which
this tool never writes.

Rows are taken exactly as the pipeline sees them: time filter, then the line
split. Texts rejected by the uninformative or service gates are skipped.

    python tools/weight_curator.py                  # estimate everything missing
    python tools/weight_curator.py --sample 50      # top 50 texts by spend
    python tools/weight_curator.py --match "salz|müllsäcke"   # texts matching a regex
    python tools/weight_curator.py --report         # coverage of the estimates
    python tools/weight_curator.py --review-export  # review sheet (after a pipeline run)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from GreenProcureAnalyzer.config import CONFIG
    from GreenProcureAnalyzer import llm_usage
    from GreenProcureAnalyzer.dataset_config import load_run_configs, load_table
    from GreenProcureAnalyzer.pipeline.item_split import as_text, split_multi_item_lines, split_segments
    from GreenProcureAnalyzer.pipeline.time_filter import filter_time
    from GreenProcureAnalyzer.pipeline.normalize import normalize_text, normalize_text_lower
    from GreenProcureAnalyzer.pipeline.replace_terms import apply_replace_map
    from GreenProcureAnalyzer.pipeline import weights as W
else:
    from ..config import CONFIG
    from .. import llm_usage
    from ..dataset_config import load_run_configs, load_table
    from ..pipeline.item_split import as_text, split_multi_item_lines, split_segments
    from ..pipeline.time_filter import filter_time
    from ..pipeline.normalize import normalize_text, normalize_text_lower
    from ..pipeline.replace_terms import apply_replace_map
    from ..pipeline import weights as W

_ITEM_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "sold_as": {"type": "string", "enum": ["piece", "bulk"]},
            "piece_mass_kg": {"type": "number"},
            "piece_price_eur": {"type": "number"},
            "bulk_price_eur_per_t": {"type": "number"},
            "bulk_density_t_per_m3": {"type": "number"},
            "confidence": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["id", "sold_as", "piece_mass_kg", "piece_price_eur",
                     "bulk_price_eur_per_t", "bulk_density_t_per_m3", "confidence", "reason"],
    }}},
    "required": ["results"],
}

_SHARE_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "shares": {"type": "array", "items": {"type": "number"}},
            "reason": {"type": "string"},
        },
        "required": ["id", "shares", "reason"],
    }}},
    "required": ["results"],
}

_ITEM_PROMPT = (
    "You estimate the physical weight of goods bought by small Austrian "
    "municipalities (Carinthia, 2018-2022). Each item is a German ledger "
    "description of one product, with its booking context and a few net "
    "amounts in EUR of single purchases. Where the text states a quantity, it "
    "is given as 'quantity_in_text'.\n"
    "For EACH item return:\n"
    "- sold_as: 'piece' for goods bought as countable items or packs (tools, "
    "devices, bags, boxes of paper, meters, signs), 'bulk' for goods bought by "
    "weight or volume (gravel, grit, chemicals, salt, soil, sand).\n"
    "For 'piece' goods, both of these must be positive estimates, never 0:\n"
    "- piece_mass_kg: the mass in kg of ONE piece or pack as sold. Think about "
    "what the object is made of and how big it is.\n"
    "- piece_price_eur: the typical net price in Austria of ONE such piece or "
    "pack.\n"
    "For 'bulk' goods, both of these must be positive estimates, never 0:\n"
    "- bulk_price_eur_per_t: the typical net delivered price in Austria per "
    "tonne.\n"
    "- bulk_density_t_per_m3: the bulk density in tonnes per m3.\n"
    "Set the two fields of the other type to 0.\n"
    "Prices are what a municipality pays for the finished product (trade or "
    "retail), not raw-material prices. For scale: a 25 kg bag of cement costs "
    "about 8 EUR, a 2.5 kg ream box of copy paper about 5 EUR, a 1.5 kg cordless "
    "drill about 150 EUR, loose topsoil about 25 EUR per tonne. The amounts are "
    "context only; do not derive the price from them.\n"
    "- confidence: 0.0-1.0.\n"
    "- reason: at most 15 English words stating the mass and price you assumed.\n\n"
    "Return strict JSON: {\"results\": [{\"id\": N, \"sold_as\": \"piece\", "
    "\"piece_mass_kg\": 0.0, \"piece_price_eur\": 0.0, \"bulk_price_eur_per_t\": 0.0, "
    "\"bulk_density_t_per_m3\": 0.0, \"confidence\": 0.0, \"reason\": \"..\"}]}\n\n"
    "Items:\n"
)

_SHARE_PROMPT = (
    "Each item is one ledger line from an Austrian municipality that names "
    "several products bought together for one net amount in EUR. For EACH line, "
    "return the share of the amount that each listed product accounts for, as "
    "fractions in the order given, summing to 1. Use quantities stated in the "
    "text where present, otherwise typical relative value: in 'Lärchenholz, "
    "Schrauben' the timber carries most of the cost. If nothing distinguishes "
    "the products, return equal shares. reason: at most 15 English words.\n\n"
    "Return strict JSON: {\"results\": [{\"id\": N, \"shares\": [0.5, 0.5], "
    "\"reason\": \"..\"}]}\n\nItems:\n"
)


def _chat(model: str, prompt: str, schema: dict) -> str:
    from ollama import chat as ollama_chat
    resp = ollama_chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 8192},
        format=schema,
        think=False,  # qwen3 needs thinking disabled to answer in the schema
    )
    llm_usage.record(resp, "weight_curator")
    return resp["message"]["content"] if isinstance(resp, dict) else resp.message.content


# ---------------------------------------------------------------------------
# Mining: the rows exactly as the pipeline sees them after the split
# ---------------------------------------------------------------------------

def _gate(words: list) -> re.Pattern | None:
    words = [w for w in words if str(w).strip()]
    if not words:
        return None
    # "=word" matches only the whole text, as in the CPV classifier's gate
    alts = [r"^" + re.escape(str(w)[1:].lower()) + r"$" if str(w).startswith("=")
            else r"\b" + re.escape(str(w).lower()) + r"\b" for w in words]
    return re.compile("|".join(alts))


def _context_columns(df: pd.DataFrame, cols: dict) -> list[str]:
    """The two best-populated categorical booking columns (budget item, account)."""
    key_cols = {cols.get(k) for k in ("Products", "Cost", "Date", "Year", "Quantity")}

    def ok(c) -> bool:
        if c in key_cols or str(c).startswith("Unnamed"):
            return False
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            return False
        return 1 < s.nunique(dropna=True) <= 150 and s.notna().mean() > 0.3

    return sorted([c for c in df.columns if ok(c)],
                  key=lambda c: df[c].notna().mean(), reverse=True)[:2]


def split_rows(cfg) -> list[tuple]:
    """[(rc, split frame, context columns)] for every municipality."""
    out = []
    for rc in load_run_configs(cfg):
        if not Path(rc.table_file_path).exists():
            continue
        df = filter_time(rc, load_table(rc.table_file_path, rc.json_data), cfg)
        df["raw_text"] = df[rc.product_col].map(as_text)
        df = split_multi_item_lines(df, rc.product_col, cost_col=rc.cost_col,
                                    quantity_col=rc.quantity_col, raw_text_col="raw_text")
        ctx = [c for c in (rc.json_data.get("context_columns") or []) if c in df.columns]
        out.append((rc, df, ctx or _context_columns(df, rc.json_data.get("columns", {}))))
    return out


def _cpv_cache(cfg) -> dict:
    p = cfg.resolve(cfg.cpv_cache_path)
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def _not_goods(cfg, cache: dict):
    """Predicate on a canonical term: True if its cached CPV code is a fuel or service."""
    divs = {str(d).zfill(2) for d in list(cfg.fuel_cpv_divisions) + list(cfg.service_cpv_divisions)}

    def check(canonical_key: str) -> bool:
        c = cache.get(canonical_key) or {}
        if str(c.get("decision", "")).upper() == "SERVICE":
            return True
        return str(c.get("cpv_code", "") or "")[:2] in divs
    return check


def mine(cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(items, lines, rows): distinct product texts, distinct multi-product
    lines, and one record per goods row (for observed prices).

    Texts the gates reject, and texts whose cached CPV code is a fuel or a
    service, are skipped: they never receive an emission factor.
    """
    skip = [p for p in (_gate(cfg.uninformative_keywords), _gate(cfg.service_keywords)) if p]
    cache = _cpv_cache(cfg)
    not_goods = _not_goods(cfg, cache)
    item_rows, line_rows = [], []
    for rc, df, ctx_cols in split_rows(cfg):
        muni = rc.municipality_label
        canon = apply_replace_map(df[[rc.product_col]].assign(
            **{rc.product_col: df[rc.product_col].map(normalize_text)}),
            {rc.product_col: (rc.json_data.get("replace") or {}).get(rc.product_col, {})}
        )[rc.product_col].map(normalize_text_lower)
        cost = pd.to_numeric(df[rc.cost_col], errors="coerce")
        line_total = cost.groupby(df["split_parent"]).transform("sum")
        keep_parent: set = set()
        for i in range(len(df)):
            text = as_text(df[rc.product_col].iat[i])
            key = W.item_key(text)
            if not key or any(p.search(key) for p in skip) or not_goods(canon.iat[i]):
                continue
            keep_parent.add(df["split_parent"].iat[i])
            ctx = "; ".join(f"{c}='{df[c].iat[i]}'" for c in ctx_cols
                            if pd.notna(df[c].iat[i]) and str(df[c].iat[i]).strip())
            n_seg = int(df["segment_count"].iat[i])
            item_rows.append((key, text, muni, float(line_total.iat[i]) / n_seg,
                              ctx, df["raw_text"].iat[i], canon.iat[i],
                              str((cache.get(canon.iat[i]) or {}).get("cpv_code") or ""), n_seg == 1))
        totals = cost.groupby(df["split_parent"]).sum()
        firsts = df.drop_duplicates("split_parent").set_index("split_parent")
        for sp, tot in totals.items():
            n = int(firsts.at[sp, "segment_count"])
            if n > 1 and sp in keep_parent:
                line_rows.append((W.line_key(firsts.at[sp, "raw_text"], n), firsts.at[sp, "raw_text"],
                                  muni, float(tot)))

    it = pd.DataFrame(item_rows, columns=["key", "text", "muni", "spend", "context", "line",
                                          "canon", "cpv_code", "single"])
    items = it.groupby("key").agg(
        text=("text", "first"), spend=("spend", "sum"), n=("spend", "size"),
        munis=("muni", lambda s: ",".join(sorted(set(s)))),
        context=("context", lambda s: next((x for x in s if x), "")),
        amounts=("spend", lambda s: [round(x, 2) for x in s.sort_values(ascending=False).head(3)]),
        lines=("line", lambda s: list(dict.fromkeys(s))[:2]),
        canon=("canon", "first"), cpv_code=("cpv_code", "first"),
    ).sort_values("spend", ascending=False)

    ln = pd.DataFrame(line_rows, columns=["key", "raw", "muni", "total"])
    lines = ln.groupby("key").agg(raw=("raw", "first"), total=("total", "sum"), n=("total", "size"),
                                  munis=("muni", lambda s: ",".join(sorted(set(s))))
                                  ).sort_values("total", ascending=False)
    return items, lines, it


# ---------------------------------------------------------------------------
# Estimates file
# ---------------------------------------------------------------------------

def estimates_path(cfg) -> Path:
    return cfg.resolve(cfg.dataset_dir) / "weight_estimates.json"


def load_raw(cfg) -> dict:
    p = estimates_path(cfg)
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return {"items": {}, "shares": {}}


def save_raw(cfg, data: dict) -> None:
    data["_comment"] = ("Model-estimated weight parameters per product text and cost shares per "
                        "multi-product line; read by pipeline/weights.py. Corrections belong in "
                        "weight_overrides.xlsx.")
    data["_updated"] = datetime.now().isoformat(timespec="seconds")
    p = estimates_path(cfg)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    tmp.replace(p)


def _progress(label: str, done: int, total: int, started: float, batch_s: float) -> None:
    rate = (time.time() - started) / max(done, 1)
    print(f"  [weights] {label}: {done}/{total}  batch {batch_s:.0f}s  "
          f"eta {rate * (total - done) / 60:.0f} min", flush=True)


def estimate_items(cfg, data: dict, todo: pd.DataFrame, model: str, batch_size: int) -> None:
    total, started = len(todo), time.time()
    print(f"  [weights] items: {total} texts with {model}, batches of {batch_size}", flush=True)
    for start in range(0, total, batch_size):
        batch = todo.iloc[start:start + batch_size]
        payload = []
        for k, (key, r) in enumerate(batch.iterrows()):
            item = {"id": k, "text": r["text"], "amounts_eur": r["amounts"]}
            q, u = W.parse_quantity(r["text"])
            if q:
                item["quantity_in_text"] = f"{q:g} {u}"
            if r["context"]:
                item["booking"] = r["context"]
            full = [ln for ln in r["lines"] if W.item_key(ln) != key]
            if full:
                item["full_ledger_line"] = full[0]
            payload.append(item)
        t0 = time.time()
        try:
            parsed = json.loads(_chat(model, _ITEM_PROMPT + json.dumps(payload, ensure_ascii=False),
                                      _ITEM_SCHEMA))
            by_id = {int(r["id"]): r for r in parsed.get("results", []) if "id" in r}
        except Exception as e:  # noqa: BLE001
            print(f"  [weights] item batch {start} failed: {e}", flush=True)
            by_id = {}
        for k, (key, r) in enumerate(batch.iterrows()):
            res = by_id.get(k)
            if not res:
                continue
            data["items"][key] = dict(
                derive_params(r["text"], res), text=r["text"],
                confidence=round(float(res.get("confidence") or 0), 2),
                reason=str(res.get("reason", ""))[:160], model=model,
            )
        save_raw(cfg, data)
        _progress("items", min(start + batch_size, total), total, started, time.time() - t0)


def derive_params(text: str, res: dict) -> dict:
    """Weight parameters for pipeline/weights.py from the model's raw answer.

    The quantity comes from the text (parse_quantity), never from the model.
    EUR/kg is derived, never asked for: models are far better at "what does
    one water meter cost" than at abstract prices per kg.
    """
    q, unit = W.parse_quantity(text)
    sold_as = str(res.get("sold_as", "bulk")).lower()
    piece_mass = float(res.get("piece_mass_kg") or 0)
    piece_price = float(res.get("piece_price_eur") or 0)
    bulk_t = float(res.get("bulk_price_eur_per_t") or 0)
    density = float(res.get("bulk_density_t_per_m3") or 0)
    if sold_as == "piece":
        unit_mass = piece_mass
        price_per_kg = piece_price / piece_mass if piece_mass > 0 and piece_price > 0 else 0.0
    else:
        unit_mass = density * 1000.0 if unit == "m3" else piece_mass
        price_per_kg = bulk_t / 1000.0
    return {
        "stated_quantity": q, "stated_unit": unit, "sold_as": sold_as,
        "unit_mass_kg": round(unit_mass, 6), "price_eur_per_kg": round(price_per_kg, 6),
        "piece_mass_kg": piece_mass, "piece_price_eur": piece_price,
        "bulk_price_eur_per_t": bulk_t, "bulk_density_t_per_m3": density,
    }


def compute_observed(data: dict, rows: pd.DataFrame, min_obs: int = 3,
                     band: tuple[float, float] = (0.1, 10.0)) -> int:
    """Attach observed prices from the ledger itself to items without a quantity.

    A single-product line whose text states a quantity reveals its own price:
    EUR per kg (mass), per m3 (volume) or per piece. For an item without a
    stated quantity, the median over at least ``min_obs`` such lines is used:
    of the same canonical term (any unit), else of the same CPV code (kg and
    m3 only; a per-piece price says nothing across a whole code). It is
    converted to EUR/kg with the item's own piece mass or density, and used
    only if it lies within ``band`` times the model's own price for the item;
    otherwise the model price stays and the item is marked for review.
    Returns the number of items that received an observed price.
    """
    obs = []
    for r in rows[rows["single"]].itertuples():
        q, unit = W.parse_quantity(r.text)
        if q > 0 and r.spend > 0:
            obs.append((r.canon, r.cpv_code, unit, r.spend / q))
    ob = pd.DataFrame(obs, columns=["canon", "cpv_code", "unit", "price"])

    def med(level: str, value: str, unit: str):
        s = ob[(ob[level] == value) & (ob["unit"] == unit)]["price"]
        return (float(s.median()), len(s)) if len(s) >= min_obs and value else (None, 0)

    units = {"canon": ("kg", "m3", "piece"), "cpv_code": ("kg", "m3")}
    first = rows.drop_duplicates("key").set_index("key")
    n = 0
    for key, rec in data["items"].items():
        for f in ("observed_price_eur_per_kg", "observed_basis", "observed_rejected"):
            rec.pop(f, None)
        if key not in first.index or float(rec.get("stated_quantity") or 0) > 0:
            continue
        canon, code = first.at[key, "canon"], first.at[key, "cpv_code"]
        conv = {"kg": 1.0,
                "m3": float(rec.get("bulk_density_t_per_m3") or 0) * 1000.0,
                "piece": float(rec.get("piece_mass_kg") or 0)}
        model = float(rec.get("price_eur_per_kg") or 0)
        done = False
        for level, value in (("canon", canon), ("cpv_code", code)):
            for unit in units[level]:
                p, k = med(level, value, unit)
                if not p or conv[unit] <= 0:
                    continue
                price = p / conv[unit]
                basis = f"{level} '{value}': median {p:.4g} EUR/{unit} over {k} lines"
                if model > 0 and not (band[0] <= price / model <= band[1]):
                    rec["observed_rejected"] = f"{basis} -> {price:.4g} EUR/kg vs model {model:.4g}"
                    continue
                rec["observed_price_eur_per_kg"] = round(price, 6)
                rec["observed_basis"] = basis
                rec.pop("observed_rejected", None)
                n += 1
                done = True
                break
            if done:
                break
    return n


def estimate_shares(cfg, data: dict, todo: pd.DataFrame, model: str, batch_size: int) -> None:
    total, started = len(todo), time.time()
    print(f"  [weights] shares: {total} multi-product lines, batches of {batch_size}", flush=True)
    for start in range(0, total, batch_size):
        batch = todo.iloc[start:start + batch_size]
        segs = {k: split_segments(r["raw"]) for k, (_, r) in enumerate(batch.iterrows())}
        payload = [{"id": k, "line": r["raw"], "products": segs[k],
                    "amount_eur": round(r["total"] / max(r["n"], 1), 2)}
                   for k, (_, r) in enumerate(batch.iterrows())]
        t0 = time.time()
        try:
            parsed = json.loads(_chat(model, _SHARE_PROMPT + json.dumps(payload, ensure_ascii=False),
                                      _SHARE_SCHEMA))
            by_id = {int(r["id"]): r for r in parsed.get("results", []) if "id" in r}
        except Exception as e:  # noqa: BLE001
            print(f"  [weights] share batch {start} failed: {e}", flush=True)
            by_id = {}
        for k, (key, r) in enumerate(batch.iterrows()):
            res = by_id.get(k)
            s = W._parse_shares(res.get("shares")) if res else None
            if not s or len(s) != len(segs[k]):
                continue
            data["shares"][key] = {"line": r["raw"], "segments": segs[k],
                                   "shares": [round(x, 4) for x in s],
                                   "reason": str(res.get("reason", ""))[:160], "model": model}
        save_raw(cfg, data)
        _progress("shares", min(start + batch_size, total), total, started, time.time() - t0)


# ---------------------------------------------------------------------------
# Review export (after a pipeline run with the estimates applied)
# ---------------------------------------------------------------------------

def _factors(cfg) -> dict[str, float]:
    """kg CO2e per kg per CPV code: bridge cache, curated overrides on top."""
    f: dict[str, float] = {}
    p = cfg.resolve(cfg.co2_llm_cache_path)
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            for code, r in json.load(fh).items():
                if str(r.get("unit", "kg")) == "kg" and W._num(r.get("co2_factor")) is not None:
                    f[code] = float(r["co2_factor"])
    ov = cfg.resolve(cfg.co2_overrides_path)
    if ov.exists():
        for _, r in pd.read_excel(ov).iterrows():
            if str(r.get("unit", "kg")) == "kg" and W._num(r.get("co2_factor")) is not None:
                f[str(r["cpv_code"]).strip()] = float(r["co2_factor"])
    return f


def review_export(cfg, coverage: float = 0.95) -> Path:
    items, shares = W.load_estimates(cfg.resolve(cfg.dataset_dir))
    factors = _factors(cfg)
    rows = []
    for rc in load_run_configs(cfg):
        p = cfg.resolve(cfg.output_dir) / rc.out_dir.name / f"{rc.municipality_label}_transactions_with_cpv.xlsx"
        if not p.exists():
            continue
        t = pd.read_excel(p)
        t = t[t["item_type"].isin(["consumable", "capital_good"])].copy()
        t["muni"] = rc.municipality_label
        t["spend"] = pd.to_numeric(t[rc.cost_col], errors="coerce")
        t["kg"] = pd.to_numeric(t[rc.quantity_col], errors="coerce") / 1000
        t["excel_kg"] = pd.to_numeric(t.get("quantity_excel_g"), errors="coerce") / 1000
        t["factor"] = t["cpv_code"].astype(str).map(factors)
        t["co2_kg"] = t["kg"] * t["factor"]
        rows.append(t)
    if not rows:
        raise SystemExit("[weights] no transactions_with_cpv exports; run the pipeline first")
    t = pd.concat(rows, ignore_index=True)

    g = t.groupby(["muni", "weight_key"]).agg(
        text=("raw_text", "first"), cpv_code=("cpv_code", "first"), cpv_label=("cpv_label", "first"),
        lines=("spend", "size"), spend=("spend", "sum"), kg=("kg", "sum"),
        excel_kg=("excel_kg", lambda s: s.sum(min_count=1)), co2_kg=("co2_kg", "sum"),
        method=("weight_method", "first"), source=("weight_source", "first"),
    ).reset_index()
    for f in ("stated_quantity", "stated_unit", "unit_mass_kg", "price_eur_per_kg", "confidence", "reason"):
        g[f] = g["weight_key"].map(lambda k, f=f: (items.get(k) or {}).get(f))
    g = g.rename(columns={"reason": "model_reason"})

    # What the weight actually rests on, so a reader never has to infer it from
    # the model's reason (which is not used when a text or ledger price applies).
    ov_reason: dict = {}
    ovp = cfg.resolve(cfg.dataset_dir) / "weight_overrides.xlsx"
    if ovp.exists():
        for _, r in pd.read_excel(ovp).iterrows():
            ov_reason[str(r.get("key", "")).strip()] = str(r.get("reason", "") or "")
    g["review_reason"] = g["weight_key"].map(ov_reason).fillna("")
    basis, used = [], []
    for _, r in g.iterrows():
        rec = items.get(r["weight_key"]) or {}
        m = r["method"]
        if m == "stated_mass":
            basis.append(f"quantity in text: {W._num(r['stated_quantity']) or 0:g} kg")
            used.append(r["spend"] / r["kg"] if r["kg"] else None)
        elif m == "count_x_unit_mass":
            basis.append(f"count in text x mass: {W._num(r['stated_quantity']) or 0:g} {r['stated_unit']} x "
                         f"{W._num(r['unit_mass_kg']) or 0:g} kg")
            used.append(r["spend"] / r["kg"] if r["kg"] else None)
        elif m == "spend_div_observed_price":
            basis.append("ledger price, " + str(rec.get("observed_basis", "")))
            used.append(W._num(rec.get("observed_price_eur_per_kg")))
        elif m == "spend_div_price":
            basis.append("reviewed price" if str(r["source"]).startswith("review") else "model price (gross)")
            used.append(W._num(r["price_eur_per_kg"]))
        else:
            basis.append("no weight (spend fallback in the CO2 step)")
            used.append(None)
    g["weight_basis"] = basis
    g["price_used_eur_per_kg"] = used
    g["factor_kgco2_per_kg"] = g["co2_kg"] / g["kg"]
    g["implied_eur_per_kg"] = g["spend"] / g["kg"]
    g["spend_based_kg"] = g["spend"] / pd.to_numeric(g["price_eur_per_kg"], errors="coerce")

    ratio = lambda a, b: (a / b).where((a > 0) & (b > 0))
    flags = []
    for _, r in g.iterrows():
        fl = []
        conf = W._num(r["confidence"])
        if conf is not None and conf < 0.6:
            fl.append("low_confidence")
        if r["method"] == "count_x_unit_mass":
            x = r["kg"] / r["spend_based_kg"] if r["spend_based_kg"] and r["spend_based_kg"] > 0 else None
            if x and (x > 3 or x < 1 / 3):
                fl.append("count_vs_spend_x%.1f" % x)
        price = W._num(r["price_eur_per_kg"])
        if price and r["implied_eur_per_kg"] and r["method"] != "spend_div_price":
            x = r["implied_eur_per_kg"] / price
            if x > 5 or x < 0.2:
                fl.append("implied_price_x%.2f" % x)
        if r["stated_unit"] == "piece" and (W._num(r["unit_mass_kg"]) or 0) > 5:
            fl.append("heavy_piece")
        if r["method"] == "none":
            fl.append("no_weight")
        if r["excel_kg"] and r["kg"] and (r["excel_kg"] / r["kg"] > 10 or r["kg"] / r["excel_kg"] > 10):
            fl.append("excel_differs_x%.0f" % max(r["excel_kg"] / r["kg"], r["kg"] / r["excel_kg"]))
        flags.append(", ".join(fl))
    g["flags"] = flags

    g = g.sort_values(["muni", "co2_kg"], ascending=[True, False])
    g["cum_share"] = g.groupby("muni")["co2_kg"].transform(lambda s: s.cumsum() / s.sum())
    g["in_top"] = g.groupby("muni")["cum_share"].transform(lambda s: s.shift(fill_value=0) < coverage)
    lead =["muni", "text", "cpv_label", "spend", "kg", "weight_basis", "price_used_eur_per_kg",
            "factor_kgco2_per_kg", "co2_kg", "source", "review_reason", "model_reason", "flags"]
    g = g[lead + [c for c in g.columns if c not in lead]]
    queue = g[g["in_top"] | g["flags"].ne("")].copy()
    queue["verdict"] = ""
    queue["correction"] = ""
    queue["your_note"] = ""

    sh = []
    for key, rec in shares.items():
        s = rec.get("shares") or []
        extreme = any(x < 0.05 or x > 0.95 for x in s)
        sh.append({"key": key, "line": rec.get("line"), "segments": " | ".join(rec.get("segments", [])),
                   "shares": " ; ".join(f"{x:.2f}" for x in s), "reason": rec.get("reason"),
                   "flag": "extreme_share" if extreme else "", "source": rec.get("source", "model")})
    sh = pd.DataFrame(sh)

    out = cfg.resolve(cfg.output_dir) / f"weight_review_{datetime.now():%Y%m%d_%H%M}.xlsx"
    with pd.ExcelWriter(out) as xw:
        queue.drop(columns=["in_top"]).to_excel(xw, sheet_name="queue", index=False)
        g.drop(columns=["in_top"]).to_excel(xw, sheet_name="all_items", index=False)
        if len(sh):
            sh.to_excel(xw, sheet_name="shares", index=False)
    print(f"  [weights] review queue: {len(queue)} items "
          f"({int(g['in_top'].sum())} in the top {coverage:.0%}, "
          f"{int(g['flags'].ne('').sum())} flagged) -> {out}")
    return out


def report(cfg, items: pd.DataFrame, lines: pd.DataFrame, data: dict) -> None:
    have = items.index.isin(list(data["items"]))
    print(f"  items : {have.sum()}/{len(items)} texts estimated, "
          f"{items.loc[have, 'spend'].sum() / max(items['spend'].sum(), 1):.1%} of spend")
    have_l = lines.index.isin(list(data["shares"]))
    print(f"  shares: {have_l.sum()}/{len(lines)} multi-product lines")


def main() -> int:
    ap = argparse.ArgumentParser(description="Estimate product weights with the language model")
    ap.add_argument("--sample", type=int, default=0, help="only the top N texts by spend")
    ap.add_argument("--match", default="", help="only texts matching this regex (case-insensitive)")
    ap.add_argument("--items-only", action="store_true")
    ap.add_argument("--shares-only", action="store_true")
    ap.add_argument("--redo", action="store_true", help="re-estimate texts already in the file")
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--model", default=None, help="default Config.cpv_llm_model")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--review-export", action="store_true")
    ap.add_argument("--observed-only", action="store_true",
                    help="recompute observed prices from the ledger, no model calls")
    ap.add_argument("--coverage", type=float, default=0.95)
    args = ap.parse_args()
    cfg = CONFIG
    model = args.model or cfg.cpv_llm_model

    if args.review_export:
        review_export(cfg, args.coverage)
        return 0

    items, lines, rows = mine(cfg)
    data = load_raw(cfg)
    print(f"  [weights] {len(items)} distinct product texts, {len(lines)} multi-product lines")
    if args.report:
        report(cfg, items, lines, data)
        return 0
    if args.observed_only:
        n = compute_observed(data, rows)
        save_raw(cfg, data)
        print(f"  [weights] observed prices attached to {n} items")
        return 0

    if args.match:
        rx = re.compile(args.match, re.IGNORECASE)
        items = items[items["text"].str.contains(rx) | items.index.str.contains(rx)]
        lines = lines[lines["raw"].str.contains(rx)]
    if args.sample:
        items = items.head(args.sample)
        lines = lines.head(max(args.sample // 3, 1))
    if not args.redo:
        items = items[~items.index.isin(list(data["items"]))]
        lines = lines[~lines.index.isin(list(data["shares"]))]

    if not args.shares_only and len(items):
        estimate_items(cfg, data, items, model, args.batch_size)
    if not args.items_only and len(lines):
        estimate_shares(cfg, data, lines, model, max(args.batch_size // 2, 5))
    n = compute_observed(data, rows)
    save_raw(cfg, data)
    print(f"  [weights] observed prices attached to {n} items")
    all_items, all_lines, _ = mine(cfg)
    report(cfg, all_items, all_lines, data)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
