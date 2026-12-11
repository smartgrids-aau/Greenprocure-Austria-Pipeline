"""Audit whether each CPV code's ledger texts support its emission factor.

For each CPV code the model is shown the CPV label, the ecoinvent material the
bridge applied (curated overrides included) and the ledger texts classified to
it, and asked whether they describe the same kind of thing:

  label_mismatch     the label is wrong but the material still fits
  material_mismatch  the material is wrong, so the emission factor is wrong

Codes are ranked by CO2, not spend, and audited until ``--coverage`` of total
emissions is reached.

    python tools/classification_audit.py                  # 99.5 % of CO2
    python tools/classification_audit.py --coverage 0.99
    python tools/classification_audit.py --top 120

Writes Output/classification_audit_<date>.xlsx and prints flagged codes, worst
first. Changes nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from GreenProcureAnalyzer.config import CONFIG
else:
    from ..config import CONFIG

OK = "ok"
LABEL_MISMATCH = "label_mismatch"
MATERIAL_MISMATCH = "material_mismatch"

_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "verdict": {"type": "string",
                                "enum": [OK, LABEL_MISMATCH, MATERIAL_MISMATCH]},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "verdict", "confidence", "reason"],
            },
        }
    },
    "required": ["results"],
}

_PROMPT = (
    "You audit a public-sector procurement dataset. For EACH item you get a CPV "
    "category label, the life-cycle-inventory activity whose emission factor was "
    "applied to it, and real purchase descriptions (German, abbreviated, from a "
    "municipal ledger) that were filed under that category.\n"
    "Judge purchase_texts. Those are the products filed under this category. "
    "whole_invoice_lines_for_context_only are the full invoice lines they came "
    "from; one line can list several products that went to DIFFERENT "
    "categories, so never treat those extra products as belonging here.\n\n"
    "Decide whether they describe the same kind of thing:\n"
    f"- '{OK}' = the purchases fit the category, and the material fits the "
    "purchases. Minor wording differences are fine.\n"
    f"- '{LABEL_MISMATCH}' = the category label is wrong for these purchases, "
    "BUT the material is still a reasonable stand-in for what was actually "
    "bought (e.g. label says 'keys', items are wrenches, material is steel).\n"
    f"- '{MATERIAL_MISMATCH}' = the material is wrong for what was bought, so "
    "the emission factor cannot be right (e.g. paper and printing ink applied "
    "to a delivery of flowers).\n\n"
    "Judge by the purchase descriptions -- they are the ground truth. The "
    "category label and the material are what may be wrong.\n"
    "German notes: 'Div.'/'Divers' = miscellaneous, 'f.' = for, 'Stk.' = "
    "pieces. A description that names no product at all is a "
    f"'{MATERIAL_MISMATCH}': no material can be right for it.\n"
    "confidence is 0.0-1.0. reason is at most 14 words, in English.\n\n"
    "Return strict JSON: {\"results\": [{\"id\": N, \"verdict\": \"..\", "
    "\"confidence\": 0.0, \"reason\": \"..\"}]}\n\n"
    "Items:\n"
)


def _chat(model: str, prompt: str) -> str:
    from ollama import chat as ollama_chat
    resp = ollama_chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 8192},
        format=_SCHEMA,
        think=False,  # same reason as the other tools: qwen3 parrots without it
    )
    return resp["message"]["content"] if isinstance(resp, dict) else resp.message.content


def load_co2_tables(cfg) -> pd.DataFrame:
    """Per (municipality, code): CO2, spend, label. Consumables + capital goods."""
    out = cfg.resolve(cfg.output_dir)
    frames = []
    for muni_dir in sorted(p for p in out.iterdir() if p.is_dir()):
        for f in sorted(muni_dir.glob("*_ABC_CO2*.xlsx")):
            df = pd.read_excel(f)
            if "cpv_code" not in df.columns:
                continue
            df = df[["cpv_code", "cpv_label", "total_co2_kg", "total_value"]].copy()
            df["municipality"] = muni_dir.name
            frames.append(df)
    if not frames:
        raise SystemExit("[audit] no ABC_CO2 tables in Output/ -- run the pipeline first")
    all_rows = pd.concat(frames, ignore_index=True)
    return (all_rows.groupby(["municipality", "cpv_code", "cpv_label"], as_index=False)
            .agg(total_co2_kg=("total_co2_kg", "sum"),
                 total_value=("total_value", "sum")))


def _product_columns(cfg) -> list[str]:
    """Candidate canonical-text columns, best first.

    `product_norm` is the normalised text when the export carries it; otherwise
    each municipality config names its own product column under
    columns.Products (see tableConfig.product_col).
    """
    names = ["product_norm"]
    for p in sorted((cfg.resolve(cfg.dataset_dir)).glob("Municipality*.json")):
        try:
            with open(p, encoding="utf-8") as fh:
                col = (json.load(fh).get("columns") or {}).get("Products")
        except Exception:  # noqa: BLE001 -- a malformed config must not stop the audit
            col = None
        if col and col not in names:
            names.append(col)
    names.append("Text")
    return names


def load_examples(cfg, limit: int = 5) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Per CPV code: (canonical texts classified, raw ledger lines).

    The canonical text is what the classifier saw and what is judged; the
    raw line is context only.
    """
    out = cfg.resolve(cfg.output_dir)
    canonical: dict[str, list[str]] = {}
    raw: dict[str, list[str]] = {}
    for f in sorted(out.glob("*/*_transactions_with_cpv.xlsx")):
        df = pd.read_excel(f)
        if "cpv_code" not in df.columns:
            continue
        text_col = next((c for c in _product_columns(cfg) if c in df.columns), None)
        if text_col is None:
            print(f"  [audit] {f.name}: no canonical text column found, skipping")
            continue
        for code, grp in df.groupby(df["cpv_code"].astype(str)):
            if code in ("nan", "", "UNCLASSIFIED", "SERVICE"):
                continue
            for src, store in ((text_col, canonical), ("raw_text", raw)):
                if src not in grp.columns:
                    continue
                seen = store.setdefault(code, [])
                for t in grp[src].astype(str).drop_duplicates():
                    t = t.strip()
                    if t and t.lower() != "nan" and t not in seen and len(seen) < limit:
                        seen.append(t[:70])
    return canonical, raw


def load_proxies(cfg) -> dict[str, dict]:
    """The material ACTUALLY applied per code: bridge cache, overridden by the
    curated dataset-pipeline/cpv_lca_overrides.xlsx exactly as co2/bridge.py does it.

    """
    p = cfg.resolve(cfg.output_dir) / ".co2_bridge_cache.json"
    proxies: dict[str, dict] = {}
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            proxies = {k: dict(v, source="bridge") for k, v in json.load(fh).items()}

    ov = cfg.resolve(cfg.dataset_dir) / "cpv_lca_overrides.xlsx"
    if ov.exists():
        df = pd.read_excel(ov)
        for _, r in df.iterrows():
            code = str(r.get("cpv_code", "")).strip()
            activity = r.get("lca_proxy_activity")
            if not code or pd.isna(activity):
                continue
            proxies[code] = {
                "cpv_code": code,
                "lca_proxy_activity": activity,
                "co2_factor": r.get("co2_factor"),
                "source": "curated override",
            }
    return proxies


def select_codes(co2: pd.DataFrame, coverage: float, top: int | None) -> pd.DataFrame:
    """Codes worth auditing: enough of each municipality's CO2 to matter."""
    agg = (co2.groupby(["cpv_code", "cpv_label"], as_index=False)
           .agg(total_co2_kg=("total_co2_kg", "sum"), total_value=("total_value", "sum"))
           .sort_values("total_co2_kg", ascending=False))
    if top:
        return agg.head(top)
    total = agg["total_co2_kg"].sum()
    if total <= 0:
        return agg
    keep = (agg["total_co2_kg"].cumsum() / total) <= coverage
    keep.iloc[0] = True  # always at least the biggest
    return agg[keep]


def audit(cfg, codes: pd.DataFrame, examples: dict, raw_lines: dict, proxies: dict,
          model: str, batch_size: int) -> pd.DataFrame:
    rows = codes.to_dict("records")
    verdicts: dict[int, dict] = {}
    started = time.time()
    print(f"  [audit] checking {len(rows)} codes with {model} "
          f"(batches of {batch_size})", flush=True)

    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        payload = []
        for k, rec in enumerate(batch):
            code = str(rec["cpv_code"])
            proxy = (proxies.get(code) or {}).get("lca_proxy_activity")
            payload.append({
                "id": start + k,
                "cpv_label": rec["cpv_label"],
                "material_applied": str(proxy)[:120] if proxy else "none (spend-based estimate)",
                "material_source": (proxies.get(code) or {}).get("source", "none"),
                "purchase_texts": examples.get(code, [])[:5],
                "whole_invoice_lines_for_context_only": raw_lines.get(code, [])[:3],
            })
        t0 = time.time()
        try:
            parsed = json.loads(_chat(model, _PROMPT + json.dumps(payload, ensure_ascii=False)))
            for r in parsed.get("results", []):
                if "id" in r:
                    verdicts[int(r["id"])] = r
        except Exception as e:  # noqa: BLE001
            print(f"  [audit] batch {start} failed: {e}", flush=True)
        done = min(start + batch_size, len(rows))
        rate = (time.time() - started) / max(done, 1)
        print(f"  [audit] {done}/{len(rows)}  batch {time.time() - t0:.0f}s  "
              f"eta {rate * (len(rows) - done) / 60:.0f} min", flush=True)

    for i, rec in enumerate(rows):
        v = verdicts.get(i, {})
        rec["verdict"] = v.get("verdict", "no answer")
        rec["confidence"] = round(float(v.get("confidence", 0) or 0), 2)
        rec["reason"] = str(v.get("reason", ""))[:120]
        code = str(rec["cpv_code"])
        rec["material_applied"] = str((proxies.get(code) or {}).get("lca_proxy_activity"))[:120]
        rec["material_source"] = (proxies.get(code) or {}).get("source", "none")
        rec["examples"] = " | ".join(examples.get(code, [])[:4])
        rec["raw_lines"] = " | ".join(raw_lines.get(code, [])[:3])
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit CPV/material fit against ledger texts")
    ap.add_argument("--coverage", type=float, default=0.995,
                    help="audit the codes making up this share of total CO2 (default 0.995)")
    ap.add_argument("--top", type=int, default=None, help="audit the top N codes by CO2 instead")
    ap.add_argument("--model", default=None, help=f"default {CONFIG.cpv_llm_model}")
    ap.add_argument("--batch-size", type=int, default=20)
    args = ap.parse_args()

    cfg = CONFIG
    model = args.model or cfg.cpv_llm_model
    co2 = load_co2_tables(cfg)
    codes = select_codes(co2, args.coverage, args.top)
    print(f"  [audit] {len(co2)} municipality/code rows; "
          f"{len(codes)} codes selected "
          f"({codes['total_co2_kg'].sum():,.0f} kg CO2)")

    canonical, raw_lines = load_examples(cfg)
    report = audit(cfg, codes, canonical, raw_lines, load_proxies(cfg),
                   model, args.batch_size)

    flagged = report[report["verdict"].isin([LABEL_MISMATCH, MATERIAL_MISMATCH])]
    flagged = flagged.sort_values("total_co2_kg", ascending=False)

    out = cfg.resolve(cfg.output_dir) / f"classification_audit_{datetime.now():%Y%m%d}.xlsx"
    report.sort_values("total_co2_kg", ascending=False).to_excel(out, index=False)

    print()
    print(f"  === {len(flagged)} of {len(report)} codes flagged ===")
    print(f"  material_mismatch : {(report['verdict'] == MATERIAL_MISMATCH).sum()}"
          f"  ({report.loc[report['verdict'] == MATERIAL_MISMATCH, 'total_co2_kg'].sum():,.0f} kg CO2)")
    print(f"  label_mismatch    : {(report['verdict'] == LABEL_MISMATCH).sum()}"
          f"  ({report.loc[report['verdict'] == LABEL_MISMATCH, 'total_co2_kg'].sum():,.0f} kg CO2)")
    print()
    for _, r in flagged.head(25).iterrows():
        print(f"  {r['cpv_code']:<13} {r['total_co2_kg']:>10,.0f} kg  "
              f"{r['verdict']:<18} {str(r['cpv_label'])[:26]:<26} {r['reason'][:44]}")
        print(f"                {str(r['examples'])[:100]}")
    print()
    print(f"  [audit] full report -> {out}")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
