"""Interactive curator for the CPV -> ecoinvent mappings behind the CO2 estimates.

Walks through each municipality's top-N CPV codes by spend, shows the automatic
bridge's ecoinvent activity, factor and resulting estimate, and writes confirmed
or corrected rows to ``Config.co2_overrides_path``. The pipeline applies that
file ahead of the automatic bridge, so curated codes are deterministic.

Factor basis:
  * MASS (unit=kg):  estimate = (grams / 1000) * factor
  * EUR  (unit=EUR): estimate = total_value * factor, an operator-supplied
    kg CO2 per EUR proxy for codes without weights or kg activities

    python tools/co2_curator.py
    python tools/co2_curator.py --municipality MunA --limit 30 --batch-size 5
    python tools/co2_curator.py --no-llm        # fuzzy + manual only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from GreenProcureAnalyzer.config import Config
    from GreenProcureAnalyzer.tableConfig import TableRunConfig
    from GreenProcureAnalyzer.dataset_config import load_run_configs
    from GreenProcureAnalyzer.tblanalyzer import build_items_for_municipality
    from GreenProcureAnalyzer.pipeline.cpv.classifier import CPVClassifier
    from GreenProcureAnalyzer.pipeline.cpv.codebook import load_codebook
    from GreenProcureAnalyzer.co2.ecoinvent_loader import load_ecoinvent_lcia
    from GreenProcureAnalyzer.co2.llm_bridge import LLMBridge, BRIDGE_COLUMNS
else:
    from ..config import Config
    from ..tableConfig import TableRunConfig
    from ..dataset_config import load_run_configs
    from ..tblanalyzer import build_items_for_municipality
    from ..pipeline.cpv.classifier import CPVClassifier
    from ..pipeline.cpv.codebook import load_codebook
    from ..co2.ecoinvent_loader import load_ecoinvent_lcia
    from ..co2.llm_bridge import LLMBridge, BRIDGE_COLUMNS

try:
    from rapidfuzz import process, fuzz
    RAPIDFUZZ = True
except Exception:  # pragma: no cover
    RAPIDFUZZ = False

try:
    from ollama import chat as ollama_chat
    OLLAMA = True
except Exception:  # pragma: no cover
    OLLAMA = False


# --------------------------------------------------------------------------- #
# Run-config discovery + per-municipality CPV-code spend table
# --------------------------------------------------------------------------- #
def _run_configs(cfg: Config) -> list[TableRunConfig]:
    return load_run_configs(cfg)


def code_spend_table(cfg: Config, classifier: CPVClassifier, rc: TableRunConfig) -> pd.DataFrame:
    """Per-CPV-code spend table for one municipality (consumables + capital),
    with total_value, total_quantity_g, gram coverage. Sorted by spend desc."""
    res = build_items_for_municipality(rc, cfg, classifier)
    if res is None:
        return pd.DataFrame()
    frames = [f for f in (res["consumables"], res["capital"]) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    items = pd.concat(frames, ignore_index=True)
    items = items[~items["cpv_code"].isin(["UNCLASSIFIED", "SERVICE"])].copy()
    if items.empty:
        return pd.DataFrame()
    has_q = "quantity_g" in items.columns
    agg = items.groupby("cpv_code").agg(
        cpv_label=("cpv_label", "first"),
        total_value=("total_value", "sum"),
        total_quantity_g=("quantity_g", "sum") if has_q else ("total_value", lambda s: 0.0),
        value_with_grams=("total_value", "sum"),  # refined below
    ).reset_index()
    if has_q:
        gmask = items["quantity_g"].notna() & (items["quantity_g"] > 0)
        vg = items[gmask].groupby("cpv_code")["total_value"].sum()
        agg["value_with_grams"] = agg["cpv_code"].map(vg).fillna(0.0)
    else:
        agg["total_quantity_g"] = 0.0
        agg["value_with_grams"] = 0.0
    agg["gram_cov"] = (agg["value_with_grams"] / agg["total_value"]).where(agg["total_value"] > 0, 0.0)
    return agg.sort_values("total_value", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# CO2 estimate preview (mirrors co2.bridge.attach_co2_factors semantics)
# --------------------------------------------------------------------------- #
def preview_estimate(unit: str, factor, total_value: float, total_quantity_g: float,
                     eur_factor=None):
    """Return (estimate_or_None, basis_note), mirroring the combined score in
    co2.bridge.attach_co2_factors: mass where grams are known, else a spend
    fallback via the bridge's per-EUR factor."""
    f = None if (factor is None or (isinstance(factor, float) and pd.isna(factor))) else float(factor)
    e = None if (eur_factor is None or (isinstance(eur_factor, float) and pd.isna(eur_factor))) else float(eur_factor)
    if f is not None and unit == "kg" and total_quantity_g and total_quantity_g > 0:
        return (total_quantity_g / 1000.0) * f, "mass (kg)"
    if f is not None and unit == "EUR" and total_value:
        return total_value * f, "EUR proxy"
    if e is not None and total_value:
        return total_value * e, "spend (EUR)"
    if f is None or not unit:
        return None, "no factor/unit"
    return None, "kg factor but no grams/price"


# --------------------------------------------------------------------------- #
# Ecoinvent candidate search + deeper LLM investigation
# --------------------------------------------------------------------------- #
def ecoinvent_candidates(bridge: LLMBridge, query: str, k: int = 12) -> list[tuple[int, str, float]]:
    """Top-k (row_index, search_text, score) ecoinvent activities for a query."""
    if not RAPIDFUZZ or not query.strip():
        return []
    q = query.lower()
    ts = process.extract(q, bridge._search_index, scorer=fuzz.token_set_ratio, limit=k)
    pr = process.extract(q, bridge._search_index, scorer=fuzz.partial_ratio, limit=k)
    best: dict[int, float] = {}
    for _txt, sc, idx in ts + pr:
        if idx not in best or sc > best[idx]:
            best[idx] = sc
    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]
    return [(idx, bridge._search_index[idx], float(sc)) for idx, sc in ranked]


def deep_ecoinvent(bridge: LLMBridge, cfg: Config, code: str, label: str,
                   en_label: str, hint: str = "") -> dict | None:
    """Deeper, single-code investigation: interpret -> retrieve -> rank,
    as in the automatic bridge. The model picks the activity by index.

    hint: optional free-text clarification from the curator, treated as
    authoritative.

    Returns a BRIDGE row dict (+ 'why', 'candidates') or None."""
    spec = bridge.interpret_one(code, label, en_label, hint=hint) if OLLAMA else None
    context = None
    if spec and spec.get("components"):
        queries: list[str] = []
        for c in spec["components"]:
            queries.extend(c.get("queries") or [c["material"]])
        cands = bridge._fuzzy_candidates(queries, k=12, kg_only=False)
        context = ", ".join(
            f"{c['material']} ({float(c.get('fraction', 0.0) or 0.0):.0%})"
            for c in spec["components"]
        )
        print(f"     LLM interpretation: {spec.get('type', 'material')} — {context}")
    else:
        query = (hint or en_label or label).strip()
        cands = ecoinvent_candidates(bridge, query, k=12)
    if not cands:
        return None
    if not OLLAMA:
        return {"_candidates": cands, "why": "Ollama unavailable — pick manually"}
    numbered = "\n".join(
        f"  {n}: {bridge._search_index[idx]}  "
        f"(GWP100={float(bridge.ecoinvent.iloc[idx]['gwp100']):.3f} "
        f"{bridge.ecoinvent.iloc[idx].get('unit','')})"
        for n, (idx, _t, _s) in enumerate(cands, 1)
    )
    context_line = f'Your own interpretation of this item: {context}.\n\n' if context else ""
    hint_line = f'Curator clarification (authoritative): "{hint}"\n\n' if hint else ""
    prompt = (
        "You are an LCA expert mapping a procurement category to the single best "
        "ecoinvent 'market for' activity.\n"
        f'CPV procurement category: "{label}" (EN: "{en_label}").\n'
        f"{hint_line}"
        f"{context_line}"
        "Choose the ONE numbered ecoinvent activity that best represents buying "
        "this product. Prefer a generic market activity for the material/product "
        "over an oddly specific one. If none is reasonable, choose 0.\n\n"
        "Return STRICT JSON: {\"choice\": <int>, \"confidence\": <0.0-1.0>, "
        "\"why\": \"<short reason>\"}\n\n"
        "Activities:\n" + numbered
    )
    try:
        resp = ollama_chat(model=cfg.co2_llm_model,
                           messages=[{"role": "user", "content": prompt}],
                           options={"temperature": 0, "num_ctx": 8192}, format="json")
        content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
        pj = json.loads(content)
        choice = int(pj.get("choice", 0))
        why = str(pj.get("why", "") or "").strip()
    except Exception as e:  # noqa: BLE001
        return {"_candidates": cands, "why": f"LLM pick failed ({e}) — pick manually"}
    if not (1 <= choice <= len(cands)):
        return {"_candidates": cands, "why": why or "model chose none"}
    idx = cands[choice - 1][0]
    row = bridge._row_from_ecoinvent(code, idx, float(pj.get("confidence", 0.0) or 0.0), "deep")
    row["why"] = why
    row["_candidates"] = cands
    return row


# --------------------------------------------------------------------------- #
# Override-file IO
# --------------------------------------------------------------------------- #
def load_overrides(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]
        for c in BRIDGE_COLUMNS:
            if c not in df.columns:
                df[c] = ""
        return df[BRIDGE_COLUMNS].copy()
    return pd.DataFrame(columns=BRIDGE_COLUMNS)


def save_overrides(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["cpv_code"] = df["cpv_code"].astype(str).str.strip()
    df = df.drop_duplicates(subset="cpv_code", keep="last").sort_values("cpv_code")
    df[BRIDGE_COLUMNS].to_excel(path, index=False)


def _override_row(code: str, activity: str, factor, unit: str, note: str,
                  eur_factor=None) -> dict:
    return {"cpv_code": code, "lca_proxy_activity": activity,
            "co2_factor": factor, "unit": unit, "source_method": note,
            "co2_eur_factor": eur_factor}


# --------------------------------------------------------------------------- #
# Interactive helpers
# --------------------------------------------------------------------------- #
def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def _fmt_est(est, note: str) -> str:
    return f"{est:,.0f} kg CO2 [{note}]" if est is not None else f"— ({note})"


def _drill_code(it: dict, cfg: Config, bridge: LLMBridge, args) -> tuple[str, dict | None]:
    """Resolve one CPV code interactively. Returns (action, override_row)."""
    code, label, en = it["cpv_code"], it["cpv_label"], it["en_label"]
    cur = dict(it["auto"])  # working mapping: lca_proxy_activity, co2_factor, unit, source_method
    while True:
        est, note = preview_estimate(cur.get("unit", ""), cur.get("co2_factor"),
                                     it["total_value"], it["total_quantity_g"],
                                     cur.get("co2_eur_factor"))
        print(f"   — {code} | {label}   spend €{it['total_value']:,.0f}   "
              f"grams cover {100 * it['gram_cov']:.0f}% of spend")
        print(f"     activity: {cur.get('lca_proxy_activity') or '(none)'}")
        print(f"     factor={cur.get('co2_factor')}  unit={cur.get('unit') or '—'}  "
              f"-> estimate {_fmt_est(est, note)}")
        if cur.get("why"):
            print(f"     why: {cur['why']}")
        choice = _ask("     [a]ccept [r]deeper [e]EUR-factor [m]mass(kg) [k]skip [q]uit > ").lower()

        if choice in ("a", "y", "accept", "") and cur.get("co2_factor") is not None:
            note = str(cur.get("source_method", "") or "ecoinvent") + " [curated]"
            return ("add", _override_row(code, cur["lca_proxy_activity"],
                                         float(cur["co2_factor"]), cur.get("unit", ""), note,
                                         cur.get("co2_eur_factor")))
        elif choice in ("a", "y", "accept", ""):
            print("     nothing valid to accept — try [r]/[e].")
        elif choice in ("r", "reject"):
            if args.no_llm and not RAPIDFUZZ:
                print("     (no search available)")
                continue
            hint = ""
            while True:
                print(f"     {'re-analysing with your description' if hint else f'deeper ecoinvent investigation ({cfg.co2_llm_model})'}…")
                d = deep_ecoinvent(bridge, cfg, code, label, en, hint=hint)
                if not d:
                    print("     no candidates found.")
                    break
                cands = d.get("_candidates", [])
                if d.get("lca_proxy_activity"):
                    print(f"     -> {d['lca_proxy_activity']}")
                    if d.get("why"):
                        print(f"     why: {d['why']}")
                    raw = _ask("       [Enter] accept this pick · or DESCRIBE what it "
                              "actually is to redo · [b]ack > ")
                    ans = raw.strip()
                    if not ans or ans.lower() in ("a", "accept"):
                        cur = d
                        break
                    if ans.lower() in ("b", "back"):
                        break
                    hint = ans  # anything else = a correction -> re-interpret with it
                    continue
                for n, (idx, txt, sc) in enumerate(cands, 1):
                    eco = bridge.ecoinvent.iloc[idx]
                    print(f"       {n}. {txt}  (GWP100={float(eco['gwp100']):.3f} "
                          f"{eco.get('unit','')}, score {sc:.0f})")
                raw = _ask("       pick number · or DESCRIBE what it is / what it's "
                          "made of · [b]ack (blank cancels) > ")
                ans = raw.strip()
                if not ans or ans.lower() in ("b", "back"):
                    break
                if ans.isdigit() and 1 <= int(ans) <= len(cands):
                    idx = cands[int(ans) - 1][0]
                    cur = bridge._row_from_ecoinvent(code, idx, cands[int(ans) - 1][2] / 100.0, "manual")
                    break
                # anything else = a free-text clarification -> re-interpret with it
                hint = ans
        elif choice in ("e", "eur"):
            val = _ask("       kg CO2 per EUR factor: ")
            try:
                f = float(val)
            except ValueError:
                print("       not a number.")
                continue
            act = cur.get("lca_proxy_activity") or f"EUR proxy for {label}"
            return ("add", _override_row(code, act, f, "EUR", "operator EUR proxy [curated]",
                                         eur_factor=f))
        elif choice in ("m", "mass"):
            if cur.get("co2_factor") is None:
                print("       no factor to apply as mass basis — run [r] first.")
                continue
            cur["unit"] = "kg"
            print("       forced mass (kg) basis.")
        elif choice in ("k", "s", "skip"):
            return ("skip", None)
        elif choice in ("q", "quit"):
            return ("quit", None)
        else:
            print("     ? a/r/e/m/k/q")


# --------------------------------------------------------------------------- #
def curate(args, cfg: Config, classifier: CPVClassifier, bridge: LLMBridge,
           en_labels: dict[str, str]) -> None:
    rcs = _run_configs(cfg)
    if args.municipality:
        rcs = [rc for rc in rcs if rc.municipality_label.lower() == args.municipality.lower()]
        if not rcs:
            print(f"No municipality matching {args.municipality!r}.")
            return

    overrides = load_overrides(cfg.resolve(cfg.co2_overrides_path))
    added: list[dict] = []

    for rc in rcs:
        muni = rc.municipality_label
        table = code_spend_table(cfg, classifier, rc)
        if table.empty:
            print(f"\n# {muni}: no consumable/capital CPV codes to curate.")
            continue
        top = table.head(args.limit).reset_index(drop=True)

        # Auto bridge mapping for these codes (uses cache + any existing overrides).
        tuples = list(zip(top["cpv_code"], top["cpv_label"]))
        auto = bridge.build_bridge(tuples, en_labels=en_labels)
        auto_by_code = {str(r["cpv_code"]): r for _, r in auto.iterrows()}

        items = []
        for _, row in top.iterrows():
            code = str(row["cpv_code"])
            items.append({
                "cpv_code": code, "cpv_label": row["cpv_label"],
                "en_label": en_labels.get(code, ""),
                "total_value": float(row["total_value"]),
                "total_quantity_g": float(row["total_quantity_g"] or 0.0),
                "gram_cov": float(row["gram_cov"] or 0.0),
                "auto": dict(auto_by_code.get(code, {})),
            })

        print("\n" + "#" * 78)
        print(f"# {muni}: top {len(items)} CPV codes by spend "
              f"(€{top['total_value'].sum():,.0f})")
        bs = max(1, args.batch_size)
        print("Per batch: [Enter] accept all priced rows · numbers to drill "
              "(e.g. '2 4') · [s]kip · [q]uit.\n")

        i = 0
        quit_flag = False
        while i < len(items) and not quit_flag:
            batch = items[i:i + bs]
            print("=" * 78)
            print(f"[{muni}] Batch {i // bs + 1} — codes {i + 1}-{i + len(batch)} of {len(items)}")
            for j, it in enumerate(batch, 1):
                a = it["auto"]
                est, note = preview_estimate(a.get("unit", ""), a.get("co2_factor"),
                                             it["total_value"], it["total_quantity_g"],
                                             a.get("co2_eur_factor"))
                mark = "✓" if est is not None else "⚠"
                act = (a.get("lca_proxy_activity") or "(no activity)")[:40]
                print(f"  {j}. {mark} {it['cpv_code']:<12} €{it['total_value']:>8,.0f}  "
                      f"g{100 * it['gram_cov']:>3.0f}%  {it['cpv_label'][:24]:<24} "
                      f"-> {act}  est {_fmt_est(est, note)}")

            ans = _ask("\n  > ").lower().strip()
            if ans in ("q", "quit"):
                quit_flag = True
                break
            if ans in ("s", "skip"):
                i += bs
                continue
            drill = {int(t) for t in ans.replace(",", " ").split()
                     if t.isdigit() and 1 <= int(t) <= len(batch)}
            for j, it in enumerate(batch, 1):
                a = it["auto"]
                if j in drill:
                    action, rowres = _drill_code(it, cfg, bridge, args)
                    if action == "quit":
                        quit_flag = True
                        break
                    if action == "add" and rowres:
                        added.append(rowres)
                elif a.get("co2_factor") is not None:
                    note = str(a.get("source_method", "") or "ecoinvent") + " [curated]"
                    added.append(_override_row(it["cpv_code"], a.get("lca_proxy_activity", ""),
                                               float(a["co2_factor"]), a.get("unit", ""), note,
                                               a.get("co2_eur_factor")))
                    print(f"    ✓ {it['cpv_code']} accepted")
                else:
                    print(f"    · {it['cpv_code']} skipped (no factor — drill to investigate)")
            i += bs
        if quit_flag:
            break

    print("\n" + "=" * 78)
    print(f"Session: {len(added)} CPV code override(s) curated.")
    if not added:
        print("Nothing to write.")
        return
    if _ask(f"Write to {cfg.co2_overrides_path}? [y/N]: ").lower() not in ("y", "yes"):
        print("Discarded — override file unchanged.")
        return
    out = pd.concat([overrides, pd.DataFrame(added)], ignore_index=True)
    path = cfg.resolve(cfg.co2_overrides_path)
    save_overrides(out, path)
    print(f"Saved {path} — {len(added)} new override(s) "
          f"({len(out.drop_duplicates('cpv_code'))} total).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive CO2-bridge curator.")
    ap.add_argument("--limit", type=int, default=None,
                    help="top-N CPV codes by spend to review per municipality "
                         f"(default {Config.curator_review_top_n}, shared with the "
                         f"other curators via Config.curator_review_top_n)")
    ap.add_argument("--municipality", default=None,
                    help="curate only this municipality (e.g. MunA); default: each in turn")
    ap.add_argument("--batch-size", type=int, default=5,
                    help="review this many codes per batch (default 5; 1 = one-by-one)")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip the deeper LLM investigation; fuzzy + manual only")
    args = ap.parse_args(argv)

    cfg = Config()
    if args.limit is None:
        args.limit = cfg.curator_review_top_n
    print(f"[co2_curator] ecoinvent={cfg.co2_ecoinvent_path}  "
          f"overrides={cfg.co2_overrides_path}  model={cfg.co2_llm_model}")
    print(f"[co2_curator] reviewing top {args.limit} CPV codes by spend per municipality")

    classifier = CPVClassifier(
        codebook_path=cfg.resolve(cfg.cpv_codebook_path),
        seed_lookup_path=cfg.resolve(cfg.cpv_seed_lookup_path),
        cache_path=cfg.resolve(cfg.cpv_cache_path),
        language_column=cfg.cpv_language_column,
        token_threshold=cfg.cpv_token_overlap_threshold,
        llm_shortlist_size=cfg.cpv_llm_shortlist_size,
        llm_batch_size=cfg.cpv_llm_batch_size,
        llm_model=cfg.cpv_llm_model,
        service_keywords=cfg.service_keywords,
        uninformative_keywords=cfg.uninformative_keywords,
        min_llm_candidate_score=cfg.cpv_min_llm_candidate_score,
    )
    ecoinvent = load_ecoinvent_lcia(cfg.resolve(cfg.co2_ecoinvent_path))
    overrides_path = cfg.resolve(cfg.co2_overrides_path)
    bridge = LLMBridge(
        ecoinvent=ecoinvent,
        cache_path=cfg.resolve(cfg.co2_llm_cache_path),
        manual_overrides_path=overrides_path if overrides_path.exists() else None,
        shortlist_size=cfg.co2_llm_shortlist_size,
        llm_model=cfg.co2_llm_model,
        llm_batch_size=cfg.co2_llm_batch_size,
        fuzzy_auto_threshold=cfg.co2_fuzzy_auto_threshold,
    )
    try:
        cb_en = load_codebook(cfg.resolve(cfg.cpv_codebook_path), "EN")
        en_labels = dict(zip(cb_en["cpv_code"], cb_en["cpv_label_en"]))
    except Exception:
        en_labels = {}

    curate(args, cfg, classifier, bridge, en_labels)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
