"""Build and curate the CPV -> durability map.

Writes ``dataset-pipeline/cpv_durability.json``, mapping each 8-digit CPV code to
``capital_good`` (investment good) or ``consumable``. Read by
``pipeline/item_type.py``, which applies ``cpv_durability_overrides.json`` on
top; this tool never writes the overrides file.

Passes:
  1. seed    -- the municipalities' hand-assigned ``WarenTypen`` buckets,
                resolved to CPV codes through the classifier cache.
  2. draft   -- the language model proposes a class for every remaining
                analysed code (durability only, price is never shown).
  3. review  -- interactive pass over seed conflicts and the top-N drafts by
                spend per municipality. Confirmed rows become ``human:curated``
                and survive later ``--draft`` runs.

Needs one pipeline run first (CPV cache and ``*_procurement_items_all.xlsx``).

    python tools/durability_curator.py --seed-only   # pass 1, no Ollama
    python tools/durability_curator.py --draft       # pass 1 + 2
    python tools/durability_curator.py --review      # pass 3 only
    python tools/durability_curator.py --report      # coverage summary
"""
from __future__ import annotations

import argparse
import collections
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
else:
    from ..config import CONFIG

CAPITAL = "capital_good"
CONSUMABLE = "consumable"
FUEL = "fuel"

_BUCKET_MAP = {
    "Gebrauchsgüter": CAPITAL,
    "Verbrauchsgüter": CONSUMABLE,
    "Treibstoffe": FUEL,
}

_DURABILITY_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "durability": {"type": "string", "enum": [CAPITAL, CONSUMABLE]},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "durability", "confidence", "reason"],
            },
        }
    },
    "required": ["results"],
}


def _norm(s) -> str:
    """Normalise a term the way the CPV cache keys it (no spaces around commas)."""
    return re.sub(r"\s*,\s*", ",", str(s).lower().strip())


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_cpv_cache(cfg) -> dict:
    p = cfg.resolve(cfg.cpv_cache_path)
    if not p.exists():
        raise SystemExit(
            f"[durability] CPV cache not found: {p}\n"
            f"             Run the pipeline once first so terms have codes."
        )
    with open(p, encoding="utf-8") as fh:
        cache = json.load(fh)
    return {_norm(k): v for k, v in cache.items()}


def load_warentypen(cfg) -> dict[str, str]:
    """{normalised term: durability} from both municipalities' WarenTypen."""
    dataset_dir = cfg.resolve(cfg.dataset_dir)
    terms: dict[str, set] = {}
    for path in sorted(dataset_dir.glob("Municipality*.json")):
        if path.name.endswith(".bak"):
            continue
        with open(path, encoding="utf-8") as fh:
            muni = json.load(fh)
        for bucket, entries in (muni.get("WarenTypen") or {}).items():
            target = _BUCKET_MAP.get(bucket)
            if not target:
                continue
            for term in entries:
                terms.setdefault(_norm(term), set()).add(target)
    # Both municipalities have always agreed; if that ever changes, say so
    # loudly rather than picking one arbitrarily.
    out = {}
    for term, buckets in terms.items():
        if len(buckets) > 1:
            print(f"  [durability] WARN municipalities disagree on {term!r}: {buckets}")
            continue
        out[term] = next(iter(buckets))
    return out


def load_analysed_codes(cfg) -> dict[str, dict]:
    """{cpv_code: {label, spend, lines, by_muni}} for every code analysed.

    `by_muni` keeps the per-municipality split for the review queue.
    """
    output_root = cfg.resolve(cfg.output_dir)
    agg: dict[str, dict] = {}
    for path in sorted(output_root.glob("*/*_procurement_items_all.xlsx")):
        muni = path.parent.name
        df = pd.read_excel(path)
        code = df["cpv_code"].astype(str).str.strip()
        keep = ~code.isin(["", "nan", "UNCLASSIFIED", "SERVICE"])
        df = df[keep].copy()
        df["cpv_code"] = code[keep]
        value = pd.to_numeric(df.get("total_value"), errors="coerce").fillna(0.0)
        lines = pd.to_numeric(df.get("line_count"), errors="coerce").fillna(0)
        for c, lab, v, n in zip(df["cpv_code"], df["cpv_label"].astype(str), value, lines):
            rec = agg.setdefault(
                c, {"label": lab, "spend": 0.0, "lines": 0, "by_muni": {}}
            )
            rec["spend"] += float(v)
            rec["lines"] += int(n)
            rec["by_muni"][muni] = rec["by_muni"].get(muni, 0.0) + float(v)
            if not rec["label"] or rec["label"] == "nan":
                rec["label"] = lab
    if not agg:
        raise SystemExit(
            f"[durability] no *_procurement_items_all.xlsx under {output_root}\n"
            f"             Run the pipeline once first."
        )
    return agg


def top_n_per_municipality(analysed: dict, candidates: set[str],
                           top_n: int) -> list[str]:
    """The union of each municipality's top-N candidate codes by ITS OWN spend.

    Returned ordered by combined spend.
    """
    munis: set[str] = set()
    for rec in analysed.values():
        munis |= set(rec.get("by_muni", {}))

    chosen: set[str] = set()
    for muni in sorted(munis):
        ranked = sorted(
            (c for c in candidates if analysed.get(c, {}).get("by_muni", {}).get(muni)),
            key=lambda c: analysed[c]["by_muni"][muni],
            reverse=True,
        )
        chosen |= set(ranked[:top_n])
    return sorted(chosen, key=lambda c: analysed.get(c, {}).get("spend", 0.0),
                  reverse=True)


# ---------------------------------------------------------------------------
# Map file
# ---------------------------------------------------------------------------

def map_path(cfg) -> Path:
    return cfg.resolve(cfg.dataset_dir) / "cpv_durability.json"


def load_map(cfg) -> dict:
    p = map_path(cfg)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh).get("entries", {})


def load_override_entries(cfg) -> dict:
    """The hand-edited overrides, full records."""
    p = cfg.resolve(cfg.dataset_dir) / "cpv_durability_overrides.json"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh).get("entries", {})


def load_curated_entries(cfg) -> dict:
    """Rows confirmed in the review pass, so a re-draft does not re-ask them."""
    return {c: e for c, e in load_map(cfg).items()
            if e.get("source") == "human:curated"}


def _read_override_codes(cfg) -> set:
    """CPV codes already decided in the overrides file."""
    return set(load_override_entries(cfg))


def save_map(cfg, entries: dict, quiet: bool = False) -> Path:
    p = map_path(cfg)
    # Back up on a deliberate save only, not on per-batch checkpoints.
    if p.exists() and not quiet:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = p.with_suffix(f".json.pre_curate_{stamp}.bak")
        backup.write_bytes(p.read_bytes())
        print(f"  [durability] backed up existing map -> {backup.name}")
    payload = {
        "_comment": (
            "CPV code -> durability (capital_good | consumable). Consumed by "
            "pipeline/item_type.py. Seeded from the municipalities' "
            "hand-assigned WarenTypen buckets; gaps drafted by the language "
            "model and the highest-spend drafts reviewed by hand."
        ),
        "_generated": datetime.now().isoformat(timespec="seconds"),
        "entries": dict(sorted(entries.items())),
    }
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return p


# ---------------------------------------------------------------------------
# Pass 1 — seed from WarenTypen
# ---------------------------------------------------------------------------

def seed_from_warentypen(cache: dict, warentypen: dict) -> tuple[dict, dict, list]:
    """Return (entries, conflicts, unresolved).

    `conflicts` maps a CPV code to the competing (term, durability) pairs when
    two seeded terms landed on the same code with different buckets. These require
    a manual resolution.
    """
    by_code: dict[str, set] = collections.defaultdict(set)
    terms_by_code: dict[str, list] = collections.defaultdict(list)
    unresolved: list[tuple[str, str]] = []

    for term, durability in warentypen.items():
        entry = cache.get(term)
        if not entry:
            unresolved.append((term, "not-in-cache"))
            continue
        code = str(entry.get("cpv_code") or "").strip()
        if not code or code in ("UNCLASSIFIED", "SERVICE"):
            unresolved.append((term, str(entry.get("decision") or "no-code")))
            continue
        by_code[code].add(durability)
        terms_by_code[code].append((term, durability, entry.get("cpv_label", "")))

    entries: dict = {}
    conflicts: dict = {}
    for code, buckets in by_code.items():
        label = terms_by_code[code][0][2]
        if len(buckets) > 1:
            conflicts[code] = terms_by_code[code]
            continue
        durability = next(iter(buckets))
        if durability == FUEL:
            # Fuels are split off by CPV division in item_type.py.
            continue
        entries[code] = {
            "durability": durability,
            "label": label,
            "source": "seed:warentypen",
            "evidence": [t for t, _d, _l in terms_by_code[code]],
        }
    return entries, conflicts, unresolved


# ---------------------------------------------------------------------------
# Pass 2 — LLM draft
# ---------------------------------------------------------------------------

def _chat(model: str, prompt: str, schema: dict) -> str:
    from ollama import chat as ollama_chat
    resp = ollama_chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 8192},
        format=schema,
        # qwen3 needs thinking disabled to answer in the schema.
        think=False,
    )
    return resp["message"]["content"] if isinstance(resp, dict) else resp.message.content


_DRAFT_PROMPT = (
    "You classify goods a small Austrian municipality buys, for public-sector "
    "accounting. For EACH item decide whether it is:\n"
    f"- '{CAPITAL}' = an investment / durable good (Gebrauchsgut). The "
    "municipality buys it once and keeps using it for years: tools, machines, "
    "meters, furniture, signage, hydrants, manhole covers, pipes, cables, "
    "vehicles, protective equipment, workwear, hand tools and brooms, "
    "installed hardware and fittings (valves, flanges, switches, hoses, "
    "grates, barriers, posts), containers and bins, books and binders kept "
    "on the shelf.\n"
    f"- '{CONSUMABLE}' = a consumable (Verbrauchsgut). It is used up, applied, "
    "spread, eaten, printed on, or thrown away: salt, grit, gravel, sand, "
    "chemicals, flocculants, cleaning agents, paper, forms, leaflets and "
    "calendars, bags, batteries, tape, screws and other fasteners, pens, "
    "seals and gaskets, disinfectant, seeds, drinking water.\n\n"
    "Decide by HOW LONG THE THING LASTS IN USE, nothing else.\n"
    "- Do NOT consider what it costs. A cheap hammer is still durable; a very "
    "expensive bulk delivery of road salt is still a consumable.\n"
    "- Do NOT consider what material it is made of. Iron used for a manhole "
    "cover is durable; the same iron sold as formwork wire is not.\n"
    "- Equipment that eventually wears out and is replaced is still "
    f"'{CAPITAL}' while it is in service: a broom, a drill, a hose, a valve, "
    "a switch, a chain, a crash barrier, a tyre all give seasons or years of "
    f"use. Reserve '{CONSUMABLE}' for what is gone once it has been used: "
    "spread, applied, burnt, drunk, printed on, or binned.\n"
    "- If a category name is generic or ambiguous, judge it by the example "
    "purchase texts supplied with it, which are real entries from the ledger.\n\n"
    "confidence is 0.0-1.0. reason is at most 12 words, in English.\n\n"
    "Return strict JSON: {\"results\": [{\"id\": N, \"durability\": "
    f"\"{CAPITAL}|{CONSUMABLE}\", \"confidence\": 0.0, \"reason\": \"..\"}}]}}\n\n"
)


def calibration_block(overrides: dict, limit: int = 30) -> str:
    """Worked examples from the overrides file, pasted into the draft prompt."""
    rows = []
    for _code, rec in sorted(overrides.items()):
        label = str(rec.get("label", "")).strip()
        durability = str(rec.get("durability", "")).strip()
        if not label or durability not in (CAPITAL, CONSUMABLE):
            continue
        if "MISLABELLED" in label:
            continue
        note = str(rec.get("note", "")).split(";")[0].strip()
        note = re.sub(r"^[^:]*\d{4}-\d{2}-\d{2}[^:]*:\s*", "", note)
        rows.append("- {} -> {}{}".format(
            label[:46], durability, "  ({})".format(note[:60]) if note else ""))
        if len(rows) >= limit:
            break
    if not rows:
        return ""
    return ("How this municipality itself buckets its goods -- rulings its own "
            "staff already made. Follow the same line for anything similar:\n"
            + "\n".join(rows) + "\n\n")


def draft_with_llm(cfg, todo: list[tuple[str, dict]], examples: dict,
                   batch_size: int = 20, model: str | None = None,
                   entries: dict | None = None, checkpoint=None,
                   calibration: str = "") -> dict:
    """Ask the model about codes not yet judged. Returns {code: entry}.

    Saves a checkpoint after every batch, so a re-run resumes.
    """
    model = model or cfg.cpv_llm_model
    out: dict = {}
    total = len(todo)
    started = time.time()
    print(f"  [durability] drafting {total} codes with {model} "
          f"(batches of {batch_size})", flush=True)
    for start in range(0, total, batch_size):
        batch = todo[start:start + batch_size]
        payload = []
        for k, (code, rec) in enumerate(batch):
            item = {"id": start + k, "cpv_code": code, "category": rec["label"]}
            ex = examples.get(code)
            if ex:
                item["example_purchases"] = ex[:4]
            payload.append(item)
        prompt = (_DRAFT_PROMPT + calibration + "Items:\n"
                  + json.dumps(payload, ensure_ascii=False))
        t0 = time.time()
        try:
            parsed = json.loads(_chat(model, prompt, _DURABILITY_SCHEMA))
            by_id = {int(r["id"]): r for r in parsed.get("results", []) if "id" in r}
        except Exception as e:  # noqa: BLE001
            print(f"  [durability] draft batch {start} failed: {e}", flush=True)
            by_id = {}
        for k, (code, rec) in enumerate(batch):
            r = by_id.get(start + k)
            if not r:
                continue
            durability = str(r.get("durability", "")).strip()
            if durability not in (CAPITAL, CONSUMABLE):
                continue
            out[code] = {
                "durability": durability,
                "label": rec["label"],
                "source": "llm:draft",
                "confidence": round(float(r.get("confidence", 0.0) or 0.0), 2),
                "reason": str(r.get("reason", ""))[:120],
            }
        done = min(start + batch_size, total)
        batch_s = time.time() - t0
        rate = (time.time() - started) / max(done, 1)
        eta_min = rate * (total - done) / 60.0
        print(f"  [durability] draft: {done}/{total}  "
              f"batch {batch_s:.0f}s  eta {eta_min:.0f} min", flush=True)
        if checkpoint is not None and entries is not None:
            merged = dict(entries)
            merged.update(out)
            checkpoint(merged)
    return out


# ---------------------------------------------------------------------------
# Pass 3 — interactive review
# ---------------------------------------------------------------------------

def _flip(d: str) -> str:
    return CONSUMABLE if d == CAPITAL else CAPITAL


def review(entries: dict, analysed: dict, examples: dict, conflicts: dict,
           limit: int) -> dict:
    """Review all seed conflicts, then the top `limit` drafts per municipality."""
    queue: list[tuple[str, str]] = [(c, "conflict") for c in conflicts]
    draft_codes = {c for c, e in entries.items() if e.get("source") == "llm:draft"}
    selected = top_n_per_municipality(analysed, draft_codes, limit)
    queue += [(c, "draft") for c in selected]

    if not queue:
        print("  [durability] nothing to review.")
        return entries

    print()
    print(f"  {len(conflicts)} conflict(s) + {len(selected)} draft(s) to review "
          f"(top {limit} per municipality, {len(draft_codes)} drafted in total).")
    print("  [Enter] accept · [f] flip · [s] skip · [q] save and quit")
    print()

    for n, (code, kind) in enumerate(queue, start=1):
        rec = analysed.get(code, {})
        spend = rec.get("spend", 0.0)
        label = rec.get("label") or entries.get(code, {}).get("label", "")
        print(f"  --- {n}/{len(queue)}  {code}  {label}")
        print(f"      spend EUR {spend:,.0f} · {rec.get('lines', 0)} lines")
        for ex in (examples.get(code) or [])[:4]:
            print(f"      e.g. {ex}")

        if kind == "conflict":
            print("      CONFLICT — seeded terms disagree:")
            for term, durability, _lab in conflicts[code]:
                print(f"        {term!r} -> {durability}")
            proposed = CONSUMABLE
            print(f"      proposing: {proposed}")
        else:
            entry = entries[code]
            proposed = entry["durability"]
            print(f"      model says: {proposed} "
                  f"(confidence {entry.get('confidence', 0)}) "
                  f"— {entry.get('reason', '')}")

        try:
            answer = input("      > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n  [durability] interrupted — saving what is decided so far.")
            break

        if answer == "q":
            break
        if answer == "s":
            continue
        durability = _flip(proposed) if answer == "f" else proposed
        entries[code] = {
            "durability": durability,
            "label": label,
            "source": "human:curated",
            "reviewed": datetime.now().strftime("%Y-%m-%d"),
        }
    return entries


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(entries: dict, analysed: dict) -> None:
    by_source = collections.Counter(e.get("source", "?") for e in entries.values())
    by_dur = collections.Counter(e.get("durability", "?") for e in entries.values())
    covered_spend = sum(
        analysed.get(c, {}).get("spend", 0.0) for c in entries if c in analysed
    )
    total_spend = sum(r["spend"] for r in analysed.values())
    missing = [c for c in analysed if c not in entries]
    missing.sort(key=lambda c: analysed[c]["spend"], reverse=True)

    print()
    print("  === durability map ===")
    print(f"  entries          : {len(entries)}")
    for src, n in sorted(by_source.items()):
        print(f"    {src:<20} {n}")
    for dur, n in sorted(by_dur.items()):
        print(f"    {dur:<20} {n}")
    print(f"  analysed codes   : {len(analysed)}")
    print(f"  coverage by code : {100.0 * len(entries) / max(len(analysed), 1):.1f}%")
    if total_spend > 0:
        print(f"  coverage by spend: {100.0 * covered_spend / total_spend:.1f}%")
    if missing:
        print(f"  uncovered, top by spend (fall back to {CONSUMABLE}):")
        for c in missing[:10]:
            print(f"    {c}  EUR {analysed[c]['spend']:>10,.0f}  {analysed[c]['label']}")


# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Curate the CPV -> durability map")
    p.add_argument("--seed-only", action="store_true",
                   help="pass 1 only (WarenTypen seed), no Ollama, no prompts")
    p.add_argument("--draft", action="store_true",
                   help="pass 1 + 2 (seed + LLM draft), no interactive review")
    p.add_argument("--review", action="store_true",
                   help="pass 3 only — review conflicts and drafts already on disk")
    p.add_argument("--report", action="store_true",
                   help="print coverage for the map on disk and exit")
    p.add_argument("--limit", type=int, default=None,
                   help="top-N CPV codes by spend to review per municipality "
                        f"(default {CONFIG.curator_review_top_n}, shared with the "
                        f"other curators via Config.curator_review_top_n)")
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--model", default=None,
                   help="Ollama model for the draft pass "
                        "(default Config.cpv_llm_model)")
    p.add_argument("--min-spend", type=float, default=0.0,
                   help="only draft codes with at least this much spend "
                        "(default 0 = all). Codes below the floor keep the "
                        "consumable fallback.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = CONFIG
    if args.limit is None:
        args.limit = cfg.curator_review_top_n

    cache = load_cpv_cache(cfg)
    analysed = load_analysed_codes(cfg)

    # Example raw texts per code, to disambiguate generic category labels.
    examples: dict[str, list] = collections.defaultdict(list)
    for term, entry in cache.items():
        code = str(entry.get("cpv_code") or "").strip()
        if code and code in analysed and len(examples[code]) < 6:
            examples[code].append(term)

    if args.report:
        entries = load_map(cfg)
        if not entries:
            print("  [durability] no map on disk yet.")
            return 1
        report(entries, analysed)
        return 0

    entries = load_map(cfg) if args.review else {}
    conflicts: dict = {}
    curated = {} if args.review else load_curated_entries(cfg)

    if not args.review:
        warentypen = load_warentypen(cfg)
        seeded, conflicts, unresolved = seed_from_warentypen(cache, warentypen)
        entries.update(seeded)
        print(f"  [durability] seeded {len(seeded)} codes from WarenTypen "
              f"({len(warentypen)} terms, {len(unresolved)} unresolved)")
        if curated:
            # After the seed, so a reviewed decision outranks it.
            entries.update(curated)
            print(f"  [durability] kept {len(curated)} reviewed decision(s) "
                  f"already on the map")
        if conflicts:
            print(f"  [durability] {len(conflicts)} code(s) with disagreeing seeds "
                  f"-> review queue")
            for code, terms in conflicts.items():
                pairs = ", ".join(f"{t}={d}" for t, d, _l in terms)
                print(f"      {code}  {pairs}")

    if args.seed_only:
        path = save_map(cfg, entries)
        print(f"  [durability] wrote {path}")
        report(entries, analysed)
        return 0

    if not args.review:
        # Fuels, services and overridden codes never need a draft.
        skip_divs = set(str(d).zfill(2) for d in cfg.fuel_cpv_divisions)
        skip_divs |= set(str(d).zfill(2) for d in getattr(cfg, "service_cpv_divisions", []))
        overrides = _read_override_codes(cfg)
        todo = [
            (c, r) for c, r in analysed.items()
            if c not in entries and c not in overrides
            and str(c)[:2] not in skip_divs
            and r["spend"] >= args.min_spend
        ]
        todo.sort(key=lambda cr: cr[1]["spend"], reverse=True)
        if args.min_spend:
            below = sum(
                r["spend"] for c, r in analysed.items()
                if c not in entries and c not in overrides
                and str(c)[:2] not in skip_divs and r["spend"] < args.min_spend
            )
            print(f"  [durability] spend floor EUR {args.min_spend:,.0f}: "
                  f"{len(todo)} codes to draft, EUR {below:,.0f} left on the "
                  f"consumable default", flush=True)
        entries.update(draft_with_llm(
            cfg, todo, examples, args.batch_size, model=args.model,
            entries=entries, checkpoint=lambda e: save_map(cfg, e, quiet=True),
            calibration=calibration_block(load_override_entries(cfg)),
        ))
        path = save_map(cfg, entries)
        print(f"  [durability] wrote {path}")

    if not args.draft:
        entries = review(entries, analysed, examples, conflicts, args.limit)
        path = save_map(cfg, entries)
        print(f"  [durability] wrote {path}")

    report(entries, analysed)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
