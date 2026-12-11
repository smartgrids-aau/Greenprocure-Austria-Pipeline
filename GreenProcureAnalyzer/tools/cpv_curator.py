"""Interactive curator for the CPV seed table, ``dataset-pipeline/cpv_seed_lookup.xlsx``.

The seed table is the classifier's first tier: curated terms resolve to a CPV
code deterministically, before the cache and the language model.

  1. Mine each municipality's highest-spend terms (quantity prefixes collapsed),
     with booking-ledger context and example raw texts.
  2. Pass 1: bulk-confirm the classifier's confident picks.
  3. Pass 2: resolve unsure terms from a ranked shortlist, a typed code, a
     codebook search, or a free-text description the model re-proposes from.
  4. Write confirmed codes for every variant key (source ``seed:curated``).

    python tools/cpv_curator.py                     # top N terms per municipality
    python tools/cpv_curator.py --municipality MunA
    python tools/cpv_curator.py --no-llm            # fuzzy + manual only
    python tools/cpv_curator.py --review-existing   # revisit current seed rows
    python tools/cpv_curator.py --tokens            # token-dispersion lens
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

# Runnable as a script or as a module.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from GreenProcureAnalyzer.config import Config
    from GreenProcureAnalyzer.dataset_config import (
        iter_municipality_json_files,
        load_municipality_config,
        load_shared_replace_map,
        load_table,
    )
    from GreenProcureAnalyzer.pipeline.normalize import (
        normalize_text,
        normalize_text_lower,
    )
    from GreenProcureAnalyzer.pipeline.replace_terms import apply_replace_map, add_norm_column
    from GreenProcureAnalyzer.pipeline.cpv.lookup import load_seed_lookup, seed_tokens
    from GreenProcureAnalyzer.pipeline.cpv.classifier import CPVClassifier
else:
    from ..config import Config
    from ..dataset_config import (
        iter_municipality_json_files,
        load_municipality_config,
        load_shared_replace_map,
        load_table,
    )
    from ..pipeline.normalize import normalize_text, normalize_text_lower
    from ..pipeline.replace_terms import apply_replace_map, add_norm_column
    from ..pipeline.cpv.lookup import load_seed_lookup, seed_tokens
    from ..pipeline.cpv.classifier import CPVClassifier

try:
    from rapidfuzz import process, fuzz
    RAPIDFUZZ = True
except Exception:  # pragma: no cover
    RAPIDFUZZ = False

SEED_COLUMNS = ["normalized_text", "cpv_code", "cpv_label_de", "source", "match"]

# Common German modifiers/units/colours that recur across many unrelated items;
# as tokens they are noise for the dispersion detector (they legitimately span
# categories and are never a head noun worth seeding). This list is generic —
# it says nothing about any particular product category.
_TOKEN_STOPWORDS = {
    "rot", "blau", "grün", "gruen", "gelb", "schwarz", "weiss", "weiß", "grau",
    "braun", "silber", "gold", "bunt", "hell", "dunkel",
    "gross", "groß", "klein", "mittel", "lang", "kurz", "breit", "schmal",
    "neu", "alt", "div", "diverse", "diverses", "verschiedene", "stk", "stck",
    "stück", "stueck", "set", "paar", "paket", "pkg", "karton", "stange",
    "mit", "ohne", "und", "oder", "für", "fuer", "per", "pro", "cm", "mm", "kg",
    "gramm", "liter", "meter", "inkl", "zzgl", "art", "typ", "nr", "stk.",
}


# --------------------------------------------------------------------------- #
# Mining: reproduce exactly what the classifier sees as the seed key.
# --------------------------------------------------------------------------- #
def _service_matcher(service_keywords: list[str]):
    pats = [re.compile(r"\b" + re.escape(k.lower()) + r"\b")
            for k in service_keywords if k.strip()]
    return lambda key: any(p.search(key) for p in pats)


# Leading quantity + unit prefix, collapsed so variants of one product group.
_QTY_PREFIX = re.compile(
    r"^\s*\d[\d.,/x]*\s*"
    r"(?:l|liter|ml|m³|m3|m2|cm|mm|km|m|t|kg|g|stk|stück|stueck|stk\.|paar|pkg|paket|%)\b"
    r"[\s.,;:–-]*",
    re.IGNORECASE,
)


def _strip_qty(text: str) -> str:
    """Strip a leading quantity+unit prefix. Returns the original if stripping
    would leave nothing (so a pure '5 kg' style term isn't emptied)."""
    out = _QTY_PREFIX.sub("", str(text)).strip()
    return out or str(text)


def mine_candidates_by_municipality(cfg: Config) -> dict[str, pd.DataFrame]:
    """Return {municipality_label: spend-ranked candidate frame}, computed
    WITHIN each municipality separately (NOT pooled across municipalities) so
    each municipality's own top-spend profile drives its curation.

    Each frame's columns: seed_key, display_term, spend, n_tx, munis, context,
    in_seed, is_service — sorted by descending spend. `context` is the dominant
    booking-ledger value(s) (budget item / account / department) for the term,
    used to disambiguate cryptic abbreviations in the deep analysis.
    """
    dataset_dir = cfg.resolve(cfg.dataset_dir)
    json_files = iter_municipality_json_files(dataset_dir)
    if not json_files:
        raise SystemExit(f"[cpv_curator] no dataset JSON configs in {dataset_dir}")
    shared_replace = load_shared_replace_map(dataset_dir)

    seed = load_seed_lookup(cfg.resolve(cfg.cpv_seed_lookup_path))
    is_service = _service_matcher(cfg.service_keywords)

    out: dict[str, pd.DataFrame] = {}
    for jf in json_files:
        d = load_municipality_config(jf, shared_replace)
        cols = d.get("columns", {})
        table = d.get("table")
        prod_col, cost_col, year_col = cols.get("Products"), cols.get("Cost"), cols.get("Year")
        if not (table and prod_col and cost_col):
            print(f"  [skip] {jf.name}: missing table/Products/Cost config")
            continue
        xlsx = dataset_dir / table
        if not xlsx.exists():
            print(f"  [skip] {jf.name}: {xlsx.name} not found")
            continue

        df = load_table(xlsx, d)
        # year filter (Jahr held as int or float year)
        if year_col and year_col in df.columns:
            yr = pd.to_numeric(df[year_col], errors="coerce")
            df = df[(yr >= cfg.min_year) & (yr <= cfg.max_year)].copy()

        # Detect informative categorical "booking context" columns (budget item /
        # account / department) — the strongest signal for disambiguating cryptic
        # terms. Keep the two best-populated categorical columns; dataset-agnostic.
        key_cols = {cols.get(k) for k in ("Products", "Cost", "Date", "Year", "Quantity")}

        def _is_ctx_col(c) -> bool:
            if c in key_cols:
                return False
            s = df[c]
            # textual (object or the newer pandas 'str' dtype), not numeric/date
            if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
                return False
            nu = s.nunique(dropna=True)
            return 1 < nu <= 150 and s.notna().mean() > 0.3

        ctx_cols = [c for c in (d.get("context_columns") or []) if c in df.columns]
        ctx_cols = ctx_cols or sorted([c for c in df.columns if _is_ctx_col(c)],
                                      key=lambda c: df[c].notna().mean(), reverse=True)[:2]

        # Keep the original line text as a second disambiguation signal.
        df["_raw_text"] = df[prod_col].astype(str)
        df[prod_col] = df[prod_col].map(normalize_text)
        df = apply_replace_map(df, d.get("replace") or {})
        df = add_norm_column(df, prod_col, out_col="product_norm")
        df = df[df["product_norm"].ne("")]

        stem = Path(table).stem
        label = ("MunA" if "MunicipalityA" in stem
                 else "MunB" if "MunicipalityB" in stem else stem)
        df["seed_key"] = df["product_norm"].map(normalize_text_lower)         # per-variant key
        df["group_term"] = df["product_norm"].map(_strip_qty)                  # qty stripped
        df["group_key"] = df["group_term"].map(normalize_text_lower)           # review-group key
        df["spend"] = pd.to_numeric(df[cost_col], errors="coerce").fillna(0.0)

        def _ctx(sub: pd.DataFrame) -> str:
            parts = []
            for c in ctx_cols:
                vals = sub[c].dropna().astype(str)
                vals = vals[vals.str.strip().ne("")]
                if len(vals):
                    parts.append(f"{c}='{vals.mode().iat[0]}'")
            return "; ".join(parts)

        def _samples(sub: pd.DataFrame) -> str:
            vals = sub["_raw_text"].dropna().astype(str)
            vals = vals[vals.str.strip().ne("")]
            return " | ".join(vals.value_counts().index[:3].tolist()) if len(vals) else ""

        context_by = {k: _ctx(sub) for k, sub in df.groupby("group_key")} if ctx_cols else {}
        samples_by = {k: _samples(sub) for k, sub in df.groupby("group_key")}
        members_by = {k: sorted(set(sub["seed_key"])) for k, sub in df.groupby("group_key")}

        # One row per collapsed group; 'seed_key' here is the group key, and
        # 'member_keys' are the real per-variant keys to write on accept.
        g = df.groupby("group_key").agg(
            display_term=("group_term", "first"),
            spend=("spend", "sum"),
            n_tx=("spend", "size"),
        ).reset_index().rename(columns={"group_key": "seed_key"})
        g["munis"] = label
        g["member_keys"] = g["seed_key"].map(members_by)
        g["context"] = g["seed_key"].map(context_by).fillna("")
        g["samples"] = g["seed_key"].map(samples_by).fillna("")
        g["in_seed"] = g["member_keys"].map(lambda ks: bool(ks) and all(k in seed for k in ks))
        g["is_service"] = g["seed_key"].map(is_service)
        out[label] = g.sort_values("spend", ascending=False).reset_index(drop=True)

    if not out:
        raise SystemExit("[cpv_curator] no usable datasets")
    return out


# --------------------------------------------------------------------------- #
# Codebook search (always available; no Ollama needed)
# --------------------------------------------------------------------------- #
class Codebook:
    """Thin wrapper over the classifier's already-built DE label index."""

    def __init__(self, classifier: CPVClassifier):
        self.code_to_label = classifier._code_to_label
        self._norm = classifier._lab_norm
        self._raw = classifier._lab_raw
        self._code = classifier._lab_code

    def valid(self, code: str) -> bool:
        return code in self.code_to_label

    def label(self, code: str) -> str:
        return self.code_to_label.get(code, "")

    def search(self, query: str, k: int = 8) -> list[tuple[str, str, float]]:
        """Return up to k (code, label, score) ranked by token_set_ratio."""
        if not RAPIDFUZZ or not query.strip():
            return []
        q = normalize_text_lower(query)
        hits = process.extract(q, self._norm, scorer=fuzz.token_set_ratio, limit=k)
        out = []
        for _match_text, score, idx in hits:
            out.append((self._code[idx], self._raw[idx], float(score)))
        return out


# --------------------------------------------------------------------------- #
# LLM proposals (batched, via the project's real classifier)
# --------------------------------------------------------------------------- #
def deep_shortlist(classifier: CPVClassifier, cb: "Codebook", term: str,
                   context: str = "", samples: str = "", hint: str = "",
                   k: int = 10) -> dict | None:
    """Deeper analysis that returns a RANKED SHORTLIST of up to k CPV codes for
    the human to SELECT from — instead of committing to one (often wrong) code.

    Municipality-agnostic and synonym-aware: the model is told it will see terse
    abbreviations / compound words / local jargon, must expand them and weigh
    synonyms, and infer the most likely product/service in a MUNICIPAL context.
    The shortlist deliberately mixes broad category codes and specific matches so
    the analyst can choose the right granularity without leaving the console.

    Returns {meaning, product, division, shortlist: [(code, label, note)]} or None.
    """
    import json as _json
    try:
        div_ref = classifier._division_reference()
        reason_prompt = (
            "You are classifying a single line item from MUNICIPAL procurement "
            "records (any municipality in the EU CPV system). Such items are "
            "often terse abbreviations, compound words, or local jargon.\n"
            "The items are written in GERMAN — interpret EVERY token as German, "
            "never as a similar-sounding English word (e.g. 'Porto' = German for "
            "postage, NOT English 'portable'). Expand German abbreviations "
            "(e.g. 'Geb.' -> Gebühren/fees; 'Str.' -> Straße; 'Masch.' -> Maschine).\n"
            f'Line item: "{term}"\n'
            + (f"This line was booked in the municipal ledger under: {context}. "
               "Use this booking context to disambiguate the abbreviation.\n" if context else "")
            + (f"Original ledger texts for this item: {samples}. "
               "Use them to work out what is actually being bought.\n" if samples else "")
            + (f"An analyst has clarified what this item is: '{hint}'. Treat that "
               "clarification as authoritative and classify accordingly.\n" if hint else "")
            + "\n"
            "Work out the MOST LIKELY product or service this denotes in a "
            "municipal context — municipalities procure e.g. road/traffic and "
            "water/sewage infrastructure, waste management, parks & cemeteries, "
            "public buildings, fire & safety, utilities, and administration / "
            "office supplies. EXPAND abbreviations, consider alternative "
            "spellings and SYNONYMS, and identify the head noun.\n\n"
            "Return STRICT JSON:\n"
            '{"meaning": "<one sentence IN GERMAN: what it most likely is>",'
            ' "product": "<most precise German product/service noun>",'
            ' "synonyms": ["<6-10 German search terms: the head noun, synonyms, '
            'alternative spellings, the broader category, and related specific '
            'terms>"],'
            ' "division": "<best 2-digit CPV division from the list, or \\"\\">"}\n\n'
            "CPV divisions:\n" + div_ref
        )
        parsed = _json.loads(classifier._chat_json(reason_prompt))
        meaning = str(parsed.get("meaning", "") or "").strip()
        product = str(parsed.get("product", "") or "").strip()
        synonyms = [str(s).strip() for s in (parsed.get("synonyms") or []) if str(s).strip()]
        div = str(parsed.get("division", "") or "").strip()[:2]
        if div not in classifier._known_divisions:
            div = ""
    except Exception as e:  # noqa: BLE001
        print(f"    [deep] reasoning step failed ({e})")
        return None

    # Wide candidate pool from the analyst hint (if any) + term + product + synonyms.
    pool: dict[str, tuple[str, float]] = {}
    for q in ([hint] if hint else []) + [term, product] + synonyms:
        if not q:
            continue
        for code, label, score in cb.search(q, k=10):
            if code not in pool or score > pool[code][1]:
                pool[code] = (label, score)
        if div:
            qn = normalize_text(q).lower()
            for code, label, score in classifier._scoped_candidates(qn, div):
                s100 = score * 100
                if code not in pool or s100 > pool[code][1]:
                    pool[code] = (label, s100)
    # Make sure GENERAL category codes (group/class headers) of the interpreted
    # division are present, so the shortlist always offers a broad option.
    if div and div in classifier._div_pos:
        for pos in classifier._div_pos[div]:
            code = classifier._lab_code[pos]
            digits = code.split("-")[0]
            if digits.endswith("0000") and digits[2:] != "000000":  # group/class, not root
                pool.setdefault(code, (classifier._lab_raw[pos], 45.0))
    cand = sorted(((c, l, s) for c, (l, s) in pool.items()),
                  key=lambda x: x[2], reverse=True)[:25]
    if not cand:
        return {"meaning": meaning, "product": product, "division": div, "shortlist": []}

    numbered = "\n".join(f"  {i}: {c}  {l}" for i, (c, l, _s) in enumerate(cand, 1))
    rank_prompt = (
        "You are an expert classifier for MUNICIPAL procurement.\n"
        f'Item: "{term}"  (interpreted: {meaning}; product: {product})\n\n'
        f"From the numbered CPV candidates below, choose up to {k} that an analyst "
        "should consider, ORDERED best-first. Deliberately include a MIX of "
        "broader category codes AND specific matches so the analyst can pick the "
        "right granularity. Drop clearly irrelevant ones. If none fit, return an "
        "empty list.\n\n"
        "Return STRICT JSON: {\"shortlist\": [{\"id\": <int>, "
        "\"note\": \"<=6 words IN GERMAN: why / how specific>\"}]}\n\n"
        "Candidates:\n" + numbered
    )
    try:
        rj = _json.loads(classifier._chat_json(rank_prompt))
        rows = rj.get("shortlist") if isinstance(rj, dict) else rj
        rows = rows if isinstance(rows, list) else []
    except Exception:  # noqa: BLE001
        rows = []
    shortlist: list[tuple[str, str, str]] = []
    seen: set[int] = set()
    for r in rows:
        try:
            idx = int(r.get("id"))
        except Exception:  # noqa: BLE001
            continue
        if 1 <= idx <= len(cand) and idx not in seen:
            seen.add(idx)
            c, l, _s = cand[idx - 1]
            shortlist.append((c, l, str(r.get("note", "") or "").strip()))
    if not shortlist:  # fallback to top fuzzy candidates if the LLM gave nothing usable
        shortlist = [(c, l, "") for c, l, _s in cand[:k]]
    return {"meaning": meaning, "product": product, "division": div,
            "shortlist": shortlist[:k]}


def llm_proposals(classifier: CPVClassifier, terms: list[str]) -> dict[str, dict]:
    """Map seed_key -> {cpv_code, cpv_label, decision, tier, confidence}.

    Uses the project's own classifier, so suggestions match a pipeline run.
    Degrades to {} if
    Ollama / the model is unavailable.
    """
    if not terms:
        return {}
    try:
        res = classifier.classify_many(terms)
    except Exception as e:  # noqa: BLE001
        print(f"  [cpv_curator] LLM proposals unavailable ({e}); fuzzy + manual only.")
        return {}
    out: dict[str, dict] = {}
    for _, r in res.iterrows():
        out[str(r.get("product_norm", ""))] = {
            "cpv_code": str(r.get("cpv_code", "") or ""),
            "cpv_label": str(r.get("cpv_label", "") or ""),
            "decision": str(r.get("decision", "") or ""),
            "tier": str(r.get("tier", "") or ""),
            "confidence": float(r.get("confidence", 0.0) or 0.0),
        }
    return out


# --------------------------------------------------------------------------- #
# Seed file IO
# --------------------------------------------------------------------------- #
def load_seed_frame(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_excel(path)
        df.columns = [str(c).strip().lower() for c in df.columns]
        for c in SEED_COLUMNS:
            if c not in df.columns:
                df[c] = ""
        return df[SEED_COLUMNS].copy()
    return pd.DataFrame(columns=SEED_COLUMNS)


def save_seed_frame(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in SEED_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    # blank / legacy match values mean the default exact full-string match
    df["match"] = df["match"].astype(str).str.strip().str.lower().replace(
        {"": "exact", "nan": "exact"})
    # de-dupe on (match, lowercased key), last write wins — an exact key and a
    # token head-word of the same spelling are distinct rows.
    df["_key"] = df["match"] + "|" + df["normalized_text"].map(normalize_text_lower)
    df = df.drop_duplicates(subset="_key", keep="last").drop(columns="_key")
    df = df.sort_values(["match", "normalized_text"]).reset_index(drop=True)
    df[SEED_COLUMNS].to_excel(path, index=False)


# --------------------------------------------------------------------------- #
# Interactive prompt helpers
# --------------------------------------------------------------------------- #
def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def _pick_code_manual(cb: Codebook) -> tuple[str, str] | None:
    code = _ask("    CPV code (8-digit, e.g. 30197642-8): ")
    if not code:
        return None
    if not cb.valid(code):
        # tolerate missing check-digit suffix by exact-prefix match
        cands = [c for c in cb.code_to_label if c.split("-")[0] == code.split("-")[0]]
        if len(cands) == 1:
            code = cands[0]
        else:
            print(f"    ! '{code}' is not in the codebook; not added.")
            return None
    return code, cb.label(code)


def _pick_from_list(options: list[tuple[str, str, float]]) -> tuple[str, str] | None:
    if not options:
        print("    (no candidates)")
        return None
    for i, (code, label, score) in enumerate(options, 1):
        print(f"      {i:>2}. {code:<13} {label}  ({score:.0f})")
    sel = _ask("    pick number (or blank to cancel): ")
    if not sel.isdigit() or not (1 <= int(sel) <= len(options)):
        return None
    code, label, _ = options[int(sel) - 1]
    return code, label


def _seed_row(key: str, code: str, label: str,
              match: str = "exact", source: str = "seed:curated") -> dict:
    return {"normalized_text": key, "cpv_code": code,
            "cpv_label_de": label, "source": source, "match": match}


def _seed_rows(it: dict, code: str, label: str) -> list[dict]:
    """Fan a confirmed (code, label) out to every underlying variant key of the
    (possibly quantity-collapsed) review group."""
    keys = it.get("member_keys") or [it["key"]]
    return [_seed_row(k, code, label) for k in keys]


def _confident(it: dict, cb: Codebook) -> bool:
    """Lenient Pass-1 confidence: a valid AUTO code at reasonable confidence is
    auto-accepted (the analyst bulk-reviews these), so only genuinely unsure
    items (UNCERTAIN / REJECT / SERVICE / no code / very low conf) fall through
    to the conversational pass."""
    p = it["prop"]
    code = p.get("cpv_code", "")
    if not (code and cb.valid(code)):
        return False
    if str(p.get("decision", "")) in ("UNCERTAIN", "REJECT", "SERVICE", ""):
        return False
    return float(p.get("confidence", 0.0) or 0.0) >= 0.5


def _pass2_converse(it: dict, cfg: Config, classifier: CPVClassifier,
                    cb: Codebook, args) -> tuple[str, list[dict] | None]:
    """PASS 2 — conversational resolution of one unsure term. Shows context +
    original texts + a candidate shortlist; the analyst picks a number, or simply
    DESCRIBES what the item is and the model re-proposes. Returns (action, rows)
    with action in add | skip | service | quit."""
    term = it["term"]
    context, samples = it.get("context", ""), it.get("samples", "")
    print(f"  {term!r}  €{it['spend']:,.0f}  tx={it['n_tx']}  {it['munis']}"
          + (f"\n  ledger context: {context}" if context else "")
          + (f"\n  original texts: {samples}" if samples else ""))

    def propose(hint: str = ""):
        if args.no_llm:
            return "", [(c, l, "") for c, l, _s in cb.search(hint or term, k=args.shortlist)]
        print(f"  {'re-analysing with your description' if hint else f'deep analysis ({cfg.cpv_llm_model})'}…")
        d = deep_shortlist(classifier, cb, term, context=context, samples=samples,
                           hint=hint, k=args.shortlist)
        sl = (d["shortlist"] if d else []) or [(c, l, "") for c, l, _s in cb.search(hint or term, k=args.shortlist)]
        return (d["meaning"] if d else ""), sl

    meaning, shortlist = propose()
    while True:
        if meaning:
            print(f"  interpreted: {meaning}")
        for n, (c, l, note) in enumerate(shortlist, 1):
            print(f"   {n:>2}. {c:<13} {l[:48]:<48}{(' — ' + note) if note else ''}")
        raw = _ask("   pick number · or DESCRIBE what it is · [c]ode · [/]search · "
                   "[0]none · [x]service · [k]skip · [q]uit > ")
        ans = raw.lower().strip()
        if ans in ("q", "quit"):
            return ("quit", None)
        if ans in ("k", "skip", "0", "none"):
            return ("skip", None)
        if ans in ("x", "service"):
            print("   marked service / not a product (excluded from the seed).")
            return ("skip", None)
        if ans in ("c", "code"):
            picked = _pick_code_manual(cb)
            if picked:
                return ("add", _seed_rows(it, picked[0], picked[1]))
            continue
        if ans in ("/", "search"):
            res = cb.search(_ask("     search codebook for: "), k=args.shortlist)
            if res:
                meaning, shortlist = "", [(c, l, "") for c, l, _s in res]
            continue
        if ans.isdigit() and 1 <= int(ans) <= len(shortlist):
            c, l, _n = shortlist[int(ans) - 1]
            return ("add", _seed_rows(it, c, l))
        # anything else = a free-text description -> re-propose using it as a hint
        meaning, shortlist = propose(hint=raw.strip())


def curate_candidates(args, cfg: Config, classifier: CPVClassifier, cb: Codebook) -> None:
    # Pass 1: fast-classify everything, bulk-accept the confident picks (analyst
    # reviews the list). Pass 2: converse to resolve the unsure / vetoed ones.
    by_muni = mine_candidates_by_municipality(cfg)
    munis = list(by_muni)
    if getattr(args, "municipality", None):
        want = args.municipality.lower()
        munis = [m for m in munis if m.lower() == want]
        if not munis:
            print(f"No municipality matching {args.municipality!r}. "
                  f"Available: {', '.join(by_muni)}")
            return

    seed_df = load_seed_frame(cfg.resolve(cfg.cpv_seed_lookup_path))
    decided: set[str] = set()   # shared global seed: don't re-review across municipalities

    all_items: list[dict] = []
    for muni in munis:
        cand = by_muni[muni]
        total = cand["spend"].sum()
        pool = cand[~cand["in_seed"] & ~cand["is_service"]].copy()
        pool = pool[~pool["seed_key"].isin(decided)]
        if args.min_spend:
            pool = pool[pool["spend"] >= args.min_spend]
        pool = pool.head(args.limit).reset_index(drop=True)
        if pool.empty:
            print(f"# {muni}: nothing to curate (top terms already seeded).")
            continue
        cov = 100 * pool["spend"].sum() / total if total else 0
        print(f"# {muni}: {len(pool)} term(s), €{pool['spend'].sum():,.0f} ≈ {cov:.1f}% of spend"
              + ("" if args.no_llm else f" — classifying with {cfg.cpv_llm_model}…"))
        proposals = {} if args.no_llm else llm_proposals(classifier, pool["display_term"].tolist())
        for _, row in pool.iterrows():
            t = row["display_term"]
            it = {"term": t, "key": row["seed_key"], "member_keys": list(row["member_keys"]),
                  "spend": float(row["spend"]), "n_tx": int(row["n_tx"]), "munis": muni,
                  "context": row.get("context", "") or "", "samples": row.get("samples", "") or "",
                  "prop": dict(proposals.get(t, {})), "fuzzy": cb.search(t, k=8)}
            it["confident"] = _confident(it, cb)
            decided.add(it["key"])
            all_items.append(it)

    if not all_items:
        print("\nNothing to curate.")
        return

    confident = [it for it in all_items if it["confident"]]
    queue = [it for it in all_items if not it["confident"]]
    accepted: list[dict] = []

    # ===== PASS 1 — bulk review of the auto-assigned (confident) terms =====
    print("\n" + "#" * 78)
    print(f"# PASS 1 — {len(confident)} auto-assigned term(s) across {len(munis)} municipality(ies).")
    print("# [Enter] accept ALL and continue to Pass 2 · type numbers to send those to Pass 2"
          " instead · [q] accept these and skip Pass 2")
    cur = None
    for n, it in enumerate(confident, 1):
        if it["munis"] != cur:
            cur = it["munis"]
            print(f"  --- {cur} ---")
        p = it["prop"]
        print(f"  {n:>3}. {it['term'][:36]:<36} €{it['spend']:>8,.0f}  -> "
              f"{p.get('cpv_code', '')} | {p.get('cpv_label', '')}")
    ans = _ask("\n  > ").lower().strip()
    quit_now = ans in ("q", "quit")
    veto = {int(t) for t in ans.replace(",", " ").split()
            if t.isdigit() and 1 <= int(t) <= len(confident)}
    for n, it in enumerate(confident, 1):
        if n in veto:
            queue.append(it)
        else:
            p = it["prop"]
            accepted.extend(_seed_rows(it, p["cpv_code"], p["cpv_label"] or cb.label(p["cpv_code"])))

    # ===== PASS 2 — conversational resolution of the unsure / vetoed terms =====
    if not quit_now and queue:
        print("\n" + "#" * 78)
        print(f"# PASS 2 — {len(queue)} term(s) to resolve. Pick a number, or just")
        print("# describe what the item is and it will re-propose a shortlist.")
        for n, it in enumerate(queue, 1):
            print("\n" + "=" * 78)
            print(f"[{n}/{len(queue)}]")
            action, rows = _pass2_converse(it, cfg, classifier, cb, args)
            if action == "quit":
                break
            if action == "add" and rows:
                accepted.extend(rows)

    # ===== write =====
    accepted = [a for a in accepted if str(a.get("cpv_code", "")).strip()]
    print("\n" + "=" * 78)
    print(f"Session: {len(accepted)} seed row(s) curated.")
    if not accepted:
        print("Nothing to write.")
        return
    if _ask(f"Write to {cfg.cpv_seed_lookup_path}? [y/N]: ").lower() not in ("y", "yes"):
        print("Discarded — seed file unchanged.")
        return
    out = pd.concat([seed_df, pd.DataFrame(accepted)], ignore_index=True)
    out = out[out["cpv_code"].astype(str).str.strip().ne("")]
    path = cfg.resolve(cfg.cpv_seed_lookup_path)
    save_seed_frame(out, path)
    print(f"Saved {path} — {len(accepted)} row(s) added "
          f"({len(out.drop_duplicates('normalized_text'))} total).")


def review_existing(cfg: Config, cb: Codebook) -> None:
    path = cfg.resolve(cfg.cpv_seed_lookup_path)
    seed_df = load_seed_frame(path)
    if seed_df.empty:
        print("Seed table is empty — nothing to review.")
        return
    keep: list[dict] = []
    print(f"Reviewing {len(seed_df)} existing seed row(s). "
          "[Enter]keep  [e]dit code  [d]elete  [q]save+quit\n")
    quit_early = False
    for _, row in seed_df.iterrows():
        term = row["normalized_text"]
        code = str(row["cpv_code"])
        label = cb.label(code) or row["cpv_label_de"]
        valid = "ok" if cb.valid(code) else "NOT IN CODEBOOK"
        print("=" * 78)
        print(f"{term!r}  ->  {code} | {label}   [{valid}]   src={row['source']}")
        choice = _ask("  > ").lower()
        if choice in ("q", "quit"):
            keep.append(row.to_dict())
            quit_early = True
            break
        if choice in ("d", "delete"):
            print("   deleted.")
            continue
        if choice in ("e", "edit"):
            picked = _pick_code_manual(cb)
            if picked:
                c, l = picked
                keep.append({"normalized_text": term, "cpv_code": c,
                             "cpv_label_de": l, "source": "seed:curated"})
                print(f"   -> {c} | {l}")
                continue
        # default keep, refreshing label from codebook
        keep.append({"normalized_text": term, "cpv_code": code,
                     "cpv_label_de": label or row["cpv_label_de"],
                     "source": row["source"] or "seed:verified"})
    if quit_early:
        # keep the remainder untouched
        seen = {k["normalized_text"] for k in keep}
        for _, row in seed_df.iterrows():
            if row["normalized_text"] not in seen:
                keep.append(row.to_dict())
    if _ask(f"\nWrite reviewed table to {cfg.cpv_seed_lookup_path}? [y/N]: ").lower() in ("y", "yes"):
        save_seed_frame(pd.DataFrame(keep), path)
        print(f"Saved {path} — {len(keep)} row(s).")
    else:
        print("Discarded — seed file unchanged.")


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Token-dispersion lens: surface recurring head words the classifier scatters
# --------------------------------------------------------------------------- #
def mine_dispersed_tokens(cfg: Config, min_items: int = 4,
                          top: int = 40) -> list[dict]:
    """Word-agnostic detector of token-seed candidates.

    Reads the CPV cache (every unique item text the classifier has resolved),
    groups texts by their standalone tokens, and ranks tokens that recur across
    many items but whose assigned CPV codes DISAGREE — many distinct codes
    and/or a high UNCERTAIN rate. Such a token is one the classifier cannot pin
    down consistently: a prime candidate for a curated token-seed. Nothing here
    is specific to any word — noisy modifier/unit tokens are dropped by a generic
    stopword list and the human decides the rest.
    """
    from collections import Counter, defaultdict
    cache_path = cfg.resolve(cfg.cpv_cache_path)
    if not cache_path.exists():
        print(f"[cpv_curator] no CPV cache at {cache_path}; run the pipeline first.")
        return []
    cache = json.loads(cache_path.read_text(encoding="utf-8"))

    items_by_tok: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for key, v in cache.items():
        code = str(v.get("cpv_code", "") or "")
        dec = str(v.get("decision", "") or "")
        seen: set[str] = set()
        for tok in seed_tokens(key):
            if (len(tok) < 4 or tok.isdigit() or tok in _TOKEN_STOPWORDS
                    or tok in seen):
                continue
            seen.add(tok)
            items_by_tok[tok].append((key, code, dec))

    rows: list[dict] = []
    for tok, items in items_by_tok.items():
        n = len(items)
        if n < min_items:
            continue
        codes = [c for _, c, _ in items if c]
        n_uncertain = sum(1 for _, c, d in items
                          if not c or d in ("UNCERTAIN", "REJECT"))
        distinct = len(set(codes))
        # perfectly consistent (one code, nothing unresolved) is NOT a problem
        if distinct <= 1 and n_uncertain == 0:
            continue
        dist = Counter(codes).most_common()
        # dispersion score: recurrence x (scatter + unresolved)
        score = n * (distinct + n_uncertain)
        rows.append({
            "token": tok, "n_items": n, "distinct_codes": distinct,
            "n_uncertain": n_uncertain, "score": score,
            "dominant": (dist[0] if dist else ("", 0)),
            "code_dist": dist[:6],
            "samples": [k for k, _, _ in items[:8]],
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:top]


def _resolve_token(tc: dict, cfg: Config, classifier: CPVClassifier,
                   cb: Codebook, args) -> tuple[str, dict | None]:
    """Present one dispersed-token cluster and let the analyst decide. Returns
    (action, seed_row) with action in {"add", "skip", "quit"}."""
    tok = tc["token"]
    print("\n" + "=" * 78)
    print(f"token '{tok}'  —  {tc['n_items']} item(s), "
          f"{tc['distinct_codes']} distinct code(s), {tc['n_uncertain']} uncertain")
    print("  current spread:")
    for code, cnt in tc["code_dist"]:
        print(f"    {cnt:>3}x  {code:<13} {cb.label(code)[:44]}")
    if tc["n_uncertain"]:
        print(f"    {tc['n_uncertain']:>3}x  (uncertain / no code)")
    print("  sample item texts:")
    for s in tc["samples"][:8]:
        print(f"    · {s[:64]}")

    samples = " | ".join(tc["samples"][:6])
    if args.no_llm:
        shortlist = [(c, l, "") for c, l, _s in cb.search(tok, k=args.shortlist)]
        meaning = ""
    else:
        prop = deep_shortlist(classifier, cb, tok, samples=samples, k=args.shortlist)
        meaning = (prop or {}).get("meaning", "")
        shortlist = (prop or {}).get("shortlist") or [
            (c, l, "") for c, l, _s in cb.search(tok, k=args.shortlist)]

    while True:
        if meaning:
            print(f"  model reads '{tok}' as: {meaning}")
        print(f"  pick a code to map EVERY '{tok}' item to it (token-seed):")
        for i, (c, l, note) in enumerate(shortlist, 1):
            print(f"    {i:>2}. {c:<13} {l[:42]}" + (f"  ({note})" if note else ""))
        print("  [number] set token-seed · [c] type code · [/] search · "
              "[k] skip · [q] quit")
        raw = _ask("  > ")
        ans = raw.lower().strip()
        if ans in ("q", "quit"):
            return ("quit", None)
        if ans in ("k", "skip", "", "0"):
            return ("skip", None)
        if ans in ("c", "code"):
            picked = _pick_code_manual(cb)
            if picked:
                return ("add", _seed_row(tok, picked[0], picked[1],
                                         match="token", source="seed:token"))
            continue
        if ans in ("/", "search"):
            res = cb.search(_ask("     search codebook for: "), k=args.shortlist)
            if res:
                shortlist = [(c, l, "") for c, l, _s in res]
            continue
        if ans.isdigit() and 1 <= int(ans) <= len(shortlist):
            c, l, _n = shortlist[int(ans) - 1]
            return ("add", _seed_row(tok, c, l, match="token", source="seed:token"))
        # free-text description -> re-propose using it as a hint
        if not args.no_llm and raw.strip():
            prop = deep_shortlist(classifier, cb, tok, samples=samples,
                                  hint=raw.strip(), k=args.shortlist)
            meaning = (prop or {}).get("meaning", meaning)
            shortlist = (prop or {}).get("shortlist") or shortlist


def curate_tokens(args, cfg: Config, classifier: CPVClassifier, cb: Codebook) -> None:
    """Dispersion lens: walk the recurring head-word tokens the classifier
    scatters and let the analyst pin each to one CPV code as a token-seed."""
    cands = mine_dispersed_tokens(cfg, min_items=args.min_items, top=args.limit)
    seed = load_seed_lookup(cfg.resolve(cfg.cpv_seed_lookup_path))
    cands = [c for c in cands if c["token"] not in seed.token]
    if not cands:
        print("No dispersed-token candidates (cache consistent or already seeded).")
        return
    print("\n" + "#" * 78)
    print(f"# TOKEN LENS — {len(cands)} recurring head word(s) whose items scatter "
          "across CPV codes, worst first.")
    print("# Seeding one maps its whole family deterministically; compound words "
          "(e.g. 'notenständer') are separate tokens and are unaffected.")
    seed_df = load_seed_frame(cfg.resolve(cfg.cpv_seed_lookup_path))
    accepted: list[dict] = []
    for tc in cands:
        action, row = _resolve_token(tc, cfg, classifier, cb, args)
        if action == "quit":
            break
        if action == "add" and row:
            accepted.append(row)
            print(f"   + token-seed '{row['normalized_text']}' -> {row['cpv_code']}")

    accepted = [a for a in accepted if str(a.get("cpv_code", "")).strip()]
    print("\n" + "=" * 78)
    print(f"Session: {len(accepted)} token-seed(s) curated.")
    if not accepted:
        print("Nothing to write.")
        return
    if _ask(f"Write to {cfg.cpv_seed_lookup_path}? [y/N]: ").lower() not in ("y", "yes"):
        print("Discarded — seed file unchanged.")
        return
    out = pd.concat([seed_df, pd.DataFrame(accepted)], ignore_index=True)
    out = out[out["cpv_code"].astype(str).str.strip().ne("")]
    path = cfg.resolve(cfg.cpv_seed_lookup_path)
    save_seed_frame(out, path)
    print(f"Saved {path} — {len(accepted)} token-seed(s) added.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive CPV seed-table curator.")
    ap.add_argument("--limit", type=int, default=None,
                    help="max candidate terms to walk per municipality "
                         f"(default {Config.curator_review_top_n}, shared with the "
                         f"other curators via Config.curator_review_top_n)")
    ap.add_argument("--municipality", default=None,
                    help="curate only this municipality (e.g. MunA); default: each in turn")
    ap.add_argument("--min-spend", type=float, default=0.0,
                    help="only consider candidates with at least this total spend (EUR)")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip qwen proposals; use fuzzy + manual only")
    ap.add_argument("--shortlist", type=int, default=10,
                    help="Round 2: number of CPV candidates to offer per term (default 10)")
    ap.add_argument("--review-existing", action="store_true",
                    help="revisit current seed rows instead of mining new ones")
    ap.add_argument("--tokens", action="store_true",
                    help="token-dispersion lens: surface recurring head words the "
                         "classifier scatters across many CPV codes and seed them")
    ap.add_argument("--min-items", type=int, default=4,
                    help="--tokens: minimum distinct item texts a token must recur in")
    ap.add_argument("--reset", action="store_true",
                    help="wipe the seed table (backed up to *.bak.xlsx) and start fresh")
    args = ap.parse_args(argv)

    cfg = Config()
    if args.limit is None:
        args.limit = cfg.curator_review_top_n
    print(f"[cpv_curator] codebook={cfg.cpv_codebook_path}  "
          f"seed={cfg.cpv_seed_lookup_path}  model={cfg.cpv_llm_model}")
    print(f"[cpv_curator] reviewing top {args.limit} candidate terms by spend "
          f"per municipality")

    if args.reset:
        seed_path = cfg.resolve(cfg.cpv_seed_lookup_path)
        if seed_path.exists():
            bak = seed_path.with_suffix(".bak.xlsx")
            existing = load_seed_frame(seed_path)
            existing.to_excel(bak, index=False)
            save_seed_frame(existing.iloc[0:0], seed_path)  # write empty (headers only)
            print(f"[cpv_curator] --reset: {len(existing)} row(s) backed up to "
                  f"{bak.name}; seed table is now empty.")
        else:
            print("[cpv_curator] --reset: no existing seed table; starting empty.")

    # The classifier loads the codebook + builds the DE index without needing
    # Ollama; Ollama is only touched when we actually request proposals.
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
        min_llm_candidate_score=cfg.cpv_min_llm_candidate_score,
    )
    cb = Codebook(classifier)

    if args.review_existing:
        review_existing(cfg, cb)
    elif args.tokens:
        curate_tokens(args, cfg, classifier, cb)
    else:
        curate_candidates(args, cfg, classifier, cb)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
