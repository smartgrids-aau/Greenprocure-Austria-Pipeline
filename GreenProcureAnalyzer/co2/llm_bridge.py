"""LLM-driven bridge: map CPV codes to ecoinvent LCIA activities.

For each CPV code we need a CO2 factor for, the bridge:

  1. Checks a manual-override map (written by tools/co2_curator.py) — a
     domain-expert mapping wins unconditionally.
  2. Checks a disk cache — resolved once, free thereafter.
  3. Otherwise resolves it in three LLM-assisted stages:

       INTERPRET  qwen reads the CPV category and decides whether it is a
                  single MATERIAL (bought by weight — salt, flocculant,
                  activated carbon, paper) or a COMPOSITE manufactured good
                  (electronics, furniture, tools) made of several materials.
                  It returns English material synonyms (for retrieval), the
                  principal component materials with approximate mass fractions,
                  and a typical purchase price (EUR/kg).

       RETRIEVE   rapidfuzz shortlists ecoinvent 'market for' activities
                  (restricted to kg-unit rows) for each material, using the
                  LLM's synonyms as queries. Fuzzy matching only retrieves;
                  it never accepts a match on its own.

       RANK       qwen picks the best ecoinvent activity per material from its
                  shortlist by index (cannot hallucinate an out-of-list row).

  The per-code factor is then the (mass-fraction weighted) mean of the chosen
  activities' GWP100, in kg CO2-eq per kg. A per-EUR factor (co2_eur_factor =
  factor / price) is also stored so downstream code can estimate CO2 for
  purchases that have a spend but no reported weight (see co2/bridge.py).

"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from rapidfuzz import process, fuzz

from .. import llm_usage

try:
    from ollama import chat as ollama_chat
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False


# Bridge schema downstream code understands. co2_eur_factor (kg CO2-eq per EUR)
# is appended so a spend-based estimate is possible when physical weight is
# missing; it is optional and back-fills as "" for older override files.
BRIDGE_COLUMNS = ["cpv_code", "lca_proxy_activity", "co2_factor", "unit",
                  "source_method", "co2_eur_factor"]

# Ollama structured-output schemas. Passing the exact answer shape (rather than
# the loose format="json") stops thinking models (qwen3) echoing the input.
INTERPRET_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "type": {"type": "string"},               # "material" | "composite"
                    "synonyms": {"type": "array", "items": {"type": "string"}},
                    "components": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "material": {"type": "string"},
                                "fraction": {"type": "number"},
                            },
                            "required": ["material", "fraction"],
                        },
                    },
                    "price_eur_per_kg": {"type": ["number", "null"]},
                },
                "required": ["id", "type", "synonyms", "components", "price_eur_per_kg"],
            },
        }
    },
    "required": ["results"],
}

PICK_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "ecoinvent_id": {"type": ["integer", "null"]},
                    "confidence": {"type": "number"},
                },
                "required": ["id", "ecoinvent_id"],
            },
        }
    },
    "required": ["results"],
}


def _answer_list(parsed, answer_keys: tuple[str, ...]) -> list:
    """Pull the answer array out of whatever wrapper the model returned."""
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        lists = [v for v in parsed.values()
                 if isinstance(v, list) and v and isinstance(v[0], dict)]
        for v in lists:
            if any(k in v[0] for k in answer_keys):
                return v
        for v in lists:
            if "id" in v[0]:
                return v
        if lists:
            return lists[0]
    raise ValueError("LLM returned no usable answer array")


def load_manual_overrides(path: str | Path | None) -> dict[str, dict]:
    """Load the manual override file if it exists. Returns {cpv_code: row}."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    df = pd.read_excel(p) if p.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(p)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"cpv_code", "lca_proxy_activity", "co2_factor", "unit", "source_method"}
    missing = required - set(df.columns)
    if missing:
        print(f"  [llm_bridge] WARNING: override file {p} missing columns {sorted(missing)}; ignoring")
        return {}
    if "co2_eur_factor" not in df.columns:
        df["co2_eur_factor"] = ""
    out: dict[str, dict] = {}
    for _, row in df.iterrows():
        code = str(row["cpv_code"]).strip()
        if code:
            out[code] = {k: row[k] for k in BRIDGE_COLUMNS}
    print(f"  [llm_bridge] loaded {len(out)} manual overrides from {p}")
    return out


class LLMBridge:
    """Resolve CPV code -> ecoinvent activity + CO2 factor via override, cache,
    and an interpret->retrieve->rank LLM pipeline."""

    def __init__(
        self,
        ecoinvent: pd.DataFrame,
        cache_path: str | Path | None = None,
        manual_overrides_path: str | Path | None = None,
        shortlist_size: int = 15,
        llm_model: str = "qwen3:30b-a3b",
        llm_batch_size: int = 10,
        fuzzy_auto_threshold: int = 92,  # retained for API compat; no longer auto-accepts
    ):
        # Restrict to "market for" activities — buying a product on the market
        # is the right proxy for procurement (vs. operating a production route).
        full = ecoinvent.reset_index(drop=True).copy()
        self.ecoinvent = full[full["activity_name"].str.startswith("market for")].reset_index(drop=True).copy()
        if self.ecoinvent.empty:
            self.ecoinvent = full

        from .ecoinvent_loader import activity_search_text
        self.ecoinvent["search_text"] = self.ecoinvent.apply(activity_search_text, axis=1)
        self._search_index = self.ecoinvent["search_text"].tolist()
        # Positions of kg-unit activities: the mass route multiplies grams by a
        # kg-basis factor, so a blended factor must be built from kg rows only.
        units = self.ecoinvent.get("unit", pd.Series([""] * len(self.ecoinvent)))
        self._kg_positions = [i for i, u in enumerate(units) if str(u).strip() == "kg"]

        self.manual_overrides = load_manual_overrides(manual_overrides_path)

        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text())
                print(f"  [llm_bridge] loaded {len(self.cache)} cached CPV->ecoinvent mappings")
            except Exception as e:
                print(f"  [llm_bridge] cache load failed ({e}); starting empty")

        self.shortlist_size = shortlist_size
        self.llm_model = llm_model
        self.llm_batch_size = llm_batch_size
        self.fuzzy_auto_threshold = fuzzy_auto_threshold

    # -- main API ---------------------------------------------------------

    def build_bridge(
        self,
        cpv_codes_with_labels: list[tuple[str, str]],
        en_labels: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        """Return a bridge DataFrame (BRIDGE_COLUMNS) for the supplied CPV codes."""
        rows: list[dict] = []
        residual: list[tuple[int, str, str, str]] = []   # (row_idx, code, label_de, label_en)
        en_labels = en_labels or {}

        for i, (code, label) in enumerate(cpv_codes_with_labels):
            code = str(code).strip()
            label = str(label or "").strip()
            en = str(en_labels.get(code, "") or "")

            if not code or code in ("UNCLASSIFIED", "SERVICE"):
                rows.append(self._empty_row(code))
                continue
            if code in self.manual_overrides:
                rows.append(self._row_from_override(code, self.manual_overrides[code]))
                continue
            if code in self.cache:
                rows.append(self._row_from_cache(code, self.cache[code]))
                continue
            rows.append(self._empty_row(code))
            residual.append((i, code, label, en))

        if residual:
            if OLLAMA_AVAILABLE:
                self._resolve(residual, rows)
            else:
                print(f"  [llm_bridge] ollama unavailable; {len(residual)} CPV codes left unmapped")

        self._save_cache()
        return pd.DataFrame(rows, columns=BRIDGE_COLUMNS)

    def interpret_one(self, code: str, label: str, en: str, hint: str = "") -> dict | None:
        """Single-item INTERPRET call, used by tools/co2_curator.py.

        hint: an optional free-text clarification from the human curator
        (e.g. "these are PVC ring binders, not paper") — treated as
        authoritative and folded into the reasoning."""
        if not OLLAMA_AVAILABLE:
            return None
        hints = {0: hint} if hint.strip() else None
        return self._interpret([(0, code, label, en)], hints=hints).get(0)

    # -- resolution pipeline ---------------------------------------------

    def _resolve(self, residual: list[tuple[int, str, str, str]], rows: list[dict]) -> None:
        print(f"  [llm_bridge] resolving {len(residual)} CPV codes "
              f"(interpret -> retrieve -> rank), model={self.llm_model}")

        # Stage 1: INTERPRET (batched) -> spec per residual index j
        specs = self._interpret(residual)

        # Stage 2: RETRIEVE -> flat list of component-resolution items
        comp_items: list[dict] = []
        for j, (_i, _code, _label, _en) in enumerate(residual):
            spec = specs.get(j)
            if not spec:
                continue
            for cidx, comp in enumerate(spec["components"]):
                cands = self._fuzzy_candidates(comp["queries"], k=self.shortlist_size, kg_only=True)
                comp_items.append({
                    "j": j, "cidx": cidx, "material": comp["material"],
                    "fraction": float(comp.get("fraction", 0.0) or 0.0),
                    "cands": cands, "chosen": None,
                })

        # Stage 3: RANK (batched) -> chosen ecoinvent position per component
        self._pick_components(comp_items)

        # Stage 4: BLEND -> one bridge row per code
        picks_by_j: dict[int, list[dict]] = {}
        for ci in comp_items:
            if ci["chosen"] is not None:
                picks_by_j.setdefault(ci["j"], []).append(ci)

        for j, (i, code, label, _en) in enumerate(residual):
            spec = specs.get(j)
            picks = picks_by_j.get(j, [])
            if not spec or not picks:
                why = "interpret failed" if not spec else "no ecoinvent proxy found"
                rows[i] = self._reject_row(code, why)
                self._remember(code, rows[i])
                continue
            row = self._blend_row(code, spec, picks)
            rows[i] = row
            self._remember(code, row)
        self._save_cache()

    def _interpret(self, residual: list[tuple[int, str, str, str]],
                   hints: dict[int, str] | None = None) -> dict[int, dict]:
        """qwen classifies each CPV category as material/composite and returns
        synonyms, component materials + mass fractions, and a price (EUR/kg).
        Returns {j: spec} where spec.components carry retrieval 'queries'.

        hints: optional {residual_index: analyst_hint} — a human clarification
        the model must treat as authoritative for that item (see
        interpret_one)."""
        out: dict[int, dict] = {}
        hints = hints or {}
        total = len(residual)
        bs = self.llm_batch_size
        for start in range(0, total, bs):
            batch = residual[start:start + bs]
            payload = []
            for k, (_i, _code, label, en) in enumerate(batch):
                item = {"id": start + k, "cpv_de": label, "cpv_en": en}
                h = hints.get(start + k)
                if h:
                    item["analyst_hint"] = h
                payload.append(item)
            prompt = (
                "You map EU municipal procurement categories (CPV) to ecoinvent "
                "'market for' activities for CO2 footprinting. For EACH item decide:\n"
                "- type='material' if it is a substance/simple product bought by "
                "weight (e.g. salt, flocculant, activated carbon, paper, sand, "
                "fertiliser). Then components = [{material, fraction:1.0}] with the "
                "single best English material name, and synonyms = 4-8 English "
                "material names as ecoinvent would name them.\n"
                "- type='composite' if it is a manufactured good made of several "
                "materials (e.g. electrical apparatus, furniture, tools, vehicles). "
                "Then components = 2-4 PRINCIPAL materials with approximate MASS "
                "fractions summing to ~1.0 (e.g. switchgear: steel 0.4, copper 0.2, "
                "plastic 0.25, aluminium 0.15), each an English material name; "
                "synonyms = English names of the product.\n"
                "- price_eur_per_kg = the price a MUNICIPALITY ACTUALLY PAYS per "
                "kg of the FINISHED, PROCESSED good it procures — i.e. invoice "
                "price divided by the item's physical weight. This is NOT the raw "
                "bulk-commodity/material price: it must include manufacturing, "
                "printing, assembly, packaging and retail margin. Rule of thumb: "
                "heavily processed or low-mass goods cost a LOT per kg, bulk raw "
                "commodities cost little. Anchors: printed paper / worksheets / "
                "books ~3-10 (NOT raw pulp ~0.1); banknote/security paper ~50+; "
                "de-icing salt, sand, gravel ~0.1-0.3; steel screws/bolts/hardware "
                "~3-8; cables/electrical apparatus ~10-40; electronics / circuit "
                "boards ~50-500. Give your best finished-good estimate as a number; "
                "null only if truly impossible.\n"
                "Use English material names an LCA database would list (e.g. "
                "'sodium chloride' not 'road salt'; 'aluminium sulfate' for "
                "flocculant; 'steel, low-alloyed'; 'polyethylene').\n"
                "If an item carries an 'analyst_hint' field, a human curator has "
                "told you what it actually is or what it's made of — that "
                "overrides your own guess; classify strictly according to it.\n\n"
                "Return strict JSON: {\"results\": [{\"id\": N, \"type\": "
                "\"material|composite\", \"synonyms\": [..], \"components\": "
                "[{\"material\": \"..\", \"fraction\": 0.0}], \"price_eur_per_kg\": "
                "0.0}]}\n\n"
                "Items:\n" + json.dumps(payload, ensure_ascii=False)
            )
            try:
                parsed = json.loads(self._chat(prompt, INTERPRET_SCHEMA))
                by_id = {int(r["id"]): r for r in _answer_list(parsed, ("type", "components")) if "id" in r}
            except Exception as e:  # noqa: BLE001
                print(f"  [llm_bridge] interpret batch failed: {e}")
                by_id = {}
            for k, (_i, _code, label, en) in enumerate(batch):
                r = by_id.get(start + k)
                if not r:
                    continue
                typ = str(r.get("type", "") or "material").lower().strip()
                syns = [str(s).strip() for s in (r.get("synonyms") or []) if str(s).strip()]
                comps_in = r.get("components") or []
                comps: list[dict] = []
                for c in comps_in:
                    mat = str(c.get("material", "") or "").strip()
                    if not mat:
                        continue
                    frac = float(c.get("fraction", 0.0) or 0.0)
                    # Search on the material name plus the product-level
                    # synonyms, so whole-product activities stay reachable.
                    queries = [mat] + syns
                    comps.append({"material": mat, "fraction": frac or 1.0, "queries": queries})
                if not comps and syns:  # fallback: treat as single material via synonyms
                    comps = [{"material": syns[0], "fraction": 1.0, "queries": syns}]
                price = r.get("price_eur_per_kg")
                try:
                    price = float(price) if price is not None else None
                except (TypeError, ValueError):
                    price = None
                out[start + k] = {"type": typ, "synonyms": syns,
                                  "components": comps, "price_eur_per_kg": price}
            print(f"  [llm_bridge] interpret: {min(start + bs, total)}/{total}")
        return out

    def _pick_components(self, comp_items: list[dict]) -> None:
        """qwen picks the best ecoinvent activity (by index) for each component
        from its fuzzy shortlist. Sets comp_item['chosen'] to an ecoinvent
        position or leaves it None (no plausible proxy)."""
        rankable = [ci for ci in comp_items if ci["cands"]]
        total = len(rankable)
        if not total:
            return
        bs = max(1, min(self.llm_batch_size, 8))
        for start in range(0, total, bs):
            batch = rankable[start:start + bs]
            payload = []
            for ridx, ci in enumerate(batch, start=start):
                payload.append({
                    "id": ridx,
                    "material": ci["material"],
                    "candidates": [{
                        "ecoinvent_id": int(idx),
                        "product": self.ecoinvent.iloc[idx].get("reference_product", "")
                                   or self.ecoinvent.iloc[idx]["activity_name"],
                        "gwp100_kg_per_kg": round(float(self.ecoinvent.iloc[idx]["gwp100"]), 4),
                    } for (idx, _t, _s) in ci["cands"]],
                })
            prompt = (
                "You are an LCA expert. For each material choose the ecoinvent "
                "'market for' candidate whose product best represents buying that "
                "material, for a CO2 (GWP100) estimate.\n"
                "- Prefer a GENERIC commodity form of the material.\n"
                "- AVOID candidates that are infrastructure, plant, equipment or "
                "waste-treatment rows (often absurdly large GWP) unless the "
                "material genuinely IS that.\n"
                "- Return ecoinvent_id chosen from the candidate list, or null if "
                "none is a reasonable proxy. Do not invent ids.\n\n"
                "Return strict JSON: {\"results\": [{\"id\": N, \"ecoinvent_id\": "
                "N_or_null, \"confidence\": 0.0-1.0}]}\n\n"
                "Items:\n" + json.dumps(payload, ensure_ascii=False)
            )
            try:
                parsed = json.loads(self._chat(prompt, PICK_SCHEMA))
                by_id = {int(r["id"]): r for r in _answer_list(parsed, ("ecoinvent_id",)) if "id" in r}
            except Exception as e:  # noqa: BLE001
                print(f"  [llm_bridge] rank batch failed: {e}")
                by_id = {}
            for ridx, ci in enumerate(batch, start=start):
                item = by_id.get(ridx)
                allowed = {idx for (idx, _t, _s) in ci["cands"]}
                if not item:
                    continue
                eco_id = item.get("ecoinvent_id")
                if eco_id is None:
                    continue
                try:
                    eco_id = int(eco_id)
                except (TypeError, ValueError):
                    continue
                if eco_id in allowed:
                    ci["chosen"] = eco_id
            print(f"  [llm_bridge] rank: {min(start + bs, total)}/{total}")

        # Rescue: if the model abstained but a candidate is a near-exact lexical
        # match for the material name (token_set_ratio only — never the
        # substring-happy partial_ratio), take it. Keeps obvious commodities
        # (activated carbon -> 'activated carbon, granular') from being dropped
        # by an over-cautious model.
        for ci in rankable:
            if ci["chosen"] is not None:
                continue
            best_idx, best_ts = None, 0.0
            for (idx, _t, _s) in ci["cands"]:
                prod = str(self.ecoinvent.iloc[idx].get("reference_product", "")
                           or self.ecoinvent.iloc[idx]["activity_name"])
                ts = fuzz.token_set_ratio(ci["material"].lower(), prod.lower())
                if ts > best_ts:
                    best_ts, best_idx = ts, idx
            if best_idx is not None and best_ts >= 90:
                ci["chosen"] = best_idx

    # -- retrieval --------------------------------------------------------

    def _fuzzy_candidates(self, queries: list[str], k: int = 12,
                          kg_only: bool = True) -> list[tuple[int, str, float]]:
        """Top-k (position, search_text, score) ecoinvent candidates over a set
        of query strings. Dual scorer (token_set + partial); best score per row.
        Restricted to kg-unit rows when kg_only (needed for the mass basis)."""
        positions = self._kg_positions if kg_only else list(range(len(self._search_index)))
        if not positions or not queries:
            return []
        pool = {p: self._search_index[p] for p in positions}
        best: dict[int, float] = {}
        for q in queries:
            ql = str(q).strip().lower()
            if not ql:
                continue
            for scorer in (fuzz.token_set_ratio, fuzz.partial_ratio):
                for _txt, sc, idx in process.extract(ql, pool, scorer=scorer, limit=k):
                    if idx not in best or sc > best[idx]:
                        best[idx] = sc
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]
        return [(idx, self._search_index[idx], float(sc)) for idx, sc in ranked]

    # -- row builders -----------------------------------------------------

    def _blend_row(self, code: str, spec: dict, picks: list[dict]) -> dict:
        """Mass-fraction weighted mean of the chosen activities' GWP100."""
        tot = sum(ci["fraction"] for ci in picks) or 1.0
        factor = 0.0
        parts: list[str] = []
        for ci in picks:
            eco = self.ecoinvent.iloc[ci["chosen"]]
            w = ci["fraction"] / tot
            factor += w * float(eco["gwp100"])
            prod = str(eco.get("reference_product", "") or eco["activity_name"])
            parts.append(f"{w * 100:.0f}% {prod}")
        price = spec.get("price_eur_per_kg")
        eur = (factor / price) if (price and price > 0) else None
        kind = spec.get("type", "material")
        activity = (("material: " if len(picks) == 1 else "composite: ") + " + ".join(parts))[:250]
        return {
            "cpv_code": code,
            "lca_proxy_activity": activity,
            "co2_factor": float(factor),
            "unit": "kg",
            "source_method": f"ecoinvent (via bridge {kind}"
                             + (f", price={price:g} EUR/kg" if price else "") + ")",
            "co2_eur_factor": (float(eur) if eur is not None else None),
        }

    def _empty_row(self, code: str) -> dict:
        return {"cpv_code": code, "lca_proxy_activity": "", "co2_factor": None,
                "unit": "", "source_method": "", "co2_eur_factor": None}

    def _reject_row(self, code: str, why: str) -> dict:
        r = self._empty_row(code)
        r["source_method"] = f"ecoinvent (via bridge, UNMAPPED: {why})"
        return r

    def _row_from_override(self, code: str, ov: dict) -> dict:
        def _num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
        return {
            "cpv_code": code,
            "lca_proxy_activity": ov.get("lca_proxy_activity", ""),
            "co2_factor": _num(ov.get("co2_factor")),
            "unit": ov.get("unit", ""),
            "source_method": str(ov.get("source_method", "")) + " [manual]",
            "co2_eur_factor": _num(ov.get("co2_eur_factor")),
        }

    def _row_from_cache(self, code: str, c: dict) -> dict:
        return {
            "cpv_code": code,
            "lca_proxy_activity": c.get("lca_proxy_activity", ""),
            "co2_factor": c.get("co2_factor"),
            "unit": c.get("unit", ""),
            "source_method": c.get("source_method", ""),
            "co2_eur_factor": c.get("co2_eur_factor"),
        }

    def _row_from_ecoinvent(self, code: str, idx: int, confidence: float, tier: str) -> dict:
        """Single-activity row (used by the interactive curator's deep dive)."""
        eco = self.ecoinvent.iloc[idx]
        return {
            "cpv_code": code,
            "lca_proxy_activity": eco["activity_name"]
            + (f" | {eco['reference_product']}" if eco.get("reference_product") else "")
            + (f" [{eco['location']}]" if eco.get("location") else ""),
            "co2_factor": float(eco["gwp100"]),
            "unit": str(eco.get("unit", "") or ""),
            "source_method": f"{eco.get('source_method', 'ecoinvent')} (via {tier}, conf={confidence:.2f})",
            "co2_eur_factor": None,
        }

    # -- persistence ------------------------------------------------------

    def _remember(self, code: str, row: dict) -> None:
        self.cache[code] = {k: row.get(k) for k in BRIDGE_COLUMNS}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=2, default=str)
            )
        except Exception as e:
            print(f"  [llm_bridge] cache save failed: {e}")

    def _chat(self, prompt: str, schema: dict) -> str:
        resp = ollama_chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0, "num_ctx": 8192},
            format=schema,
            think=False,
        )
        llm_usage.record(resp, "co2_bridge")
        return resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
