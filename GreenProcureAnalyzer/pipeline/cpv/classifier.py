"""CPV classifier: language-model interpretation with division-scoped matching.

Tier 0 -- gates: text naming no product (``uninformative_keywords``) is
          rejected; text matching a ``service_keywords`` word is SERVICE.
Tier 1 -- curated seed lookup, then the cache. Identity matches only.
          Warning: seeds and gates are checked BEFORE the cache, so a stale
          cached answer cannot override a curated one.
Tier 2 -- the model expands the German text into a clean product phrase and
          picks a 2-digit CPV division.
Tier 3 -- fuzzy match of that phrase against the German labels of the chosen
          division only; a strong token-set match is accepted.
Tier 4 -- the model picks from a numbered, division-scoped shortlist, so it
          cannot return a code outside the list.

Results are cached as {normalised lowercase text: result}. Without Ollama the
model tiers return UNCERTAIN.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from rapidfuzz import process, fuzz

from ... import llm_usage
from ..normalize import normalize_text, normalize_text_lower
from . import codebook as codebook_mod
from .codebook import cpv_division
from .lookup import load_seed_lookup, SeedLookup

try:
    from ollama import chat as ollama_chat
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False


def _results_schema(item_props: dict) -> dict:
    """An Ollama structured-output schema of shape {"results": [ {item} ]}."""
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": item_props,
                    "required": list(item_props),
                },
            }
        },
        "required": ["results"],
    }


# Interpret tier: expand cryptic German term -> clean phrase + CPV division.
INTERPRET_SCHEMA = _results_schema({
    "id": {"type": "integer"},
    "clean": {"type": "string"},
    "division": {"type": "string"},
})

# Confirm tier: pick the best candidate BY INDEX (choice) with a confidence.
CONFIRM_SCHEMA = _results_schema({
    "id": {"type": "integer"},
    "choice": {"type": "integer"},
    "confidence": {"type": "number"},
})


@dataclass
class CPVResult:
    cpv_code: str = ""
    cpv_label: str = ""
    confidence: float = 0.0
    decision: str = "UNCERTAIN"   # AUTO, SERVICE, UNCERTAIN, REJECT
    rationale: str = ""
    tier: str = ""                # "lookup", "token", "llm", "cache", "service", "none"


def _extract_answer_list(parsed, answer_keys: tuple[str, ...]) -> list:
    """Pull the answer array out of whatever shape the LLM returned.

    Local models wrap the array under arbitrary keys ("results", "mappings",
    …) and sometimes echo the *input* under "items" alongside the real
    answers under another key. So we don't trust a fixed key: we prefer the
    list whose elements actually carry answer fields (answer_keys), then any
    list with an "id", then the first list, then a dict-keyed-by-id.
    """
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        list_vals = [v for v in parsed.values()
                     if isinstance(v, list) and v and isinstance(v[0], dict)]
        for v in list_vals:                       # answer-bearing list wins
            if any(k in v[0] for k in answer_keys):
                return v
        for v in list_vals:                       # else any id-keyed list
            if "id" in v[0]:
                return v
        if list_vals:
            return list_vals[0]
        # dict keyed by id: {"0": {...}, "1": {...}}
        if parsed and all(isinstance(v, dict) for v in parsed.values()):
            out = []
            for k, v in parsed.items():
                row = dict(v)
                row.setdefault("id", k)
                out.append(row)
            return out
    raise ValueError("LLM returned no usable answer array")


class CPVClassifier:
    def __init__(
        self,
        codebook_path: str | Path,
        seed_lookup_path: Optional[str | Path] = None,
        cache_path: Optional[str | Path] = None,
        language_column: str = "DE",
        token_threshold: int = 88,
        llm_shortlist_size: int = 20,
        llm_batch_size: int = 25,
        llm_model: str = "qwen3:30b-a3b-instruct-2507-q4_K_M",
        service_keywords: Optional[list[str]] = None,
        uninformative_keywords: Optional[list[str]] = None,
        min_llm_candidate_score: int = 20,
    ):
        self.codebook = codebook_mod.load_codebook(codebook_path, language_column)
        print(f"  [CPVClassifier] loaded {len(self.codebook)} CPV codes from {Path(codebook_path).name}")

        self.label_col = "cpv_label_de" if language_column == "DE" else "cpv_label_en"

        # German-only label index, normalised for scoring and raw for display.
        self._lab_norm: list[str] = []
        self._lab_raw: list[str] = []
        self._lab_code: list[str] = []
        self._lab_div: list[str] = []
        # Per-division views for scoped matching.
        self._div_pos: dict[str, list[int]] = defaultdict(list)
        # Division titles (NN000000 header rows) for the interpret prompt.
        self._div_name: dict[str, str] = {}

        for _, row in self.codebook.iterrows():
            code = str(row["cpv_code"])
            lbl = str(row.get(self.label_col, "") or "").strip()
            if not lbl:
                continue
            div = cpv_division(code)
            if code[2:8] == "000000":
                self._div_name[div] = lbl
            pos = len(self._lab_norm)
            self._lab_norm.append(normalize_text(lbl).lower())
            self._lab_raw.append(lbl)
            self._lab_code.append(code)
            self._lab_div.append(div)
            self._div_pos[div].append(pos)

        self._known_divisions = set(self._div_pos)

        # Seed lookup (exact identity matches only)
        self.seed: SeedLookup = SeedLookup()
        if seed_lookup_path:
            self.seed = load_seed_lookup(seed_lookup_path)
            if self.seed:
                print(f"  [CPVClassifier] loaded {len(self.seed)} seed lookups")

        # Cache
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text())
                print(f"  [CPVClassifier] loaded {len(self.cache)} cached classifications")
            except Exception as e:
                print(f"  [CPVClassifier] cache load failed ({e}); starting empty")

        self.accept_threshold = token_threshold      # within-division AUTO bar
        self.min_llm_candidate_score = min_llm_candidate_score
        self.llm_shortlist_size = llm_shortlist_size
        self.llm_batch_size = llm_batch_size
        # Confirm tier presents a numbered candidate list per item; keep
        # batches and option counts small so the prompt + JSON answer fit
        # comfortably inside num_ctx (otherwise output truncates -> choice 0).
        self.confirm_batch_size = min(llm_batch_size, 10)
        self.confirm_options = 12
        self.llm_model = llm_model
        self._code_to_label = dict(zip(self.codebook["cpv_code"].astype(str),
                                       self.codebook[self.label_col]))

        kws = service_keywords or []
        self._service_patterns = [
            re.compile(r"\b" + re.escape(kw.lower()) + r"\b")
            for kw in kws if kw.strip()
        ]
        # "=word" matches only the whole text; anything else matches as a word
        self._uninformative_patterns = [
            re.compile(r"^" + re.escape(kw[1:].lower()) + r"$") if kw.startswith("=")
            else re.compile(r"\b" + re.escape(kw.lower()) + r"\b")
            for kw in (uninformative_keywords or []) if kw.strip()
        ]

    # -- public API ---------------------------------------------------------

    def classify_many(self, texts: list[str]) -> pd.DataFrame:
        norm_keys = [normalize_text_lower(t) for t in texts]
        results: list[CPVResult] = [CPVResult() for _ in texts]

        # Pass 1: service / cache / seed (identity-only shortcuts)
        residual_idx: list[int] = []
        for i, key in enumerate(norm_keys):
            if not key:
                r = CPVResult(decision="REJECT", rationale="empty", tier="none")
                results[i] = r
                continue
            if self._is_uninformative(key):
                # Treated like an empty description; not cached.
                r = CPVResult(decision="REJECT",
                              rationale="description names no product",
                              tier="uninformative")
                results[i] = r
                continue
            if self._is_service(key):
                r = CPVResult(decision="SERVICE", rationale="matched service keyword",
                              tier="service", confidence=1.0)
                results[i] = r
                self._remember(key, r)
                continue
            # Seed before cache, so a curated seed beats a stale cached answer.
            seed_hit = self.seed.match(key)
            if seed_hit:
                code, note = seed_hit
                r = CPVResult(cpv_code=code, cpv_label=self._code_to_label.get(code, ""),
                              confidence=1.0, decision="AUTO",
                              rationale=note, tier="lookup")
                results[i] = r
                self._remember(key, r)
                continue
            if key in self.cache:
                c = self.cache[key]
                results[i] = CPVResult(
                    cpv_code=c.get("cpv_code", ""), cpv_label=c.get("cpv_label", ""),
                    confidence=float(c.get("confidence", 0.0)),
                    decision=c.get("decision", "UNCERTAIN"),
                    rationale=c.get("rationale", ""), tier=c.get("tier", "cache"),
                )
                continue
            residual_idx.append(i)

        if not residual_idx:
            self._save_cache()
            return self._to_frame(texts, norm_keys, results)

        # Pass 2: LLM interpretation (clean German term + CPV division)
        interp = self._llm_interpret(texts, norm_keys, residual_idx)

        # Pass 3: division-scoped fuzzy match
        residual_for_confirm: list[tuple[int, str, list[tuple[str, str, float]]]] = []
        for i in residual_idx:
            clean, div = interp.get(i, ("", ""))
            query = normalize_text(clean) if clean else normalize_text(texts[i])
            if not query:
                r = CPVResult(decision="UNCERTAIN", rationale="empty after interpret", tier="none")
                results[i] = r
                self._remember(norm_keys[i], r)
                continue

            # Accept on token_set_ratio only, within the interpreted division.
            # partial_ratio would reward substring containment; a query that
            # is only a substring of a more specific label goes to confirm.
            scoped = self._scoped_candidates(query, div)
            auto = (self._best_token_set(query, self._div_pos.get(div, []))
                    if div in self._known_divisions else None)
            if (auto and auto[2] * 100 >= self.accept_threshold
                    and not self._is_substring_only(query, auto[1])):
                code, label, score = auto
                r = CPVResult(
                    cpv_code=code, cpv_label=label, confidence=score,
                    decision="AUTO",
                    rationale=f"interpret '{clean}' [div {div}] token-set match={score*100:.0f}",
                    tier="token",
                )
                results[i] = r
                self._remember(norm_keys[i], r)
                continue

            # Shortlist for the confirm tier: division candidates, the
            # division's broad header codes, and a few global matches.
            merged: dict[str, tuple[str, float]] = {}
            for code, label, score in scoped:
                merged[code] = (label, score)
            for code, label, score in self._division_header_candidates(div):
                merged.setdefault(code, (label, score))
            n_global = self.confirm_options if not scoped else 4
            for code, label, score in self._global_candidates(query)[:n_global]:
                if code not in merged or score > merged[code][1]:
                    merged[code] = (label, score)
            candidates = sorted(
                ((c, lab, s) for c, (lab, s) in merged.items()),
                key=lambda t: t[2], reverse=True,
            )[:self.confirm_options]

            if not candidates or candidates[0][2] * 100 < self.min_llm_candidate_score:
                r = CPVResult(decision="UNCERTAIN",
                              rationale=f"no usable candidates for '{clean}'", tier="none")
                results[i] = r
                self._remember(norm_keys[i], r)
                continue

            residual_for_confirm.append((i, clean or texts[i], candidates))

        # Pass 4: LLM confirm — pick the best candidate BY INDEX
        if residual_for_confirm:
            self._llm_confirm_batches(norm_keys, residual_for_confirm, results)

        self._save_cache()
        return self._to_frame(texts, norm_keys, results)

    # -- matching internals -------------------------------------------------

    def _is_uninformative(self, key: str) -> bool:
        return any(p.search(key) for p in self._uninformative_patterns)

    def _is_service(self, key: str) -> bool:
        return any(p.search(key) for p in self._service_patterns)

    def _candidates_from_positions(self, query_norm: str, positions: list[int]
                                   ) -> list[tuple[str, str, float]]:
        """Dual-scorer fuzzy match over a subset of label positions.
        Returns [(code, raw_label, score_0_1)] deduped by code, best first."""
        if not positions:
            return []
        pool = {p: self._lab_norm[p] for p in positions}
        hits1 = process.extract(query_norm, pool, scorer=fuzz.token_set_ratio,
                                limit=self.llm_shortlist_size)
        hits2 = process.extract(query_norm, pool, scorer=fuzz.partial_ratio,
                                limit=self.llm_shortlist_size)
        best: dict[str, tuple[str, float]] = {}   # code -> (raw_label, score)
        for _norm_label, score, pos in hits1 + hits2:
            code = self._lab_code[pos]
            raw = self._lab_raw[pos]
            if code not in best or score > best[code][1]:
                best[code] = (raw, score)
        ranked = sorted(best.items(), key=lambda kv: kv[1][1], reverse=True)
        return [(code, raw, score / 100.0)
                for code, (raw, score) in ranked[:self.llm_shortlist_size]]

    def _scoped_candidates(self, query_norm: str, div: str) -> list[tuple[str, str, float]]:
        if div not in self._known_divisions:
            return []
        return self._candidates_from_positions(query_norm, self._div_pos[div])

    def _global_candidates(self, query_norm: str) -> list[tuple[str, str, float]]:
        return self._candidates_from_positions(query_norm, list(range(len(self._lab_norm))))

    def _best_token_set(self, query_norm: str, positions: list[int]
                        ) -> tuple[str, str, float] | None:
        """Best single candidate by token_set_ratio ONLY (no partial_ratio).
        Powers the AUTO fast-path: token_set_ratio does not reward a bare
        substring the way partial_ratio does, so a generic 'Schuhe' does not
        auto-collapse onto a specific 'Skischuhe'. Returns (code, raw_label,
        score_0_1) or None."""
        if not positions:
            return None
        pool = {p: self._lab_norm[p] for p in positions}
        hit = process.extractOne(query_norm.lower(), pool, scorer=fuzz.token_set_ratio)
        if not hit:
            return None
        _label, score, pos = hit
        return self._lab_code[pos], self._lab_raw[pos], score / 100.0

    @staticmethod
    def _is_substring_only(query_norm: str, label_raw: str) -> bool:
        """True when the query is a PROPER substring of the candidate label —
        i.e. the label is more specific than the item text justifies (generic
        'schuhe' inside specific 'skischuhe'). Such matches must be confirmed
        by the LLM, not auto-accepted, so generic terms reach generic codes."""
        q = normalize_text_lower(query_norm).strip()
        lab = normalize_text_lower(label_raw).strip()
        return bool(q) and q in lab and q != lab

    def _division_header_candidates(self, div: str) -> list[tuple[str, str, float]]:
        """Broad category header codes (…0000, excluding the NN000000 division
        root) of a division, offered to the confirm tier at a modest score so a
        generic term can be assigned a generic code (e.g. 18800000-7
        'Schuhwerk') rather than an over-specific leaf."""
        out: list[tuple[str, str, float]] = []
        for pos in self._div_pos.get(div, []):
            code = self._lab_code[pos]
            digits = code.split("-")[0]
            if digits.endswith("0000") and digits[2:] != "000000":
                out.append((code, self._lab_raw[pos], 0.50))
        return out

    # -- LLM internals ------------------------------------------------------

    def _chat_json(self, prompt: str, schema: dict | None = None) -> str:
        # num_ctx must fit prompt and answer; the Ollama default truncates.
        # The schema forces the {"results": [...]} shape, and think=False
        # disables qwen3 reasoning, which is slow and adds nothing here.
        resp = ollama_chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0, "num_ctx": 8192},
            format=schema if schema is not None else "json",
            think=False,
        )
        llm_usage.record(resp, "cpv_classifier")
        return resp["message"]["content"] if isinstance(resp, dict) else resp.message.content

    def _division_reference(self) -> str:
        lines = [f"  {d} = {self._div_name.get(d, '')}".rstrip()
                 for d in sorted(self._known_divisions)]
        return "\n".join(lines)

    def _llm_interpret(self, texts: list[str], norm_keys: list[str],
                       residual_idx: list[int]) -> dict[int, tuple[str, str]]:
        """Expand cryptic German terms -> (clean German phrase, CPV division).
        Returns {idx: (clean, division)}. Empty dict if ollama unavailable."""
        out: dict[int, tuple[str, str]] = {}
        if not OLLAMA_AVAILABLE:
            print(f"  [CPVClassifier] ollama unavailable; {len(residual_idx)} items skip interpretation")
            return out

        div_ref = self._division_reference()
        total = len(residual_idx)
        print(f"  [CPVClassifier] interpret tier: {total} items in batches of {self.llm_batch_size}")
        for start in range(0, total, self.llm_batch_size):
            batch = residual_idx[start: start + self.llm_batch_size]
            payload = [{"id": i, "text": texts[i]} for i in batch]
            prompt = (
                "You are a procurement classification expert for Austrian "
                "municipal governments. Each item is an abbreviated German "
                "purchase description.\n"
                "For EACH item return:\n"
                "  - \"clean\": the full, unabbreviated German product name "
                "(expand abbreviations; keep it a concrete noun phrase)\n"
                "  - \"division\": the 2-digit CPV division code that best fits "
                "(choose ONLY from the list below; use \"\" if truly none fit)\n\n"
                "CPV divisions:\n" + div_ref + "\n\n"
                "Return a strict JSON object: {\"results\": [{\"id\": N, "
                "\"clean\": \"...\", \"division\": \"NN\"}]}\n\n"
                "Items:\n" + json.dumps(payload, ensure_ascii=False)
            )
            try:
                parsed = json.loads(self._chat_json(prompt, INTERPRET_SCHEMA))
                rows = _extract_answer_list(parsed, ("clean", "division"))
                by_id = {int(r["id"]): r for r in rows if "id" in r}
            except Exception as e:
                print(f"  [CPVClassifier] interpret batch failed: {e}")
                by_id = {}
            for i in batch:
                r = by_id.get(i)
                if not r:
                    continue
                clean = str(r.get("clean", "") or "").strip()
                div = str(r.get("division", "") or "").strip()[:2]
                if div not in self._known_divisions:
                    div = ""
                out[i] = (clean, div)
            print(f"  [CPVClassifier] interpret tier: {min(start + self.llm_batch_size, total)}/{total}")
        return out

    def _llm_confirm_batches(
        self,
        norm_keys: list[str],
        residual: list[tuple[int, str, list[tuple[str, str, float]]]],
        results: list[CPVResult],
    ) -> None:
        if not OLLAMA_AVAILABLE:
            for i, _clean, _cands in residual:
                r = CPVResult(decision="UNCERTAIN", rationale="ollama unavailable", tier="llm")
                results[i] = r
                self._remember(norm_keys[i], r)
            return
        total = len(residual)
        bs = self.confirm_batch_size
        print(f"  [CPVClassifier] confirm tier: {total} items in batches of {bs}")
        for start in range(0, total, bs):
            self._confirm_batch(residual[start: start + bs], norm_keys, results)
            print(f"  [CPVClassifier] confirm tier: {min(start + bs, total)}/{total}")
            self._save_cache()

    def _confirm_batch(
        self,
        batch: list[tuple[int, str, list[tuple[str, str, float]]]],
        norm_keys: list[str],
        results: list[CPVResult],
    ) -> None:
        # The model returns an option number, never a code, so it cannot
        # answer outside the shortlist.
        payload = [{
            "id": i,
            "text": clean,
            "options": [f"{n}. {lab} [{c}]" for n, (c, lab, _s) in enumerate(cands, 1)],
        } for (i, clean, cands) in batch]

        prompt = (
            "You are a procurement classification expert for Austrian municipal "
            "governments. For each German item, choose the option whose product "
            "category genuinely MATCHES the item from its numbered 'options' list.\n"
            "- Return \"choice\": the option NUMBER (1-based) that truly fits.\n"
            "- Return \"choice\": 0 if none of the options is the same kind of "
            "product (do NOT force a guess — 0 is better than a wrong category).\n"
            "- Do NOT output CPV codes; only the option number.\n"
            "- Set \"confidence\" 0.0-1.0 for how sure the match is.\n\n"
            "Return a strict JSON object: {\"results\": [{\"id\": N, "
            "\"choice\": K, \"confidence\": 0.0-1.0}]}\n\n"
            "Items:\n" + json.dumps(payload, ensure_ascii=False)
        )
        try:
            parsed = json.loads(self._chat_json(prompt, CONFIRM_SCHEMA))
            rows = _extract_answer_list(parsed, ("choice", "id"))
            by_id = {int(r["id"]): r for r in rows if "id" in r}
        except Exception as e:
            for i, _clean, _cands in batch:
                r = CPVResult(decision="UNCERTAIN", rationale=f"llm_error: {e}", tier="llm")
                results[i] = r
                self._remember(norm_keys[i], r)
            return

        for i, _clean, cands in batch:
            item = by_id.get(i)
            if not item:
                r = CPVResult(decision="UNCERTAIN", rationale="llm omitted id", tier="llm")
            else:
                try:
                    choice = int(item.get("choice", 0) or 0)
                except (TypeError, ValueError):
                    choice = 0
                confidence = float(item.get("confidence", 0.0) or 0.0)
                if 1 <= choice <= len(cands):
                    code, label, _s = cands[choice - 1]
                    r = CPVResult(cpv_code=code, cpv_label=label, confidence=confidence,
                                  decision="AUTO", rationale=f"llm chose option {choice}",
                                  tier="llm")
                else:
                    r = CPVResult(decision="UNCERTAIN",
                                  rationale="llm found no plausible option", tier="llm")
            results[i] = r
            self._remember(norm_keys[i], r)

    # -- persistence / output ----------------------------------------------

    def _remember(self, key: str, r: CPVResult) -> None:
        self.cache[key] = {
            "cpv_code": r.cpv_code, "cpv_label": r.cpv_label,
            "confidence": r.confidence, "decision": r.decision,
            "rationale": r.rationale, "tier": r.tier,
        }

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2))
        except Exception as e:
            print(f"  [CPVClassifier] cache save failed: {e}")

    def _to_frame(self, texts: list[str], norm_keys: list[str],
                  results: list[CPVResult]) -> pd.DataFrame:
        out_df = pd.DataFrame([{
            "original_text": texts[i],
            "product_norm": normalize_text(texts[i]),
            "normalized_text_lower": norm_keys[i],
            "cpv_code": r.cpv_code,
            "cpv_label": r.cpv_label,
            "cpv_division": r.cpv_code[:2] if r.cpv_code else "",
            "confidence": r.confidence,
            "decision": r.decision,
            "rationale": r.rationale,
            "tier": r.tier,
        } for i, r in enumerate(results)])
        return out_df.drop_duplicates(subset=["product_norm"], keep="first").reset_index(drop=True)
