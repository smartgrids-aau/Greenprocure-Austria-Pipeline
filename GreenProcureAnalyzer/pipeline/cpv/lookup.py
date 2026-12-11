"""Optional seed lookup table mapping pre-normalized item text -> CPV code.

The seed lookup short-circuits the rest of the cascade for items that
domain experts have already mapped. Format (xlsx or csv):

    normalized_text | cpv_code | cpv_label_de | source | match

``match`` (optional, default "exact"):
  * "exact" — the whole normalized item text must equal ``normalized_text``.
  * "token" — ``normalized_text`` is a single word that matches whenever it
    appears as a standalone token of the item text (not inside a compound).

The pipeline uses normalize_text_lower() on the keys at load time so the seed
file can be authored in human-readable form.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..normalize import normalize_text_lower

_TOKEN_RE = re.compile(r"[0-9a-zäöüß]+")


def seed_tokens(norm_key: str) -> list[str]:
    """Standalone tokens (runs of letters and digits) of a normalised text."""
    return _TOKEN_RE.findall(norm_key or "")


@dataclass
class SeedLookup:
    """Tier-1 curated term -> CPV lookup. ``exact`` matches the whole normalized
    text; ``token`` matches on a single standalone head-word token."""

    exact: dict[str, str] = field(default_factory=dict)
    token: dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.exact) + len(self.token)

    def __bool__(self) -> bool:
        return bool(self.exact or self.token)

    def __contains__(self, norm_key: str) -> bool:
        return self.match(norm_key) is not None

    def match(self, norm_key: str) -> tuple[str, str] | None:
        """Return (cpv_code, note) or None. A full-string exact match wins;
        otherwise the first standalone token that is a registered token-seed."""
        code = self.exact.get(norm_key)
        if code:
            return code, "seed lookup"
        if self.token:
            for tok in seed_tokens(norm_key):
                code = self.token.get(tok)
                if code:
                    return code, f"seed token '{tok}'"
        return None


def load_seed_lookup(path: str | Path) -> SeedLookup:
    """Load the seed lookup. Returns an empty SeedLookup if the file doesn't
    exist. Keys are lowercase-normalized; rows with match=='token' register a
    single-token head-word seed, everything else an exact full-string seed."""
    p = Path(path)
    if not p.exists():
        return SeedLookup()

    if p.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(p)
    else:
        df = pd.read_csv(p)

    df.columns = [str(c).strip().lower() for c in df.columns]
    if "normalized_text" not in df.columns or "cpv_code" not in df.columns:
        print(f"  [cpv.seed_lookup] {p} missing required columns; ignoring")
        return SeedLookup()

    has_match = "match" in df.columns
    exact: dict[str, str] = {}
    token: dict[str, str] = {}
    for _, row in df.iterrows():
        text = str(row.get("normalized_text", "") or "").strip()
        code = str(row.get("cpv_code", "") or "").strip()
        if not (text and code):
            continue
        kind = (str(row.get("match", "") or "").strip().lower()
                if has_match else "") or "exact"
        if kind == "token":
            toks = seed_tokens(normalize_text_lower(text))
            if toks:
                token[toks[0]] = code  # a token-seed key is a single head word
        else:
            exact[normalize_text_lower(text)] = code
    return SeedLookup(exact=exact, token=token)
