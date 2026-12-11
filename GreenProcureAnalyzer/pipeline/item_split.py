"""Split a procurement line that names several products into one row each.

Each named product gets an equal share (1/N) of the line's cost and recorded
weight, so both totals are conserved and every product is classified and given
an emission factor of its own.

Not split:
  1. ``PROTECTED_PHRASES``: category names that contain a separator.
  2. German compound coordination ("Schutz- und ..."): a hanging hyphen before
     "und" marks one product.
  3. ``NON_PRODUCT_SEGMENTS``: retailer names and ledger references. These are
     dropped and receive no share.
Segments that are only numbers, units or descriptors are discarded and do not
count towards N.
"""
from __future__ import annotations

import re

import pandas as pd

# Separators: comma (not a decimal comma), plus, "und", slash, semicolon.
_SEGMENT_SPLIT = re.compile(r",(?!\d)|\+|\bund\b|/|;")

# Category names that contain a separator but denote one product.
PROTECTED_PHRASES: tuple[str, ...] = (
    "gußeisen, schachtabdeckung",
    "gusseisen, schachtabdeckung",
    "ordner, hüllen und hefter",
    "sägekette, sägeblätter",
    "broschüren, flyer",
    "papier und pappe",
    "pflanzen und blumenerde",
    "benzin und diesel",
    "schutz- und sicherheitskleidung",
)

# Segments that name a retailer or a ledger reference, not a product.
NON_PRODUCT_SEGMENTS: frozenset[str] = frozenset({
    # retailers / suppliers
    "jz", "bipa", "libro", "metro", "amazon", "smyths", "multimarkt",
    "orangepower", "ferrocolor", "ecolan", "ottoseal", "simsa", "atz",
    "div.firmen", "div firmen", "diverse firmen", "dm-drog", "dm drog",
    "tedi", "hofer", "spar", "billa", "obi", "hornbach", "lagerhaus",
    # open-ended list markers
    "etc", "usw", "uvm", "u.a", "ua",
    # ledger / accounting references
    "kst", "treibstoff 06", "treibstoff 10", "treibstoff 11",
    "sachaufwand", "proj.arbeit", "projektarbeit",
})

# Segments that are only a quantity or a unit.
_UNIT_ONLY = re.compile(
    r"^(?:\d+[.,]?\d*\s*)?(?:stk|stck|stück|stueck|paar|set|pkg|paket|kg|g|"
    r"l|liter|ml|m|cm|mm|m2|m3|m²|m³|t|bd|band|teil|st)\.?$"
)

# Words that qualify the preceding product rather than naming another.
_DESCRIPTOR_ONLY = frozenset({
    "lose", "gesamt", "diverse", "diverses", "div", "sonstiges", "verschiedene",
    "gebraucht", "neu", "alt", "klein", "groß", "gross", "mittel",
    "rot", "blau", "grün", "gruen", "gelb", "schwarz", "weiß", "weiss", "grau",
    "inkl", "zzgl", "ca", "je", "pro", "stück", "stueck",
})


def _is_noise_segment(seg: str) -> bool:
    """True if `seg` cannot be a product name and must not receive a share."""
    s = seg.strip().lower().strip(".-–—:")
    if len(s) < 3:
        return True
    if s in NON_PRODUCT_SEGMENTS:
        return True
    # A leading vendor token followed by a reference number ("kst 1179").
    if s.split()[0] in NON_PRODUCT_SEGMENTS and len(s.split()) <= 2:
        return True
    if s.replace(",", "").replace(".", "").isdigit():
        return True
    if _UNIT_ONLY.match(s):
        return True
    if s in _DESCRIPTOR_ONLY:
        return True
    # A trailing specification: every token is a descriptor, number or unit.
    tokens = [t for t in re.split(r"[\s,]+", s) if t]
    if tokens and all(
        t in _DESCRIPTOR_ONLY or _UNIT_ONLY.match(t)
        or t.replace(",", "").replace(".", "").isdigit()
        for t in tokens
    ):
        return True
    return False


def _protected_pattern(phrase: str) -> re.Pattern:
    """Whitespace- and case-tolerant matcher for a protected phrase."""
    return re.compile(
        r"\s*".join(re.escape(tok) for tok in phrase.split()),
        re.IGNORECASE,
    )


_PROTECTED_PATTERNS = tuple(
    (n, _protected_pattern(p)) for n, p in enumerate(PROTECTED_PHRASES)
)


def _mask_protected(text: str) -> tuple[str, dict[str, str]]:
    """Replace protected phrases with opaque placeholders before splitting."""
    masked = text
    restore: dict[str, str] = {}
    for n, pattern in _PROTECTED_PATTERNS:
        while True:
            m = pattern.search(masked)
            if not m:
                break
            token = f"\x00P{n}_{len(restore)}\x00"
            restore[token] = m.group(0)
            masked = masked[:m.start()] + token + masked[m.end():]
    return masked, restore


# A hanging hyphen before "und" means the two halves share a head noun.
_COMPOUND_UND = re.compile(r"\S-\s*$")


def split_segments(raw: str) -> list[str]:
    """Return the product segments named in one raw line.

    A line with nothing to split returns a single-element list, so callers can
    treat every line uniformly.
    """
    text = str(raw or "").strip()
    if not text:
        return []

    masked, restore = _mask_protected(text)

    pieces: list[str] = []
    last = 0
    for m in _SEGMENT_SPLIT.finditer(masked):
        before = masked[last:m.start()]
        # Do not split compound coordination.
        if m.group().strip() == "und" and _COMPOUND_UND.search(before):
            continue
        pieces.append(before)
        last = m.end()
    pieces.append(masked[last:])

    out: list[str] = []
    for piece in pieces:
        for token, original in restore.items():
            piece = piece.replace(token, original)
        piece = piece.strip(" .,-–—:;")
        if piece and not _is_noise_segment(piece):
            out.append(piece)

    # If every segment was noise, keep the line whole rather than dropping it —
    # its spend still belongs in the analysis.
    if not out:
        return [text]
    return out


def as_text(value) -> str:
    """NaN-safe str().

    Warning: ``astype(str)`` turns NaN into the string "nan", which is then
    classified as a real product. A missing description must stay blank so
    the row falls out as ``unclassified``.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):  # arrays and other non-scalars
        pass
    return str(value)


def split_multi_item_lines(
    df: pd.DataFrame,
    product_col: str,
    *,
    cost_col: str,
    quantity_col: str | None = None,
    raw_text_col: str = "raw_text",
) -> pd.DataFrame:
    """Explode multi-item lines into one row per named product segment.

    Each emitted row carries ``cost / N`` and ``quantity / N``. Adds
    ``segment_count`` (N) and ``split_parent`` (the original row index).
    ``raw_text_col`` keeps the full original line on every segment.
    """
    if product_col not in df.columns:
        return df

    out = df.copy()
    if raw_text_col not in out.columns:
        out[raw_text_col] = out[product_col].map(as_text)

    segments_per_row = [split_segments(t) for t in out[raw_text_col]]
    counts = [max(len(s), 1) for s in segments_per_row]

    out["segment_count"] = counts
    out["split_parent"] = out.index

    if max(counts) == 1:
        return out

    repeat = pd.Series(counts, index=out.index)
    exploded = out.loc[out.index.repeat(repeat)].copy()

    flat = [seg for segs in segments_per_row for seg in (segs or [""])]
    exploded[product_col] = flat

    divisor = exploded["segment_count"].astype(float)
    exploded[cost_col] = pd.to_numeric(exploded[cost_col], errors="coerce") / divisor
    if quantity_col and quantity_col in exploded.columns:
        exploded[quantity_col] = (
            pd.to_numeric(exploded[quantity_col], errors="coerce") / divisor
        )

    return exploded.reset_index(drop=True)


def split_report(df: pd.DataFrame, product_col: str, raw_text_col: str = "raw_text",
                 limit: int = 15) -> str:
    """Summary of a split: totals plus a sample of split lines."""
    lines = [str(t) for t in df[raw_text_col]] if raw_text_col in df.columns else []
    per_line = [split_segments(t) for t in lines]
    n_split = sum(1 for s in per_line if len(s) > 1)
    n_seg = sum(len(s) for s in per_line)
    parts = [
        f"lines examined : {len(lines)}",
        f"lines split    : {n_split} ({100.0 * n_split / max(len(lines), 1):.1f}%)",
        f"segments out   : {n_seg}",
    ]
    shown = 0
    for raw, segs in zip(lines, per_line):
        if len(segs) > 1 and shown < limit:
            parts.append(f"    {raw[:52]:<52} -> {segs}")
            shown += 1
    return "\n".join(parts)
