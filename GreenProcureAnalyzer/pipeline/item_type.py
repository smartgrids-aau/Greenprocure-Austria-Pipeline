"""Assign each transaction an item type, in priority order.

  service       -- decision == 'SERVICE', or CPV division in
                   Config.service_cpv_divisions
  fuel          -- CPV division in Config.fuel_cpv_divisions
  capital_good  -- marked ``capital_good`` in dataset-pipeline/cpv_durability.json
                   (with cpv_durability_overrides.json applied on top)
  consumable    -- any other CPV code, including codes absent from the map
  unclassified  -- no CPV code

Adds an ``item_type`` column. The map is built by tools/durability_curator.py.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..config import Config


def _read_entries(p: Path) -> dict:
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as fh:
        payload = json.load(fh)
    entries = payload.get("entries", payload)
    return {
        str(code).strip(): str(rec.get("durability", "")).strip()
        for code, rec in entries.items()
        if isinstance(rec, dict) and rec.get("durability")
    }


@lru_cache(maxsize=4)
def _load_durability_map(path: str) -> dict:
    """{cpv_code: 'capital_good'|'consumable'}, human overrides applied last.

    The curator rewrites cpv_durability.json and never touches the overrides
    file, so a hand-made decision cannot be undone by a later draft.
    """
    p = Path(path)
    if not p.exists():
        print(f"  [item_type] WARNING durability map not found: {p}")
        print(f"  [item_type] every good will be treated as a consumable; "
              f"run tools/durability_curator.py")
    mapping = _read_entries(p)
    overrides = _read_entries(p.with_name("cpv_durability_overrides.json"))
    if overrides:
        changed = sum(
            1 for c, d in overrides.items() if mapping.get(c) not in (None, d)
        )
        print(f"  [item_type] durability: {len(mapping)} mapped, "
              f"{len(overrides)} human overrides ({changed} overturning the map)")
        mapping.update(overrides)
    return mapping


def classify_item_types(df: pd.DataFrame, cfg: Config, cost_col: str) -> pd.DataFrame:
    """Return df with an added `item_type` column."""
    out = df.copy()

    fuel_divs = set(str(d).zfill(2) for d in cfg.fuel_cpv_divisions)
    service_divs = set(str(d).zfill(2) for d in getattr(cfg, "service_cpv_divisions", []))
    durability = _load_durability_map(
        str(cfg.resolve(cfg.dataset_dir) / "cpv_durability.json")
    )

    cost = pd.to_numeric(out[cost_col], errors="coerce").fillna(0.0)

    def _classify(row: pd.Series, row_cost: float) -> str:
        decision = str(row.get("decision", "") or "").upper()
        if decision == "SERVICE":
            return "service"
        cpv_div = str(row.get("cpv_division", "") or "").strip()[:2]
        # A missing code arrives as NaN; treat NaN, "nan" and "" as unclassified.
        raw_code = row.get("cpv_code", "")
        cpv_code = "" if (raw_code is None or (isinstance(raw_code, float) and pd.isna(raw_code))) else str(raw_code).strip()
        if cpv_code.lower() == "nan":
            cpv_code = ""
        if not cpv_code or cpv_code in ("UNCLASSIFIED", "SERVICE"):
            return "unclassified"
        # A code in a service division is a service whatever its decision.
        if cpv_div in service_divs:
            return "service"
        if cpv_div in fuel_divs:
            return "fuel"
        # Looked up per CPV code, never inferred from invoice value.
        # Unmapped codes fall back to consumable.
        if durability.get(cpv_code) == "capital_good":
            return "capital_good"
        return "consumable"

    out["item_type"] = [
        _classify(row, c) for (_, row), c in zip(out.iterrows(), cost)
    ]
    return out
