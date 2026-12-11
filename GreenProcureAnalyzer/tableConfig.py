"""Per-table runtime state: config plus a ``frames`` dict keyed by
pipeline.frame_keys.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class TableRunConfig:
    json_file_name: str
    json_data: dict
    table_file_path: Path
    out_dir: Path

    # All intermediate and final frames keyed by stage name. See
    # pipeline/frame_keys.py for the canonical keys.
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def table_name(self) -> str:
        return Path(self.table_file_path).stem  # e.g. "MunicipalityA"

    @property
    def municipality_label(self) -> str:
        if "MunicipalityA" in self.table_name:
            return "MunA"
        if "MunicipalityB" in self.table_name:
            return "MunB"
        return self.table_name

    # -- Convenience accessors into json_data -------------------------------

    @property
    def product_col(self) -> str:
        return self.json_data["columns"]["Products"]

    @property
    def cost_col(self) -> str:
        return self.json_data["columns"]["Cost"]

    @property
    def date_col(self) -> str:
        return self.json_data["columns"]["Date"]

    @property
    def quantity_col(self) -> str | None:
        """Optional raw column holding physical quantity in grams.
        Returns None when the dataset has no quantity column configured."""
        return self.json_data.get("columns", {}).get("Quantity")

    @property
    def year_col(self) -> str:
        return self.json_data["columns"]["Year"]

    @property
    def date_format(self) -> str:
        return self.json_data.get("dateformat", "%Y-%m-%d")

    def is_valid(self) -> tuple[bool, str]:
        if not self.json_file_name:
            return False, "No JSON file name"
        if not str(self.table_file_path).endswith(".xlsx"):
            return False, f"Table file does not end with .xlsx: {self.table_file_path}"
        if not Path(self.table_file_path).exists():
            return False, f"Table file does not exist: {self.table_file_path}"
        return True, ""
