"""Load the per-municipality dataset JSON configs.

The single loader for municipality configs. Merges
``dataset-pipeline/replace_map_shared.json`` into each municipality's ``replace`` map,
in that municipality's ``replace_order``.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config
    from .tableConfig import TableRunConfig

SHARED_REPLACE_FILENAME = "replace_map_shared.json"
# Names for the Austrian municipal chart of accounts (VRV): {"post": {code:
# name}, "ansatz": {code: name}}; read by load_table() for `code_labels`.
VRV_LABELS_FILENAME = "vrv_labels.json"
# Personal-data filter for ledger texts: {"surnames": [...], "first_names":
# [...], "text_map": {table: {original: anonymised}}}; read by load_table().
ANONYMISE_FILENAME = "anonymise.json"

_W = r"[A-Za-zÄÖÜäöüßčćšžČĆŠŽ]"   # a letter, including the Slovene ones in names


class Anonymiser:
    """Remove personal data from a ledger text, keep the product words.

    Removes known surnames together with an adjacent first name or initial and
    a preceding title (Hr., Fr., Fam., Dr., Bgm.); a title followed by any
    capitalised name; car number plates; house numbers after street words and
    everything after a house-number sign. Place and street names stay.
    """

    def __init__(self, spec: dict):
        sur = sorted(spec.get("surnames") or [], key=len, reverse=True)
        first = sorted(spec.get("first_names") or [], key=len, reverse=True)
        if sur:
            # Surnames match in any case (some texts are upper case); initials
            # and first names only in their usual case.
            fn = "|".join(map(re.escape, first)) or r"(?!)"
            init = r"(?-i:[A-ZÄÖÜ]\.)"
            name = (rf"(?:(?-i:(?:{fn}))\s+)?(?:{'|'.join(map(re.escape, sur))})"
                    rf"(?:\s*,?\s*(?:(?-i:(?:{fn}))|{init}|(?-i:[A-ZÄÖÜ])(?!{_W})))?")
            title = r"(?:(?:Hr|Fr|Fam|Dr|Bgm|Herr|Frau)\.?\s*)?"
            self._names = re.compile(
                rf"(?<!{_W}){title}(?:{init}\s*)?{name}(?!{_W})", re.I)
        else:
            self._names = None
        self._title = re.compile(rf"(?<!{_W})(?:Hr|Fr|Fam|Dr|Herr|Frau)\.\s*[A-ZÄÖÜ]{_W}+")
        self._plate = re.compile(r"\b[A-Z]{1,2}-\d{1,5}[A-Z]{1,3}\b")
        # A house number after a street word; not a year, not an ordinal.
        self._street_no = re.compile(
            rf"((?:straße|str\.|gasse|weg)\s*)\d{{1,3}}\s*[a-z]?(?![\d.]|{_W})", re.I)
        self._sign = re.compile(
            r"((?:Hausnr\.?\s*-?\s*(?:Tafel|Schild)\w*|Hausnummer\w*))\b.*$", re.I)

    def filter(self, text: str) -> str:
        t = text
        if self._names is not None:
            t = self._names.sub(" ", t)
        t = self._title.sub(" ", t)
        t = self._plate.sub(" ", t)
        t = self._sign.sub(r"\1", t)
        t = self._street_no.sub(r"\1", t)
        if t == text:
            return text
        # tidy what the removals leave behind: separators, dangling
        # prepositions/conjunctions, empty or unclosed brackets
        for _ in range(3):
            t = re.sub(r"\s*[,;/]\s*(?=[,;/)]|$)", "", t)
            t = re.sub(r"(?<=\()\s*[,;/]\s*", "", t)
            t = re.sub(r"\s+(?:f\.|für|bei|an|und|u\.)\s*(?=[,;)]|$)", "", t)
            t = re.sub(r"\(\s*\)", "", t)
            t = re.sub(r"\s*\(\s*$", "", t)
            t = re.sub(r"\(\s+", "(", t)
            t = re.sub(r"\s+\)", ")", t)
            t = re.sub(r"\s+,", ",", t)
            t = re.sub(r"\s+\.(?=\s|$)", "", t)
            t = re.sub(r"\s{2,}", " ", t).strip(" ,;/-")
        return t if t else text


def anonymise_frame(df, table_name: str, columns: list, spec: dict):
    """Apply the exact text map for `table_name`, then the name filter."""
    anon = Anonymiser(spec)
    text_map = (spec.get("text_map") or {}).get(table_name, {})
    for col in columns:
        if col not in df.columns:
            continue
        mask = df[col].notna()
        s = df.loc[mask, col].astype(str)
        s = s.map(lambda x: text_map.get(x, x)).map(anon.filter)
        df.loc[mask, col] = s
    return df


def load_shared_replace_map(dataset_dir: Path) -> dict:
    """Load `dataset-pipeline/replace_map_shared.json` ({column: {canonical: spec}}),
    or {} if it doesn't exist (keeps this optional for other projects reusing
    this pipeline shape without a shared file)."""
    path = dataset_dir / SHARED_REPLACE_FILENAME
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def merge_replace_maps(
    local_replace: dict, shared_replace: dict, replace_order: dict, *, source_name: str
) -> dict:
    """Merge `shared_replace` into a municipality's own `replace` dict, in the
    order given by `replace_order` ({column: [canonical, canonical, ...]}).

    Bucket order decides which rule wins in ``apply_replace_map()``, so the
    merged dict follows ``replace_order``, taking each bucket from local if
    present, else from shared. Buckets not listed in ``replace_order`` are
    appended. A bucket defined differently in both is warned about.
    """
    merged: dict[str, dict] = {}
    columns = set(local_replace) | set(shared_replace) | set(replace_order)
    for column in columns:
        local_buckets = local_replace.get(column, {})
        shared_buckets = shared_replace.get(column, {})
        order = list(replace_order.get(column, []))

        for canonical in list(local_buckets) + list(shared_buckets):
            if canonical not in order:
                order.append(canonical)

        out_col: dict = {}
        seen = set()
        for canonical in order:
            if canonical in seen:
                continue
            seen.add(canonical)
            in_local, in_shared = canonical in local_buckets, canonical in shared_buckets
            if in_local and in_shared and local_buckets[canonical] != shared_buckets[canonical]:
                print(f"  [dataset_config] WARNING: {source_name} column '{column}' "
                      f"bucket '{canonical}' has a local definition that differs "
                      f"from the shared one in {SHARED_REPLACE_FILENAME} — local "
                      f"wins, but this is exactly the drift the shared file exists "
                      f"to prevent. Reconcile it back into the shared file.")
            if in_local:
                out_col[canonical] = local_buckets[canonical]
            elif in_shared:
                out_col[canonical] = shared_buckets[canonical]
        merged[column] = out_col
    return merged


def load_table(table_path: Path, json_data: dict) -> "pd.DataFrame":
    """Read a municipality's ledger export as the pipeline sees it.

    Two config-driven steps, so the municipalities' exports are used unchanged:

    * ``drop_rows_missing``: rows empty in any of these columns are not
      bookings (Municipality B's export interleaves daily subtotals and a grand
      total that carry no account) and are dropped.
    * If the configured year column is absent, it is derived from the date
      column.
    """
    import pandas as pd

    df = pd.read_excel(table_path)
    drop = [c for c in (json_data.get("drop_rows_missing") or []) if c in df.columns]
    if drop:
        present = df[drop].notna() & df[drop].astype(str).apply(lambda s: s.str.strip() != "")
        keep = present.all(axis=1)
        print(f"  [load] {Path(table_path).stem}: dropped {int((~keep).sum())} rows "
              f"empty in {drop} (subtotals, not bookings)")
        df = df.loc[keep].reset_index(drop=True)
    cols = json_data.get("columns", {})
    year_col, date_col = cols.get("Year"), cols.get("Date")
    if year_col and year_col not in df.columns and date_col in df.columns:
        df[year_col] = pd.to_datetime(df[date_col], errors="coerce").dt.year

    # Personal data: drop columns that name people (suppliers), and remove
    # names, number plates and house numbers from the text columns.
    anon_cfg = json_data.get("anonymise") or {}
    if anon_cfg:
        df = df.drop(columns=[c for c in anon_cfg.get("drop_columns") or [] if c in df.columns])
        with open(Path(table_path).parent / ANONYMISE_FILENAME, encoding="utf-8") as fh:
            spec = json.load(fh)
        text_cols = anon_cfg.get("columns") or [cols.get("Products")]
        df = anonymise_frame(df, Path(table_path).stem, text_cols, spec)

    # Gross amounts throughout. Where the ledger books deductible input VAT
    # separately (tax code -> statutory rate), the booked amount is net and is
    # grossed up; all other amounts are gross as booked.
    gross = json_data.get("gross_up") or {}
    cost_col, code_col = cols.get("Cost"), gross.get("tax_code_column")
    if cost_col in df.columns and code_col in df.columns:
        rates = {str(k): float(v) for k, v in (gross.get("rates") or {}).items()}
        factor = 1.0 + df[code_col].astype(str).str.strip().map(rates).fillna(0.0)
        df["amount_as_booked"] = df[cost_col]
        df[cost_col] = pd.to_numeric(df[cost_col], errors="coerce") * factor
        print(f"  [load] {Path(table_path).stem}: grossed up {int((factor > 1).sum())} "
              f"net rows by tax code {sorted(rates)}")

    # Label columns from account/budget-area codes, so every municipality
    # gives the model the same booking context as names, not bare numbers.
    labels = json_data.get("code_labels") or {}
    if labels:
        with open(Path(table_path).parent / VRV_LABELS_FILENAME, encoding="utf-8") as fh:
            lookup = json.load(fh)
        for code_col, spec in labels.items():
            if code_col not in df.columns:
                continue
            names = {int(k): v for k, v in lookup[spec["lookup"]].items() if v}
            codes = pd.to_numeric(df[code_col], errors="coerce").astype("Int64")
            df[spec["as"]] = codes.map(lambda c: names.get(int(c)) if pd.notna(c) else None)
    return df


def iter_municipality_json_files(dataset_dir: Path) -> list[Path]:
    """All per-municipality config JSONs in `dataset_dir`, excluding the
    shared replace-map and VRV label files."""
    return sorted(
        p for p in dataset_dir.iterdir()
        if p.suffix == ".json"
        and p.name not in (SHARED_REPLACE_FILENAME, VRV_LABELS_FILENAME, ANONYMISE_FILENAME)
    )


def load_municipality_config(json_file: Path, shared_replace: dict) -> dict:
    """Load one municipality's JSON config with the shared replace map
    merged into its `replace` key, honouring that municipality's own bucket
    order (`replace_order` in its JSON — see `merge_replace_maps`)."""
    with json_file.open(encoding="utf-8") as fh:
        parsed = json.load(fh)
    if shared_replace:
        parsed["replace"] = merge_replace_maps(
            parsed.get("replace") or {},
            shared_replace,
            parsed.get("replace_order") or {},
            source_name=json_file.name,
        )
    return parsed


def load_run_configs(cfg: "Config") -> list["TableRunConfig"]:
    """Discover every municipality config under `cfg.dataset_dir` and build
    the `TableRunConfig` list the pipeline runs over — the single loader
    behind both `run.py` and `tools/co2_curator.py`."""
    from .tableConfig import TableRunConfig  # local import: avoid import cycle at module load

    dataset_dir = cfg.resolve(cfg.dataset_dir)
    output_root = cfg.resolve(cfg.output_dir)
    shared_replace = load_shared_replace_map(dataset_dir)

    run_configs: list[TableRunConfig] = []
    for jf in iter_municipality_json_files(dataset_dir):
        parsed = load_municipality_config(jf, shared_replace)
        table = parsed.get("table")
        if not table:
            print(f"[dataset_config] {jf.name}: no 'table' field; skipping")
            continue
        table_path = dataset_dir / table
        suffix = f"_{cfg.min_year}_{cfg.max_year}"
        out_dir = output_root / (Path(table).stem + suffix)
        run_configs.append(TableRunConfig(
            json_file_name=jf.name,
            json_data=parsed,
            table_file_path=table_path,
            out_dir=out_dir,
        ))
    return run_configs
