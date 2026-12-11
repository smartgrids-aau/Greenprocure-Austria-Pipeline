"""Project-wide configuration.

All paths are resolved relative to the project root (the parent of the
GreenProcureAnalyzer package directory) so the project is portable across
machines.

"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def project_root() -> Path:
    """Resolve the project root from this file's location.

    Layout:
        <root>/GreenProcureAnalyzer/config.py   <-- this file
        <root>/dataset-pipeline/
        <root>/Output/
    """
    return Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # Time window for ABC/XYZ analysis
    min_year: int = 2018
    max_year: int = 2022

    # Output language for column headers and labels ("DE" or "EN")
    output_language: str = "DE"

    # CO2 estimation via the ecoinvent bridge (co2/).
    enable_co2: bool = True
    # Path of an ecoinvent cumulative-LCIA xlsx export. The pipeline uses
    # LLMBridge to auto-build the CPV->ecoinvent mapping from it.
    co2_ecoinvent_path: str = "dataset-pipeline/ecoinvent_cumulative_lcia.xlsx"
    # Disk cache for the LLM-built CPV->ecoinvent mapping
    co2_llm_cache_path: str = "Output/.co2_bridge_cache.json"
    # Human-curated CPV->ecoinvent overrides (written by tools/co2_curator.py).
    # Rows here WIN over the auto-built bridge. Schema:
    # cpv_code | lca_proxy_activity | co2_factor | unit | source_method.
    co2_overrides_path: str = "dataset-pipeline/cpv_lca_overrides.xlsx"
    # LLM bridge tuning
    co2_llm_model: str = "qwen3:30b-a3b-instruct-2507-q4_K_M"
    co2_llm_shortlist_size: int = 15
    co2_llm_batch_size: int = 5
    co2_fuzzy_auto_threshold: int = 65
    # Ceiling (kg CO2-eq per EUR) on the spend-based estimate only, about the
    # 99th percentile of mass-based intensity. Mass-based rows are never
    # capped. None disables it.
    co2_spend_intensity_cap: float | None = 5.0

    # Where row weights come from. "estimated": dataset-pipeline/weight_estimates.json
    # plus weight_overrides.xlsx (tools/weight_curator.py), with model cost
    # shares for multi-product lines. "excel": the spreadsheet's own weight
    # column, split equally across segments.
    weight_source: str = "estimated"
    # The model is asked for NET prices; amounts are gross. Model prices are
    # multiplied by this factor when loaded (20 % VAT). Prices observed in the
    # ledger are already on the amounts' basis; reviewed override prices are
    # taken as given, on the gross basis.
    model_price_vat_factor: float = 1.2

    # Top-N items per municipality that each curator presents for review.
    curator_review_top_n: int = 30

    # CPV codebook (the EU CPV 2008 / ver 2013 spreadsheet)
    cpv_codebook_path: str = "dataset-pipeline/cpv_2008_ver_2013.xlsx"
    # Optional seed lookup mapping normalized item text -> CPV code. If
    # present it short-circuits the LLM step for those items.
    cpv_seed_lookup_path: str = "dataset-pipeline/cpv_seed_lookup.xlsx"
    # Disk cache for CPV classifications (persistent across runs)
    cpv_cache_path: str = "Output/.cpv_cache.json"

    # CPV classifier behaviour
    cpv_token_overlap_threshold: int = 88  # rapidfuzz token_set_ratio
    cpv_llm_shortlist_size: int = 20       # candidates per LLM prompt
    cpv_llm_batch_size: int = 25
    cpv_llm_model: str = "qwen3:30b-a3b-instruct-2507-q4_K_M"
    cpv_language_column: str = "DE"

    # Descriptions that name no product. Whole-word, case-insensitive,
    # checked before the cache; a match is treated like a blank description
    # (REJECT, unclassified, no CO2). Exceptions belong in the municipality
    # config's `replace_order`, because canonicalisation runs first.
    uninformative_keywords: list = field(default_factory=lambda: [
        "gratulation",
        "gratulationen",
        "alltagsbetrieb",
        "div. material",
        "stegsanierung",
        "jause",
        "rückzlg",
        "=spray",           # whole text only; "Zink-Spray", "Spray blau" name a product
    ])

    # Service item detection: whole-word case-insensitive matches against the
    # normalised item text. Matching items get decision=SERVICE / tier=service
    # and are excluded from CPV classification and CO2 analysis.
    service_keywords: list = field(default_factory=lambda: [
        "abo", "abonnement",
        "kooperation",
        "einschaltung", "einschaltungen",
        "wiedergabe",
        "filme", "filmen",
        "versicherung",
        "miete", "mietkosten",
        "honorar",
        "beratung", "beratungsleistung",
        "lizenz",
        "schulung", "seminar", "kurs", "fortbildung",
        "gebühr", "gebühren",
    ])

    # Minimum rapidfuzz score (0–100) for the best token-overlap candidate.
    # If the best match scores below this, the item is marked UNCERTAIN
    # without an LLM call (the candidates are too weak to be useful).
    cpv_min_llm_candidate_score: int = 20

    # XYZ period granularity ("M" = month, "Q" = quarter, "Y" = year). Yearly:
    # municipal budgets are planned per year, and monthly spend per category
    # is too lumpy for the fixed spend_cov cut-offs (almost everything is Z).
    xyz_period: str = "Y"

    # XYZ classification method:
    #   "relative_cov"    CoV of spend per period, thresholded at 0.5x/0.8x of
    #                     the dataset's own max CoV
    #   "hybrid"          presence ratio (primary) + transaction-count CoV (secondary)
    #   "presence_ratio"  presence ratio only
    #   "transaction_cov" CoV of transaction count per period only
    #   "spend_cov"       CoV of spend per period, fixed absolute cutoffs
    #                     (X: CoV <= 0.5, Y: CoV <= 1.0; manuscript; default)
    xyz_method: str = "spend_cov"
    # Presence ratio thresholds: fraction of periods in which the item appears.
    # Item present in >= x_threshold → X candidate; < y_threshold → Z.
    # Only used by "hybrid" and "presence_ratio".
    xyz_presence_x_threshold: float = 0.66
    xyz_presence_y_threshold: float = 0.33
    # Fixed absolute CoV thresholds (used by "hybrid", "transaction_cov", and
    # "spend_cov" — NOT by "relative_cov", see xyz_relative_cov_* below).
    xyz_cov_x_threshold: float = 0.5
    xyz_cov_y_threshold: float = 1.0
    # Dataset-relative CoV multipliers for "relative_cov" (manuscript
    # derivation: X <= 0.5x the dataset's max CoV, Z > 0.8x).
    xyz_relative_cov_x: float = 0.5
    xyz_relative_cov_y: float = 0.8

    # Item types. Durability comes from dataset-pipeline/cpv_durability.json.
    # CPV divisions classified as fuels — excluded from the main consumables
    # ABC/XYZ and reported in a separate fuels frame.
    fuel_cpv_divisions: list = field(default_factory=lambda: ["09"])

    # CPV divisions that denote SERVICES (not physical goods). Any item whose
    # CPV code falls in one of these divisions is typed as `service` regardless
    # of how it was classified (seed, cache, or LLM) and is excluded from CO2
    # analysis — a physical mass/spend proxy is meaningless for a service.
    # CPV service divisions:
    #   50 repair/maintenance · 51 installation · 55 hotel/restaurant · 60 transport
    #   63 supporting transport · 64 postal/telecom · 65 public utilities (services)
    #   66 financial/insurance · 71 architecture/engineering · 72 IT · 73 R&D
    #   75 administration · 76 oil/gas industry services · 77 agri/forestry services
    #   79 business · 80 education · 85 health/social · 90 sewage/refuse/cleaning
    #   92 recreation/culture/sport · 98 other community/social/personal
    service_cpv_divisions: list = field(default_factory=lambda: [
        "50", "51", "55", "60", "63", "64", "65", "66", "71", "72", "73",
        "75", "76", "77", "79", "80", "85", "90", "92", "98",
    ])

    # Dataset and output paths (relative to project_root)
    dataset_dir: str = "dataset-pipeline"
    output_dir: str = "Output"

    # Dev/quick-turnaround subsample. When set (> 0), each municipality keeps
    # only the top-N unique item texts by spend for CPV classification; all
    # other items short-circuit to UNCLASSIFIED so the full pipeline still
    # runs end-to-end fast. None / 0 = no subsampling (full run).
    sample_size: int | None = None

    def resolve(self, rel_or_abs: str) -> Path:
        """Resolve a path. Absolute paths are returned as-is; relative
        paths are anchored at project_root()."""
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return project_root() / p


# Global singleton, mutated by run.py from CLI args / env if needed.
CONFIG = Config()
