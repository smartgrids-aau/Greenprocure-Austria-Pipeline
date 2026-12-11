"""GreenProcureAnalyzer orchestrator.

Pipeline order, per municipality:

    load -> time_filter -> item_split -> normalize + replace_terms
         -> classify_cpv -> classify_item_type -> quantity_guard
         -> aggregate: consumables | capital_goods | fuels
         -> attach CO2 (consumables and capital goods, separate tracks)
         -> ABC by spend and by CO2, XYZ (Config.xyz_method)
         -> export tables and plots
"""
from __future__ import annotations

import pandas as pd

from .config import Config
from .dataset_config import load_table
from .tableConfig import TableRunConfig
from .pipeline import frame_keys as K
from .pipeline.normalize import normalize_text
from .pipeline.replace_terms import apply_replace_map, add_norm_column
from .pipeline.time_filter import filter_time
from .pipeline.cpv import CPVClassifier
from .pipeline.item_type import classify_item_types
from .pipeline.item_split import as_text, split_multi_item_lines
from .pipeline.aggregate import build_procurement_items
from .pipeline.quantity_guard import flag_ambiguous_quantity
from .pipeline.weights import apply_weights
from .pipeline.abc import abc_by_value, abc_by_co2
from .pipeline.xyz import xyz_analysis
from .export.tables import export_all as export_tables
from .export.plots import plot_all


def analyze(run_configs: list[TableRunConfig], cfg: Config) -> None:
    valid: list[TableRunConfig] = []
    for rc in run_configs:
        ok, why = rc.is_valid()
        if not ok:
            print(f"[skip] {rc.json_file_name}: {why}")
            continue
        valid.append(rc)

    if not valid:
        print("[analyze] no valid configs to run")
        return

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
        uninformative_keywords=cfg.uninformative_keywords,
        min_llm_candidate_score=cfg.cpv_min_llm_candidate_score,
    )

    co2_bridge = None
    if cfg.enable_co2:
        ecoinvent_path = cfg.resolve(cfg.co2_ecoinvent_path)
        if ecoinvent_path.exists():
            print("[analyze] CO2 enabled — ecoinvent bridge will build after CPV classification")
        else:
            print(f"[analyze] CO2 enabled but {ecoinvent_path} not found — disabling CO2 for this run")
            cfg = _disable_co2(cfg)

    for rc in valid:
        co2_bridge = _analyze_one(rc, cfg, classifier, co2_bridge)


def _disable_co2(cfg: Config) -> Config:
    import copy
    c = copy.copy(cfg)
    c.enable_co2 = False
    return c


def build_items_for_municipality(rc: TableRunConfig, cfg: Config,
                                 classifier: CPVClassifier) -> dict | None:
    """CO2-free, export-free core shared by the analysis pipeline and
    tools/co2_curator.py: load -> time-filter -> normalize/replace -> CPV
    classify -> item-type split -> aggregate into procurement-item frames.

    Populates rc.frames for the intermediate stages and returns a results dict
    (n_raw, n_time_filtered, with_cpv, classifications, items_all, consumables,
    capital, fuels), or None if the dataset is unusable (missing product col).
    """
    print(f"\n=== {rc.table_name} ===")

    # 1. Load
    raw = load_table(rc.table_file_path, rc.json_data)
    n_raw = len(raw)
    print(f"  [load] {n_raw} transactions, {len(raw.columns)} columns")
    rc.frames[K.RAW] = raw

    # 2. Time filter
    time_filtered = filter_time(rc, raw, cfg)
    n_time_filtered = len(time_filtered)
    rc.frames[K.TIME_FILTERED] = time_filtered

    # 3. Normalize + replace terms; preserve raw text before any changes
    prod_col = rc.product_col
    if prod_col not in time_filtered.columns:
        print(f"  [error] product column '{prod_col}' missing; aborting")
        return None
    df = time_filtered.copy()
    # NaN-safe (see item_split.as_text).
    df["raw_text"] = df[prod_col].map(as_text)

    # 3b. Split multi-product lines. Must run before normalize/replace,
    # which collapse a whole line onto one category.
    n_before = len(df)
    total_cost_before = pd.to_numeric(df[rc.cost_col], errors="coerce").sum()
    df = split_multi_item_lines(
        df, prod_col,
        cost_col=rc.cost_col,
        quantity_col=rc.quantity_col,
        raw_text_col="raw_text",
    )
    total_cost_after = pd.to_numeric(df[rc.cost_col], errors="coerce").sum()
    n_multi = int((df["segment_count"] > 1).sum())
    print(f"  [item-split] {n_before} lines -> {len(df)} rows "
          f"({n_multi} from multi-item lines)")
    # Splitting must conserve spend.
    if total_cost_before and abs(total_cost_after - total_cost_before) > 0.01:
        print(f"  [item-split] ERROR spend not conserved: "
              f"{total_cost_before:,.2f} -> {total_cost_after:,.2f}")

    # 3c. Estimated weights and cost shares (tools/weight_curator.py).
    if cfg.weight_source == "estimated":
        if not rc.quantity_col:
            print("  [weights] no Quantity column configured; estimated weights skipped")
        else:
            df = apply_weights(df, cfg.resolve(cfg.dataset_dir), product_col=prod_col,
                               cost_col=rc.cost_col, quantity_col=rc.quantity_col)
            total_cost_w = pd.to_numeric(df[rc.cost_col], errors="coerce").sum()
            if total_cost_before and abs(total_cost_w - total_cost_before) > 0.01:
                print(f"  [weights] ERROR spend not conserved by cost shares: "
                      f"{total_cost_before:,.2f} -> {total_cost_w:,.2f}")
            print("  [weights] " + ", ".join(
                f"{m}={n}" for m, n in df["weight_method"].value_counts().items())
                + f"; shares: " + ", ".join(
                f"{s}={n}" for s, n in df.loc[df["segment_count"] > 1, "share_source"]
                .value_counts().items()))

    df[prod_col] = df[prod_col].map(normalize_text)
    df = apply_replace_map(df, rc.json_data.get("replace") or {})
    df = add_norm_column(df, prod_col, out_col="product_norm")
    rc.frames[K.NORMALIZED] = df

    # 4. CPV classification on unique normalized texts
    unique_texts = (
        df[[prod_col, "product_norm"]]
        .drop_duplicates(subset=["product_norm"])
        .rename(columns={prod_col: "original_text_first_seen"})
    )
    unique_texts = unique_texts[unique_texts["product_norm"].ne("")]
    n_unique = len(unique_texts)

    # Dev subsample: classify only the top-N terms by spend.
    if cfg.sample_size and n_unique > cfg.sample_size:
        spend = (
            pd.to_numeric(df[rc.cost_col], errors="coerce")
            .groupby(df["product_norm"]).sum()
            .sort_values(ascending=False)
        )
        keep = set(spend.head(cfg.sample_size).index)
        unique_texts = unique_texts[unique_texts["product_norm"].isin(keep)]
        print(f"  [cpv] DEV subsample: classifying top {len(unique_texts)} of "
              f"{n_unique} terms by spend; remainder -> UNCLASSIFIED")
        n_unique = len(unique_texts)

    print(f"  [cpv] classifying {n_unique} unique normalized texts")

    if not unique_texts.empty:
        classifications = classifier.classify_many(
            unique_texts["original_text_first_seen"].astype(str).tolist()
        )
        with_cpv = df.merge(
            classifications[["product_norm", "cpv_code", "cpv_label", "cpv_division",
                             "confidence", "decision", "tier", "rationale"]],
            how="left", on="product_norm",
        )
    else:
        with_cpv = df.assign(cpv_code="", cpv_label="", cpv_division="",
                             confidence=0.0, decision="REJECT", tier="none", rationale="")
        classifications = pd.DataFrame()

    # 5. Item-type classification (fuel / capital_good / consumable / service / unclassified)
    with_cpv = classify_item_types(with_cpv, cfg, cost_col=rc.cost_col)

    # 5b. Quantity guard: null the recorded weight of flagged rows so they
    # fall back to the spend-based estimate. Only for spreadsheet weights;
    # estimated weights are per segment already.
    if cfg.weight_source == "excel" and rc.quantity_col and rc.quantity_col in with_cpv.columns:
        # Same-material companions of a product term; see quantity_guard.
        compatible_terms = {
            "Schrauben": {"Mutter", "Muttern", "Scheibe", "Scheiben",
                          "U-Scheibe", "U-Scheiben", "Dübel", "Niete",
                          "Nieten", "Bolzen"},
        }
        ambiguous = flag_ambiguous_quantity(
            with_cpv, qty_col=rc.quantity_col, compatible_terms=compatible_terms,
        )
        # quantity_recorded_g keeps the pre-guard weight.
        with_cpv["quantity_recorded_g"] = pd.to_numeric(
            with_cpv[rc.quantity_col], errors="coerce")
        n_flagged = int(ambiguous.sum())
        if n_flagged:
            print(f"  [quantity-guard] {n_flagged} rows have a multi-item raw_text "
                  f"whose leading item doesn't match the classified product; "
                  f"excluding their recorded quantity from mass-based CO2 "
                  f"estimation (falls back to spend-based)")
            with_cpv.loc[ambiguous, rc.quantity_col] = None

    rc.frames[K.WITH_CPV] = with_cpv
    _print_item_type_summary(with_cpv, cfg, rc.cost_col)

    # 6. Build procurement_items frames per item type
    agg_kwargs = dict(
        cost_col=rc.cost_col,
        date_col=rc.date_col,
        date_format=rc.date_format,
        period=cfg.xyz_period,
        municipality=rc.municipality_label,
        raw_text_col="raw_text",
        quantity_col=rc.quantity_col or "",
    )

    df_consumables  = with_cpv[with_cpv["item_type"] == "consumable"]
    df_capital      = with_cpv[with_cpv["item_type"] == "capital_good"]
    df_fuels        = with_cpv[with_cpv["item_type"] == "fuel"]

    items_consumables = build_procurement_items(df_consumables, **agg_kwargs)
    items_capital     = build_procurement_items(df_capital,     **agg_kwargs)
    items_fuels       = build_procurement_items(df_fuels,       **agg_kwargs)

    # Full frame (all types) kept for reference / metrics
    items_all = build_procurement_items(with_cpv, **agg_kwargs)
    rc.frames[K.PROCUREMENT_ITEMS] = items_all
    rc.frames[K.CONSUMABLES]   = items_consumables
    rc.frames[K.CAPITAL_GOODS] = items_capital
    rc.frames[K.FUELS]         = items_fuels
    print(f"  [aggregate] consumables={len(items_consumables)}, "
          f"capital={len(items_capital)}, fuels={len(items_fuels)} (CPV×period rows)")

    return {
        "n_raw": n_raw, "n_time_filtered": n_time_filtered,
        "with_cpv": with_cpv, "classifications": classifications,
        "items_all": items_all, "consumables": items_consumables,
        "capital": items_capital, "fuels": items_fuels,
    }


def _analyze_one(
    rc: TableRunConfig,
    cfg: Config,
    classifier: CPVClassifier,
    co2_bridge,
) -> object:
    res = build_items_for_municipality(rc, cfg, classifier)
    if res is None:
        return co2_bridge
    n_raw = res["n_raw"]
    n_time_filtered = res["n_time_filtered"]
    with_cpv = res["with_cpv"]
    classifications = res["classifications"]
    items_all = res["items_all"]
    items_consumables = res["consumables"]
    items_capital = res["capital"]
    items_fuels = res["fuels"]

    # 7. CO2 attachment — consumables and capital goods on SEPARATE tracks.
    #    Fuels and services are excluded from CO2 by design.
    if cfg.enable_co2:
        from .co2.bridge import attach_co2_factors
        # Build/extend the bridge to cover both tracks' CPV codes.
        co2_bridge = _ensure_co2_bridge([items_consumables, items_capital], cfg, co2_bridge)
        cap = getattr(cfg, "co2_spend_intensity_cap", None)
        items_consumables = attach_co2_factors(items_consumables, co2_bridge, cap)
        items_capital     = attach_co2_factors(items_capital, co2_bridge, cap)
        rc.frames[K.CONSUMABLES]   = items_consumables
        rc.frames[K.CAPITAL_GOODS] = items_capital
        n_con = int(items_consumables["co2_estimate"].notna().sum())
        n_cap = int(items_capital["co2_estimate"].notna().sum())
        print(f"  [co2] estimates: consumables={n_con}/{len(items_consumables)}, "
              f"capital_goods={n_cap}/{len(items_capital)}")

    # 8. ABC — spend-based on consumables
    items_for_abc = items_consumables[
        ~items_consumables["cpv_code"].isin(["UNCLASSIFIED", "SERVICE"])
    ]
    abc = abc_by_value(items_for_abc)
    rc.frames[K.ABC] = abc
    print(f"  [abc-spend] {len(abc)} codes "
          f"({(abc['ABC']=='A').sum()} A, {(abc['ABC']=='B').sum()} B, {(abc['ABC']=='C').sum()} C)")

    # 9. ABC — CO2-based (only if estimates available)
    if cfg.enable_co2 and "co2_estimate" in items_consumables.columns:
        abc_co2 = abc_by_co2(items_for_abc)
        rc.frames[K.ABC_CO2] = abc_co2
        n_a = (abc_co2["ABC_CO2"] == "A").sum() if not abc_co2.empty else 0
        cov = abc_co2["co2_coverage_eur_pct"].iloc[0] if not abc_co2.empty else 0
        print(f"  [abc-co2]   {len(abc_co2)} codes with estimates "
              f"({n_a} A) — {cov:.0f}% of consumables spend covered")

    # 9b. ABC — CO2-based for CAPITAL GOODS (separate track)
    if cfg.enable_co2 and "co2_estimate" in items_capital.columns:
        capital_for_abc = items_capital[
            ~items_capital["cpv_code"].isin(["UNCLASSIFIED", "SERVICE"])
        ]
        abc_co2_cap = abc_by_co2(capital_for_abc)
        rc.frames[K.ABC_CO2_CAPITAL] = abc_co2_cap
        n_a = (abc_co2_cap["ABC_CO2"] == "A").sum() if not abc_co2_cap.empty else 0
        cov = abc_co2_cap["co2_coverage_eur_pct"].iloc[0] if not abc_co2_cap.empty else 0
        print(f"  [abc-co2]   capital: {len(abc_co2_cap)} codes with estimates "
              f"({n_a} A) — {cov:.0f}% of capital-goods spend covered")

    # 10. XYZ on consumables
    xyz = xyz_analysis(
        items_for_abc,
        method=cfg.xyz_method,
        presence_x=cfg.xyz_presence_x_threshold,
        presence_y=cfg.xyz_presence_y_threshold,
        cov_x=cfg.xyz_cov_x_threshold,
        cov_y=cfg.xyz_cov_y_threshold,
        relative_cov_x=cfg.xyz_relative_cov_x,
        relative_cov_y=cfg.xyz_relative_cov_y,
    )
    rc.frames[K.XYZ] = xyz
    print(f"  [xyz] {len(xyz)} codes "
          f"({(xyz['XYZ']=='X').sum()} X, {(xyz['XYZ']=='Y').sum()} Y, {(xyz['XYZ']=='Z').sum()} Z)")

    # 11. ABC×XYZ join (spend-based ABC + XYZ)
    xyz_cols = ["cpv_code", "n_periods", "n_periods_active", "presence_ratio",
                "mean_txn_count", "cov_txn_count", "mean_value", "cov_value", "XYZ"]
    abc_xyz = abc.merge(xyz[[c for c in xyz_cols if c in xyz.columns]],
                        on="cpv_code", how="left")
    rc.frames[K.ABC_XYZ] = abc_xyz

    # 12. Metrics
    rc.frames[K.METRICS] = _build_metrics(
        rc=rc, n_raw=n_raw, n_time_filtered=n_time_filtered,
        with_cpv=with_cpv, classifications=classifications,
        items_all=items_all, items_consumables=items_consumables,
        items_capital=items_capital, items_fuels=items_fuels,
        items_for_abc=items_for_abc, abc=abc,
        cost_col=rc.cost_col,
    )

    # 13. Export
    export_tables(rc, cfg)
    plot_all(rc, cfg)

    return co2_bridge


def _ensure_co2_bridge(item_frames: list[pd.DataFrame], cfg: Config, co2_bridge):
    """Build (or incrementally extend) the CPV->ecoinvent bridge so it covers
    every CPV code present across the given item frames (e.g. consumables and
    capital goods). Codes already mapped in `co2_bridge` are skipped; only new
    codes are resolved. The ecoinvent loader and LLM bridge are disk-cached,
    so extending across municipalities/tracks is cheap. Returns the merged
    bridge DataFrame.
    """
    from .co2.bridge import build_bridge_from_ecoinvent
    from .pipeline.cpv.codebook import load_codebook

    frames = [f for f in item_frames if f is not None and not f.empty]
    if not frames:
        return co2_bridge

    allitems = pd.concat(frames, ignore_index=True)
    codes_with_labels = (
        allitems[~allitems["cpv_code"].isin(["UNCLASSIFIED", "SERVICE"])]
        [["cpv_code", "cpv_label"]].drop_duplicates()
    )
    tuples = list(zip(codes_with_labels["cpv_code"], codes_with_labels["cpv_label"]))

    # Only resolve codes not already in the bridge.
    if co2_bridge is not None and not co2_bridge.empty:
        known = set(co2_bridge["cpv_code"].astype(str).str.strip())
        tuples = [t for t in tuples if str(t[0]).strip() not in known]
    if not tuples:
        return co2_bridge

    # Load EN labels for better fuzzy matching against ecoinvent English text
    try:
        cb_en = load_codebook(cfg.resolve(cfg.cpv_codebook_path), "EN")
        en_labels = dict(zip(cb_en["cpv_code"], cb_en["cpv_label_en"]))
    except Exception:
        en_labels = {}

    print(f"  [co2] building ecoinvent bridge for {len(tuples)} CPV codes "
          f"(consumables + capital goods)")
    overrides_path = cfg.resolve(cfg.co2_overrides_path)
    new_bridge = build_bridge_from_ecoinvent(
        cfg.resolve(cfg.co2_ecoinvent_path),
        tuples,
        cache_path=cfg.resolve(cfg.co2_llm_cache_path),
        manual_overrides_path=overrides_path if overrides_path.exists() else None,
        llm_model=cfg.co2_llm_model,
        shortlist_size=cfg.co2_llm_shortlist_size,
        llm_batch_size=cfg.co2_llm_batch_size,
        fuzzy_auto_threshold=cfg.co2_fuzzy_auto_threshold,
        en_labels=en_labels,
    )

    if co2_bridge is None or co2_bridge.empty:
        merged = new_bridge
    else:
        merged = (
            pd.concat([co2_bridge, new_bridge], ignore_index=True)
            .drop_duplicates(subset=["cpv_code"], keep="first")
        )
    n_mapped = int(merged["co2_factor"].notna().sum())
    print(f"  [co2] bridge now covers {len(merged)} CPV codes ({n_mapped} mapped)")
    return merged


def _print_item_type_summary(with_cpv: pd.DataFrame, cfg=None, cost_col: str = "") -> None:
    counts = with_cpv["item_type"].value_counts()
    parts = ", ".join(f"{k}={v}" for k, v in counts.items())
    print(f"  [item_type] {parts}")

    # Report codes missing from the durability map, by spend.
    if cfg is None or not cost_col:
        return
    from .pipeline.item_type import _load_durability_map
    durability = _load_durability_map(
        str(cfg.resolve(cfg.dataset_dir) / "cpv_durability.json")
    )
    if not durability:
        return
    goods = with_cpv[with_cpv["item_type"].isin(["consumable", "capital_good"])]
    code = goods["cpv_code"].astype(str).str.strip()
    unmapped = goods[~code.isin(durability.keys())]
    if unmapped.empty:
        print("  [item_type] durability map covers every classified good")
        return
    spend = pd.to_numeric(unmapped[cost_col], errors="coerce").fillna(0.0)
    total = pd.to_numeric(goods[cost_col], errors="coerce").fillna(0.0).sum()
    share = 100.0 * spend.sum() / total if total else 0.0
    n_codes = unmapped["cpv_code"].nunique()
    print(f"  [item_type] {n_codes} CPV codes not in the durability map "
          f"-> treated as consumable ({share:.1f}% of goods spend)")
    top = (
        unmapped.assign(_s=spend)
        .groupby(["cpv_code", "cpv_label"], dropna=False)["_s"].sum()
        .sort_values(ascending=False).head(5)
    )
    for (c, lab), s in top.items():
        print(f"                {c}  EUR {s:>10,.0f}  {lab}")


def _build_metrics(
    rc, n_raw, n_time_filtered, with_cpv, classifications,
    items_all, items_consumables, items_capital, items_fuels,
    items_for_abc, abc, cost_col,
) -> pd.DataFrame:
    dropped_time = n_raw - n_time_filtered
    n_negative_cost = int(
        (pd.to_numeric(with_cpv[cost_col], errors="coerce").fillna(0) <= 0).sum()
    )

    tier_counts: dict[str, int] = {}
    decision_counts: dict[str, int] = {}
    if not classifications.empty:
        for t, cnt in classifications["tier"].value_counts().items():
            tier_counts[str(t)] = int(cnt)
        for d, cnt in classifications["decision"].value_counts().items():
            decision_counts[str(d)] = int(cnt)

    type_counts = with_cpv["item_type"].value_counts().to_dict() if "item_type" in with_cpv.columns else {}

    co2_rows = 0
    if "co2_estimate" in items_consumables.columns:
        co2_rows = int(items_consumables["co2_estimate"].notna().sum())
    co2_rows_capital = 0
    if "co2_estimate" in items_capital.columns:
        co2_rows_capital = int(items_capital["co2_estimate"].notna().sum())

    abc_frame = rc.frames.get(K.ABC, pd.DataFrame())

    rows = [
        ("municipality",              rc.municipality_label, ""),
        ("raw_rows_loaded",           n_raw,               "rows from source Excel"),
        ("rows_after_time_filter",    n_time_filtered,     "rows within configured year range"),
        ("rows_dropped_time_filter",  dropped_time,        "outside min_year / max_year"),
        ("rows_dropped_negative_cost",n_negative_cost,     "zero or negative cost (refunds/corrections)"),
        ("unique_texts_classified",
         sum(tier_counts.get(t, 0) for t in ("lookup","token","llm","cache","service","none")),
         "unique normalised texts submitted to classifier"),
        ("classified_tier_lookup",    tier_counts.get("lookup", 0),  "seed lookup"),
        ("classified_tier_token",     tier_counts.get("token",  0),  "token-overlap auto-accept"),
        ("classified_tier_llm",
         decision_counts.get("AUTO", 0) - tier_counts.get("lookup", 0) - tier_counts.get("token", 0),
         "LLM assigned a CPV code"),
        ("classified_tier_cache",     tier_counts.get("cache",   0), "from disk cache"),
        ("service_excluded",          tier_counts.get("service", 0), "matched service keyword"),
        ("uncertain",                 decision_counts.get("UNCERTAIN", 0), "could not classify"),
        ("rejected",                  decision_counts.get("REJECT",    0), "empty/invalid text"),
        ("item_type_consumable",      type_counts.get("consumable",   0), "transactions classified as consumable"),
        ("item_type_capital_good",    type_counts.get("capital_good", 0), "transactions classified as capital good"),
        ("item_type_fuel",            type_counts.get("fuel",         0), "transactions classified as fuel"),
        ("item_type_service",         type_counts.get("service",      0), "transactions classified as service"),
        ("item_type_unclassified",    type_counts.get("unclassified", 0), "transactions without CPV"),
        ("procurement_items_all",     len(items_all),         "all CPV×period rows"),
        ("procurement_items_consumables", len(items_consumables), "consumables CPV×period rows"),
        ("procurement_items_capital", len(items_capital),     "capital goods CPV×period rows"),
        ("procurement_items_fuels",   len(items_fuels),       "fuels CPV×period rows"),
        ("consumables_for_abc_xyz",   len(items_for_abc),     "consumable rows used for ABC/XYZ"),
        ("co2_estimate_rows",         co2_rows,               "consumable procurement-item rows with CO2 estimate"),
        ("co2_estimate_rows_capital", co2_rows_capital,       "capital-goods procurement-item rows with CO2 estimate"),
        ("abc_codes_total",           len(abc_frame),         "CPV codes in spend-based ABC"),
        ("abc_class_A", int((abc_frame.get("ABC", pd.Series()) == "A").sum()), "A-class (top 70% of spend)"),
        ("abc_class_B", int((abc_frame.get("ABC", pd.Series()) == "B").sum()), "B-class (70–90%)"),
        ("abc_class_C", int((abc_frame.get("ABC", pd.Series()) == "C").sum()), "C-class (bottom 10%)"),
    ]
    return pd.DataFrame(rows, columns=["metric", "value", "notes"])
