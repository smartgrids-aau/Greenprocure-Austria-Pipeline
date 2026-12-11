"""CPV -> LCA proxy bridge (ecoinvent + LLM).

build_bridge_from_ecoinvent(ecoinvent_path, cpv_codes_with_labels, cache_path,
manual_overrides_path) loads the ecoinvent cumulative-LCIA xlsx, then uses
LLMBridge to auto-generate a CPV->ecoinvent mapping for each CPV code present
in the data. Results are cached to disk, and a manual override file may pin
specific CPV codes to specific ecoinvent activities — overrides always win.
The override file is what tools/co2_curator.py writes.

attach_co2_factors() then joins the bridge onto a procurement_items frame and
computes the co2_estimate column.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

def build_bridge_from_ecoinvent(
    ecoinvent_path: str | Path,
    cpv_codes_with_labels: list[tuple[str, str]],
    *,
    cache_path: str | Path | None = None,
    manual_overrides_path: str | Path | None = None,
    llm_model: str = "llama3.1",
    shortlist_size: int = 15,
    llm_batch_size: int = 5,
    fuzzy_auto_threshold: int = 65,
    en_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build a CPV -> LCA bridge by mapping each CPV code to an ecoinvent
    activity via fuzzy match + LLM. See co2/llm_bridge.py for details.
    """
    from .ecoinvent_loader import load_ecoinvent_lcia
    from .llm_bridge import LLMBridge

    ecoinvent = load_ecoinvent_lcia(ecoinvent_path)
    print(f"  [co2] loaded {len(ecoinvent)} ecoinvent activities from {Path(ecoinvent_path).name}")
    bridge = LLMBridge(
        ecoinvent=ecoinvent,
        cache_path=cache_path,
        manual_overrides_path=manual_overrides_path,
        shortlist_size=shortlist_size,
        llm_model=llm_model,
        llm_batch_size=llm_batch_size,
        fuzzy_auto_threshold=fuzzy_auto_threshold,
    )
    return bridge.build_bridge(cpv_codes_with_labels, en_labels=en_labels)


# ---------------------------------------------------------------------------
# Attach factors to procurement_items (shared by both modes)
# ---------------------------------------------------------------------------

def attach_co2_factors(items: pd.DataFrame, bridge: pd.DataFrame,
                       spend_intensity_cap: float | None = None) -> pd.DataFrame:
    """Left-join factors onto a procurement_items frame and compute a combined
    `co2_estimate` (kg CO2-eq), plus a `co2_basis` note and a `co2_intensity`
    (kg CO2-eq per EUR) column.

    Combined score — each row gets an estimate on the FIRST applicable basis:
      1. MASS  (basis='mass'): co2_unit=='kg' and `quantity_g` is known ->
         (quantity_g / 1000) * co2_factor. The physical proxy; preferred.
      2. EUR-proxy (basis='eur_proxy'): co2_unit=='EUR' (an operator-supplied
         kg CO2/EUR factor from the curator) -> total_value * co2_factor.
      3. SPEND (basis='spend'): weight missing but the bridge carries a
         derived per-EUR factor (co2_eur_factor = co2_factor / typical price)
         -> total_value * co2_eur_factor. This is the automatic fallback that
         keeps spend without reported weight from dropping out of coverage.
      4. none: no factor available -> co2_estimate = NaN.

    This mass-where-known / spend-otherwise hybrid is what lifts CO2 coverage
    of expenditure without any manual per-item input.

    `spend_intensity_cap` (kg CO2-eq per EUR): if set, SPEND-basis estimates
    whose implied intensity exceeds it are clipped to `total_value * cap` and
    re-labelled basis='spend_capped'. This guards against LLM-estimated prices
    that are raw-commodity figures (paper at 0.05 EUR/kg) inflating implied
    mass ~100x. Mass and EUR-proxy bases are never capped.
    """
    out = items.copy()
    out["cpv_code"] = out["cpv_code"].astype(str).str.strip()
    bridge = bridge.copy()
    bridge["cpv_code"] = bridge["cpv_code"].astype(str).str.strip()
    if "co2_eur_factor" not in bridge.columns:
        bridge["co2_eur_factor"] = None

    out = out.merge(
        bridge[["cpv_code", "lca_proxy_activity", "co2_factor", "unit",
                "source_method", "co2_eur_factor"]]
        .rename(columns={
            "lca_proxy_activity": "co2_activity",
            "unit": "co2_unit",
            "source_method": "co2_source",
        }),
        how="left", on="cpv_code",
    )

    def _num(v):
        try:
            f = float(v)
            return None if pd.isna(f) else f
        except (TypeError, ValueError):
            return None

    def _estimate(row):
        """Return (co2_estimate_or_None, basis)."""
        unit = str(row.get("co2_unit", "") or "")
        factor = _num(row.get("co2_factor"))
        eur = _num(row.get("co2_eur_factor"))
        val = _num(row.get("total_value")) or 0.0
        # 1. mass basis (preferred); spend of rows in the group that carry no
        #    weight is added via the per-EUR factor rather than dropped
        if factor is not None and unit == "kg":
            q_g = _num(row.get("quantity_g"))
            if q_g is not None and q_g > 0:
                est = (q_g / 1000.0) * factor
                rest = _num(row.get("value_no_weight")) or 0.0
                if rest > 0 and eur is not None:
                    rate = min(eur, spend_intensity_cap) if spend_intensity_cap is not None else eur
                    return est + rest * rate, "mass+spend"
                return est, "mass"
        # 2. explicit EUR factor (operator proxy from the curator)
        if factor is not None and unit == "EUR" and val > 0:
            return val * factor, "eur_proxy"
        # 3. automatic spend fallback via the bridge's derived per-EUR factor
        if eur is not None and val > 0:
            if spend_intensity_cap is not None and eur > spend_intensity_cap:
                return val * spend_intensity_cap, "spend_capped"
            return val * eur, "spend"
        return None, "none"

    est = out.apply(_estimate, axis=1, result_type="expand")
    out["co2_estimate"] = est[0]
    out["co2_basis"] = est[1]
    out["co2_intensity"] = [
        (e / v) if (e is not None and not pd.isna(e) and v and v > 0) else None
        for e, v in zip(out["co2_estimate"], pd.to_numeric(out["total_value"], errors="coerce"))
    ]
    return out
