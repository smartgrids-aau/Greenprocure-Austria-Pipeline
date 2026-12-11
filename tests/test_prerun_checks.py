"""Tests for tools/prerun_checks.py: every check passes on clean data and fails (or warns) on a reconstructed
past bug of this project (gp_knowledge_digest.md section 5; plan.md, "pitfalls the pre-run checks must catch").

    python -m pytest tests/test_prerun_checks.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from GreenProcureAnalyzer import llm_usage  # noqa: E402
from GreenProcureAnalyzer.tools import prerun_checks as pc  # noqa: E402

COST = "Betrag"


def tx(rows):
    cols = [COST, "item_type", "cpv_code", "Postbezeichnung", "raw_text", "product_norm", "weight_key",
            "weight_method", "Menge (in Gramm)"]
    return pd.DataFrame(rows, columns=cols)


def goods(rows):
    cols = ["cpv_code", "cpv_label", "total_value", "co2_estimate", "co2_basis", "co2_factor", "co2_unit",
            "co2_eur_factor", "quantity_g", "value_no_weight"]
    return pd.DataFrame(rows, columns=cols)


CLEAN_TX = tx([
    [100.0, "consumable", "34927100-2", "Streumittel", "Auftausalz", "Auftausalz", "auftausalz", "spend_div_price", 400000.0],
    [-20.0, "consumable", "34927100-2", "Streumittel", "Gutschrift", "Auftausalz", "auftausalz", "none", None],
    [50.0, "fuel", "09134200-9", "Treibstoffe", "Diesel", "Diesel", "diesel", "none", None],
    [30.0, "service", "", "Porto", "Porto", "Porto", "porto", "none", None],
])
CLEAN_GOODS = goods([["34927100-2", "Auftausalz", 100.0, 200.0, "mass", 0.5, "kg", 0.0, 400000.0, 0.0]])


# 1. Reconciliation: Municipality B's daily subtotals were once counted as bookings (spend twice).
def test_reconciliation_passes_on_clean_rows():
    r = pc.check_reconciliation("B", ledger=160.0, tx=CLEAN_TX, cost=COST, tracks={"goods": 100.0, "fuel": 50.0})
    assert r.status == "PASS", r.details


def test_reconciliation_fails_on_subtotal_rows():
    bad = pd.concat([CLEAN_TX, tx([[160.0, "unclassified", "", "", "", "", "", "none", None]])], ignore_index=True)
    r = pc.check_reconciliation("B", ledger=160.0, tx=bad, cost=COST, tracks={"goods": 100.0, "fuel": 50.0})
    assert r.status == "FAIL" and any("without an account" in d for d in r.details)


def test_ledger_total_drops_rows_without_account():
    raw = pd.DataFrame({"Konto": ["5", None, "7"], COST: [10.0, 30.0, 20.0], "St": ["V2", None, ""]})
    cfg = {"columns": {"Cost": COST}, "drop_rows_missing": ["Konto"],
           "gross_up": {"tax_code_column": "St", "rates": {"V2": 0.2}}}
    assert pc.ledger_total(raw, cfg) == pytest.approx(32.0)
    assert pc.ledger_total(raw, {"columns": {"Cost": COST}}) == pytest.approx(60.0)  # the old bug: subtotal kept


def test_reconciliation_fails_when_track_tables_lose_a_code():
    r = pc.check_reconciliation("B", ledger=160.0, tx=CLEAN_TX, cost=COST, tracks={"goods": 0.0, "fuel": 50.0})
    assert r.status == "FAIL"


# 2. Codes without a factor silently dropping out (road-marking paint filed under pearls).
def test_spend_without_estimate_lists_code():
    g = pd.concat([CLEAN_GOODS, goods([["18000000-9", "Perlen", 900.0, None, "none", None, "kg", None, 0.0, 900.0]])])
    r = pc.check_spend_without_estimate("A", g, set())
    assert r.status == "WARN" and r.details[0].startswith("18000000-9")
    assert pc.check_spend_without_estimate("A", CLEAN_GOODS, set()).status == "PASS"


# 3. Entries without a CPV code are listed with their spend.
def test_without_cpv_lists_rows():
    r = pc.check_without_cpv("A", CLEAN_TX, COST)
    assert r.status == "WARN" and "1 rows" in r.summary


# 4. The text "nan" was once classified as pineapple (EUR 451k in B).
def test_nan_text_classified_fails():
    bad = pd.concat([CLEAN_TX, tx([[451000.0, "consumable", "15300000-1", "x", "nan", "nan", "nan", "none", None]])])
    assert pc.check_nan_text("B", bad, ["raw_text"], COST).status == "FAIL"
    assert pc.check_nan_text("B", CLEAN_TX, ["raw_text"], COST).status == "PASS"


# 5. Model commodity prices: a liquid priced like a bulk good (0.03 EUR/kg) inflates its mass and CO2.
def test_intensity_fails_on_bulk_price_for_a_liquid():
    g = pd.concat([CLEAN_GOODS, goods([["24958200-6", "Flockungsmittel", 3000.0, 200000.0, "mass", 2.0, "kg", 0.0,
                                         100000000.0, 0.0]])])
    r = pc.check_intensity("A", g, cap=5.0, allow=set())
    assert r.status == "FAIL" and "24958200-6" in r.details[0]
    assert pc.check_intensity("A", CLEAN_GOODS, cap=5.0, allow=set()).status == "PASS"


# 6. spend / price = kg and kg x factor = CO2.
def test_arithmetic_passes_and_fails():
    ov = pd.DataFrame({"key": ["auftausalz"], "price_eur_per_kg": [0.25]})
    assert pc.check_arithmetic("A", CLEAN_TX, COST, CLEAN_GOODS, ov, cap=5.0).status == "PASS"
    wrong_mass = CLEAN_TX.copy()
    wrong_mass.loc[0, "Menge (in Gramm)"] = 380000.0
    assert pc.check_arithmetic("A", wrong_mass, COST, CLEAN_GOODS, ov, cap=5.0).status == "FAIL"
    wrong_co2 = CLEAN_GOODS.copy()
    wrong_co2.loc[0, "co2_estimate"] = 110.0
    assert pc.check_arithmetic("A", CLEAN_TX, COST, wrong_co2, ov, cap=5.0).status == "FAIL"


# 7. Backup JSONs directly in dataset-pipeline/ were read as municipality configs.
def test_backup_config_fails(tmp_path):
    (tmp_path / "MunicipalityA.xlsx").write_bytes(b"")
    (tmp_path / "MunicipalityA.json").write_text(json.dumps({"table": "MunicipalityA.xlsx"}))
    assert pc.check_dataset_configs(tmp_path).status == "PASS"
    (tmp_path / "MunicipalityA_backup_20261001.json").write_text(json.dumps({"table": "MunicipalityA.xlsx"}))
    r = pc.check_dataset_configs(tmp_path)
    assert r.status == "FAIL" and any("backup" in d for d in r.details)


# 8. Booking account vs CPV division: a goods row far from its account's usual divisions is reported.
def test_account_misfit_reported():
    rows = [[100.0, "consumable", "34927100-2", "Streumittel", "s", "s", "s", "none", 1000.0]] * 60
    rows += [[5.0, "consumable", "15300000-1", "Streumittel", "x", "x", "x", "none", 1000.0]]
    r = pc.check_account_misfits("A", tx(rows), COST, pd.Series({"15300000-1": 1.0, "34927100-2": 0.5}))
    assert r.status == "WARN" and "1 goods rows" in r.summary


# 9. Substring buckets: "Aluminiumchlorid" later in the order turned "Polyaluminiumchlorid" back.
def test_replace_order_fails_on_substring_bucket():
    bad = {"Text": {"Polyaluminiumchlorid": ["Poly-Aluminium"], "Aluminiumchlorid": ["Aluminiumchlorid"]}}
    good = {"Text": {"Aluminiumchlorid": ["Aluminiumchlorid"], "Polyaluminiumchlorid": ["Poly-Aluminium"]}}
    assert pc.check_replace_order("A", bad).status == "FAIL"
    assert pc.check_replace_order("A", good).status == "PASS"


def test_replace_order_keeps_spaces_of_variants():
    # The pipeline matches variants with their spaces: "Schlauch " does not hit "Schlauchwagen" (false FAIL before T9.2).
    ok = {"Text": {"Schlauchwagen": ["Schlauchwagen"], "Schläuche": ["Schlauch.", "Schlauch "]}}
    assert pc.check_replace_order("A", ok).status == "PASS"
    bad = {"Text": {"Einweghandschuhe": ["Einweghandschuh"], "Schuhe": ["schuhe"]}}
    assert pc.check_replace_order("A", bad).status == "FAIL"


# 10. R1: tied categories ordered by the platform's sort (reviews/reproduction_check.md).
def _old_abc_by_value(items):
    per = (items.groupby(["cpv_division", "cpv_code", "cpv_label"], as_index=False)
           .agg(total_value=("total_value", "sum")).sort_values("total_value", ascending=False).reset_index(drop=True))
    # the 2026-10-21 code: sort by value only (default quicksort, not stable)
    per["value_share"] = per.total_value / per.total_value.sum()
    per["cumulative_share"] = per.value_share.cumsum()
    return per


def test_tie_order_passes_with_tie_breaker_and_fails_on_old_sort():
    assert pc.check_tie_order().status == "PASS"
    assert pc.check_tie_order(abc_value=_old_abc_by_value).status == "FAIL"


# 11. F1: a cold bridge run resolved packaging film to "waste polyethylene" (3.1 -> 0.37).
def test_waste_activity_fails_and_artefact_warns():
    entries = {"19640000-4": "market for waste polyethylene | waste polyethylene [RoW]",
               "15813000-0": "composite: 50% wheat flour + 15% land tenure, arable land",
               "34927100-2": "material: 100% sodium chloride, powder"}
    waste, art = pc.check_activities(entries, used=set(entries), allow=set())
    assert waste.status == "FAIL" and waste.details[0].startswith("19640000-4")
    assert art.status == "WARN" and art.details[0].startswith("15813000-0")
    ok_w, ok_a = pc.check_activities({"34927100-2": entries["34927100-2"]}, used=set(entries), allow=set())
    assert ok_w.status == ok_a.status == "PASS"


# 12. Empty weight estimates are counted (model comparison M2: a third of the hard texts).
def test_empty_estimates_counted():
    r = pc.check_empty_estimates({"a": {"price_eur_per_kg": 0, "unit_mass_kg": 0, "piece_mass_kg": None}, "b": {"piece_price_eur": 2.0}})
    assert r.status == "WARN" and r.summary.startswith("1 of 2")


# 13. Package versions differ from the pinned environment.
def test_versions_warn_on_drift():
    assert pc.check_versions("pandas==2.3.3\n", {"pandas": "2.3.3"}).status == "PASS"
    assert pc.check_versions("pandas==2.3.3\n", {"pandas": "2.0.0"}).status == "WARN"


# 14. Prompt size: a prompt that reaches num_ctx is reported and logged (model comparison M8).
def test_llm_usage_flags_truncated_prompt(tmp_path, capsys):
    log = tmp_path / "tokens.tsv"
    llm_usage.record({"prompt_eval_count": 1200}, "test", log_path=log)
    llm_usage.record({"prompt_eval_count": 8192}, "test", log_path=log)
    assert llm_usage.records[-1]["truncated"] and not llm_usage.records[-2]["truncated"]
    assert "reached num_ctx" in capsys.readouterr().out
    assert log.read_text().count("\n") == 3
