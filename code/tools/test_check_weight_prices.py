"""Tests for the T8.6 pre-run check: passes on corrected rows, fails on a reconstruction of each old state.
    python -m pytest test_check_weight_prices.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_weight_prices import band_of, check_price_bands  # noqa: E402

COLS = ["weight_key", "cpv_code", "weight_method", "cost", "Menge (in Gramm)"]


def tx(rows):
    return pd.DataFrame(rows, columns=COLS)


CLEAN = tx([
    ["170 pkg. kopierpapier a4", "22800000-8", "count_x_unit_mass", 520.0, 170 * 2500.0],    # 1.22 EUR/kg
    ["kopierpapier", "22800000-8", "spend_div_price", 1230.0, 1_000_000.0],                  # 1.23 EUR/kg
    ["24 ro papierhandtücher", "33763000-6", "spend_div_price", 540.0, 108_000.0],           # 5 EUR/kg
    ["120 tauschzähler inkl. dichtungen", "38421100-3", "count_x_unit_mass", 5654.0, 120 * 450.0],
    ["kuverts 4000 stk", "30199230-1", "count_x_unit_mass", 396.0, 4000 * 5.0],
    ["eisen ii chlorid", "24312122-5", "spend_div_price", 6200.0, 6200 / 0.75 * 1000],
    ["auftausalz", "34927100-2", "spend_div_price", 1000.0, 10.0],                           # no band: ignored
])


def test_clean_passes():
    assert check_price_bands("X", CLEAN, "cost").status == "PASS"


def test_old_copy_paper_pack_mass_fails():
    old = CLEAN.copy()
    old.loc[0, "Menge (in Gramm)"] = 170 * 25.0          # 25 g per ream (old state)
    r = check_price_bands("X", old, "cost")
    assert r.status == "FAIL" and "copy paper" in r.details[0]


def test_old_tissue_roll_mass_fails():
    old = CLEAN.copy()
    old.loc[2, ["weight_method", "Menge (in Gramm)"]] = ["count_x_unit_mass", 24 * 30.0]   # 30 g per roll
    assert check_price_bands("X", old, "cost").status == "FAIL"


def test_old_water_meter_mass_fails():
    old = CLEAN.copy()
    old.loc[3, "Menge (in Gramm)"] = 120 * 3000.0        # 3 kg per meter -> 15.7 EUR/kg
    r = check_price_bands("X", old, "cost")
    assert r.status == "FAIL" and "water meters" in r.details[0]


def test_small_outlier_only_warns():
    old = CLEAN.copy()
    old.loc[4, ["cost", "Menge (in Gramm)"]] = [4.58, 10.0]
    assert check_price_bands("X", old, "cost").status == "WARN"


def test_band_membership():
    assert band_of("14 dichtungen f. kaltwasserzähler", "38421100-3") is None
    assert band_of("wechselstromzähler messstelle", "38421100-3") is None
    assert band_of("100 tauschzähler inkl. dichtungen", "38421100-3")[0] == "domestic water meters"
    assert band_of("gästehandtücher", "33763000-6")[0] == "tissue paper"
    assert band_of("1 handtuchhalter tork", "39513100-2") is None


def test_stale_16m3_water_meter_entry_fails():
    # T16.1e: on the public texts, '1 tauschzähler 16 m3' hit a stale estimate of 16,000 kg (EUR 88)
    bad = pd.concat([CLEAN, tx([["1 tauschzähler 16 m3", "38421100-3", "count_x_unit_mass", 88.32, 16_000_000.0]])])
    assert check_price_bands("X", bad, "cost").status == "FAIL"
    ok = pd.concat([CLEAN, tx([["1 tauschzähler 16 m3", "38421100-3", "count_x_unit_mass", 88.32, 2000.0]])])
    assert check_price_bands("X", ok, "cost").status == "PASS"
