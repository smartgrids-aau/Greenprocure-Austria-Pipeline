"""Tests for the override-effect check (T9.7): a reviewed value that decides the mass passes; a reviewed price on a
count-route row (the T9.5 'gefahrentafel' case), a unit mass on a price-route row and a wrong mass fail.
    python -m pytest test_check_overrides_effect.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_overrides_effect import check_row  # noqa: E402

NAN = float("nan")


def ov(q=NAN, unit=NAN, um=NAN, price=NAN):
    return {"stated_quantity": q, "stated_unit": unit, "unit_mass_kg": um, "price_eur_per_kg": price}


def test_price_route_passes():
    assert check_row(ov(price=30.0), 872.0, 872.0 / 30.0, "spend_div_price")[0] == "PASS"


def test_price_on_count_route_fails():
    # T9.5: a price override on '1 gefahrentafel' had no effect, the count route gave 0.5 kg
    st, why = check_row(ov(price=30.0), 152.0, 0.5, "count_x_unit_mass")
    assert st == "FAIL" and "no effect" in why


def test_unit_mass_count_route_passes_and_wrong_mass_fails():
    assert check_row(ov(q=1, unit="piece", um=5.1), 152.0, 5.1, "count_x_unit_mass")[0] == "PASS"
    assert check_row(ov(q=4.5, unit="piece", um=3.0), 77.0, 13.5, "count_x_unit_mass")[0] == "PASS"
    assert check_row(ov(um=0.45), 990.0, 220 * 0.45, "count_x_unit_mass")[0] == "PASS"
    assert check_row(ov(q=1, unit="piece", um=5.1), 152.0, 0.5, "count_x_unit_mass")[0] == "FAIL"


def test_unit_mass_only_on_price_route_fails():
    assert check_row(ov(um=0.45), 382.0, 3.6, "spend_div_price")[0] == "FAIL"


def test_both_given_price_route_uses_price():
    assert check_row(ov(um=0.45, price=105.8667), 382.0, 382.0 / 105.8667, "spend_div_price")[0] == "PASS"
    assert check_row(ov(um=0.45, price=105.8667), 382.0, 3.0, "spend_div_price")[0] == "FAIL"


def test_stated_mass_is_a_warning_and_observed_price_fails():
    assert check_row(ov(price=6.0), 100.0, 25.0, "stated_mass")[0] == "WARN"
    assert check_row(ov(price=6.0), 100.0, 25.0, "spend_div_observed_price")[0] == "FAIL"
