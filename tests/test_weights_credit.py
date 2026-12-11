"""A credit row must not add mass, whatever route its item parameters would take (T9.5, review B1)."""
from GreenProcureAnalyzer.pipeline.weights import weight_kg

COUNT = {"stated_quantity": 85, "stated_unit": "piece", "unit_mass_kg": 0.45, "price_eur_per_kg": 40.0}
MASS = {"stated_quantity": 51.5, "stated_unit": "kg"}


def test_credit_with_stated_count_has_no_mass():
    assert weight_kg(COUNT, -1897.2) == (None, "credit")


def test_credit_with_stated_mass_has_no_mass():
    assert weight_kg(MASS, -441.0) == (None, "credit")


def test_purchase_keeps_count_route():
    kg, method = weight_kg(COUNT, 1897.2)
    assert method == "count_x_unit_mass" and abs(kg - 38.25) < 1e-9
