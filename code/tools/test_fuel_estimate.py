"""Tests for the fuel estimate and its pre-run check (T16.1b): the check passes on clean data and fails on a
reconstruction of each old state.   python -m pytest test_fuel_estimate.py"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fuel_estimate as fe  # noqa: E402

PAR = json.loads((Path(__file__).resolve().parent / "fuel_parameters.json").read_text(encoding="utf-8"))
COLS = ["eur", "year", "item_type", "cpv_code", "raw_text", "product_norm", "segment_share"]


def tx(rows):
    return pd.DataFrame(rows, columns=COLS)


CLEAN = tx([
    [122.30, "2018", "fuel", "09132000-3", "Diesel", "Benzin und Diesel", 1.0],            # diesel under the petrol code
    [12.64, "2018", "fuel", "09132000-3", "Super", "Benzin und Diesel", 1.0],
    [80.40, "2018", "fuel", "09135100-5", "Heizöl", "HeizOel", 1.0],
    [3204 * 1.15, "2019", "fuel", "09134200-9", "3.204,0 l Diesel ADD mit FAME", "Diesel", 1.0],
    [95.0, "2022", "fuel", "09132000-3", "Diesel+Kartengeb.", "Benzin und Diesel", 0.95],
    [5.0, "2022", "service", "66000000-0", "Diesel+Kartengeb.", "Kartengeb", 0.05],
    [50.0, "2020", "fuel", "09211100-2", "Motoröl 60L", "Motoröl", 1.0],
    [40.0, "2020", "consumable", "34927100-2", "Auftausalz", "Auftausalz", 1.0],
])
ABC_OK = {"MunX_ABC_CO2.xlsx": pd.DataFrame({"cpv_code": ["34927100-2"]})}


def sel_of(t):
    fee = t.product_norm.str.contains("Kartengeb") & t.raw_text.str.contains("Diesel|Treibstoff")
    s = t[(t.item_type == "fuel") | fee].copy()
    s["fuel_class"] = [fe.classify(r, c, i, p) for r, c, i, p in zip(s.raw_text, s.cpv_code, s.item_type, s.product_norm)]
    return s


def status(res):
    return {name.split()[1]: st for name, st, _, _ in res}


def test_classification_and_quantities():
    est = fe.estimate(sel_of(CLEAN), PAR)
    cls = dict(zip(est.raw_text, est.fuel_class))
    assert cls["Diesel"] == "diesel" and cls["Super"] == "petrol" and cls["Heizöl"] == "heating_oil"
    assert cls["Motoröl 60L"] == "not_combusted"
    st = est[est.raw_text.str.startswith("3.204")].iloc[0]
    assert st.quantity_source == "stated" and abs(st.quantity - 3204.0) < 1e-9
    d = est[est.raw_text == "Diesel"].iloc[0]                       # 122.30 EUR / 1.223 EUR/l = 100 l
    assert abs(d.quantity - 100.0) < 1e-9 and abs(d.t_co2e - 0.3255) < 1e-9
    assert est[est.fuel_class == "not_combusted"].t_co2e.sum() == 0


def test_stated_quantity_formats():
    assert fe.stated_quantity("3.204,0 l Diesel") == (3204.0, "l")
    assert fe.stated_quantity("Heizöl  3.200 L") == (3200.0, "l")
    assert fe.stated_quantity("22,50 l Benzin") == (22.5, "l")
    assert fe.stated_quantity("Pellets 5500 kg") == (5500.0, "kg")
    assert fe.stated_quantity("Treibstoff 12/2020") is None


def test_check_passes_on_clean_data():
    est = fe.estimate(sel_of(CLEAN), PAR)
    assert status(fe.check_fuel("X", est, CLEAN, ABC_OK))["estimate"] == "PASS"


def test_check_fails_when_fuel_type_comes_from_the_cpv_code():
    """Old state: A's motor fuel costed under the petrol code although the text says Diesel."""
    s = sel_of(CLEAN)
    s.loc[s.cpv_code == "09132000-3", "fuel_class"] = "petrol"
    est = fe.estimate(s, PAR)
    assert status(fe.check_fuel("X", est, CLEAN, ABC_OK))["estimate"] == "FAIL"


def test_check_fails_when_card_fee_segments_are_dropped():
    """Old state: the card-fee segments of fuel lines left the fuel track (filed as financial services)."""
    s = sel_of(CLEAN)
    est = fe.estimate(s[s.fuel_class != "card_fee"], PAR)
    assert status(fe.check_fuel("X", est, CLEAN, ABC_OK))["estimate"] == "FAIL"


def test_check_fails_on_fuel_code_in_abc():
    est = fe.estimate(sel_of(CLEAN), PAR)
    abc = {"MunX_ABC_XYZ.xlsx": pd.DataFrame({"cpv_code": ["34927100-2", "09134200-9"]})}
    assert status(fe.check_fuel("X", est, CLEAN, abc))["estimate"] == "FAIL"


def test_check_fails_without_an_estimate():
    """Old state: no fuel estimate at all (Q7 open)."""
    est = fe.estimate(sel_of(CLEAN).iloc[0:0], PAR)
    assert status(fe.check_fuel("X", est, CLEAN, ABC_OK))["estimate"] == "FAIL"


def test_warns_on_large_card_fee_share():
    t = CLEAN.copy()
    t.loc[t.product_norm == "Kartengeb", "segment_share"] = 0.5
    est = fe.estimate(sel_of(t), PAR)
    assert status(fe.check_fuel("X", est, t, ABC_OK))["track"] == "WARN"


def test_ready_mix_is_petrol_at_alkylate_price():
    """T8.6: ready-mixed alkylate fuel (Aspen, XP Power, 200 l drums of '2-Takt Öl' at ~3.5 EUR/l) was excluded as
    oil or costed at the pump price; it is petrol at the alkylate price unless litres are stated."""
    c = lambda t: fe.classify(t, "09211100-2", "fuel", "Motoröl")  # noqa: E731
    assert c("Aspen 2-Taktgemisch") == "alkylate"
    assert c("Aspen 2-Takt Öl 200L") == "alkylate"
    assert c("2-Takt Öl  200l") == "alkylate"
    assert c("Fuel XP Power Sonderkraftstoff") == "alkylate"
    assert c("Umb. Blg. 4086 2-Takt Motoröl") == "alkylate"
    assert c("1 l Zweitaktöl") == "not_combusted"
    assert c("2TaktÖl, Silikonspray, Multiöl") == "not_combusted"
    t = tx([[700.0, "2020", "fuel", "09211100-2", "Aspen 2-Takt Öl 200L", "Motoröl", 1.0],
            [350.0, "2020", "fuel", "09211100-2", "Aspen 2-Taktgemisch", "Motoröl", 1.0]])
    e = fe.estimate(sel_of(t), PAR)
    assert list(e.quantity_source) == ["stated", "price"]
    assert abs(e.quantity.iloc[0] - 200) < 1e-9 and abs(e.quantity.iloc[1] - 100) < 1e-9
