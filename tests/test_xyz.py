"""Tests for pipeline/xyz.py: the CoV uses the sample standard deviation (ddof=1, as in P1) over all periods,
with periods without spend counted as 0; thresholds 0.5/1.0 (spend_cov) are unchanged.

    python -m pytest tests/test_xyz.py
"""
import math
import statistics
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from GreenProcureAnalyzer.pipeline import xyz as X  # noqa: E402

YEARS = [2018, 2019, 2020, 2021, 2022]


def items(spend):
    """spend: {cpv_code: [value per year or None for no purchase]} -> long procurement_items frame."""
    rows = []
    for code, vals in spend.items():
        for y, v in zip(YEARS, vals):
            if v is not None:
                rows.append({"cpv_division": code[:2], "cpv_code": code, "cpv_label": code, "period": y,
                             "total_value": float(v), "line_count": 1})
    return pd.DataFrame(rows)


def run(spend, **kw):
    return X.xyz_analysis(items(spend), method="spend_cov", cov_x=0.5, cov_y=1.0, **kw).set_index("cpv_code")


def test_sample_sd_with_zero_years():
    # 'F' books in every year, so 2021 is a period of the dataset (periods come from the data)
    out = run({"A": [100, 0, 300, None, 200], "F": [1, 1, 1, 1, 1]})
    vals = [100, 0, 300, 0, 200]  # the year without a booking counts as 0
    expected = statistics.stdev(vals) / statistics.mean(vals)  # sample SD, n-1
    assert out.loc["A", "cov_value"] == pytest.approx(expected)
    assert out.loc["A", "std_value"] == pytest.approx(statistics.stdev(vals))
    assert out.loc["A", "cov_value"] != pytest.approx(statistics.pstdev(vals) / statistics.mean(vals))


def test_ddof_constant_is_one():
    assert X.SD_DDOF == 1


def test_thresholds_unchanged_and_class_moves_at_the_boundary():
    # ddof=0 CoV 0.4743 (X), ddof=1 CoV 0.5303 -> Y under the unchanged 0.5 threshold
    v = [10, 10, 10, 10, 25]
    out = run({"B": v})
    assert statistics.pstdev(v) / statistics.mean(v) < 0.5 < out.loc["B", "cov_value"]
    assert out.loc["B", "XYZ"] == "Y"
    assert run({"C": [10, 10, 10, 10, 10]}).loc["C", "XYZ"] == "X"   # CoV 0
    assert run({"D": [None, None, None, None, 50]}).loc["D", "XYZ"] == "Z"   # one year only: CoV sqrt(5) = 2.24


def test_ratio_to_population_cov():
    out = run({"E": [5, 1, 7, 3, 9]})
    v = [5, 1, 7, 3, 9]
    assert out.loc["E", "cov_value"] / (statistics.pstdev(v) / statistics.mean(v)) == pytest.approx(math.sqrt(5 / 4))
