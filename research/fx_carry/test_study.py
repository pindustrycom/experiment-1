import numpy as np
import pandas as pd

import study


def fake(tmp_path):
    idx = pd.bdate_range("2000-01-03", "2026-12-04")
    rng = np.random.default_rng(0)
    spot = pd.DataFrame({c: 1.0 for c in study.G10}, index=idx)   # flat spot: only the carry is earned
    funds = pd.DataFrame({c: np.exp(np.cumsum(rng.normal(0, 0.006, len(idx)))) for c in study.G7}, index=idx)
    spy = pd.Series(np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(idx)))), index=idx)
    ridx = pd.date_range("1999-01-01", "2026-12-04")
    rates = pd.DataFrame({c: 0.01 * (i + 1) / 3 for i, c in enumerate(["USD", *study.G10])}, index=ridx)
    pd.to_pickle({"spot": spot, "funds": funds, "spy": spy, "rates": rates, "src": "fake"}, tmp_path / "data.pkl")


def test_weights():
    rt = pd.Series({"USD": 0.04, "EUR": 0.02, "GBP": 0.045, "AUD": 0.036, "JPY": 0.005, "CAD": 0.025, "CHF": 0.0})
    w = study.carry_weights(rt, study.G7, 2, usd=True)
    assert w["GBP"] == 0.5 and w["AUD"] == 0 and w["JPY"] == -0.5 and w["CHF"] == -0.5   # USD takes the second long slot
    w = study.carry_weights(rt, study.G7, 2, usd=False)
    assert w["GBP"] == 0.5 and w["AUD"] == 0.5 and abs(w.sum()) < 1e-12


def test_run(tmp_path):
    fake(tmp_path)
    res = study.run(tmp_path, tmp_path / "out")
    v = res["variants"]["G10 3v3, dollar-neutral"]["all"]
    # rates rise with the list order, so the carry earned is about (rates of the top 3 - bottom 3)/3 per unit, minus fee
    # flat spot: long avg rate 3.0%, short 0.83% (both vs USD), minus the 0.4% fee on gross 2 -> about +1.4%/yr
    assert 0.01 < v["cagr"] < 0.02
    assert (tmp_path / "out" / "table.md").exists()
