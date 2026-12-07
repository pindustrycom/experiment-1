import pandas as pd

import edgar

DOC = """<html><head><title>x</title></head><body><ix:header>hidden facts</ix:header>
<p>Item 1. Business</p><p>We make widgets for many customers around the world every day.</p>
<p>Item 1A. Risk Factors</p><p>Our widget sales could fall if demand weakens in the coming year.</p>
<p>Competition from other widget makers may reduce our margins over time.</p>
<table><tr><td>Revenue</td><td>1,234</td></tr></table>
<p>Item 1B. Unresolved Staff Comments</p><p>None at all to report here today.</p></body></html>"""


def test_clean_drops_tables_and_header():
    t = edgar.clean(DOC)
    assert "hidden" not in t and "1,234" not in t and "Revenue" not in t
    assert "widgets for many customers" in t


def test_risk_factors_section():
    rf = edgar.risk_factors(edgar.clean(DOC))
    assert "demand weakens" in rf and "Competition" in rf and "Unresolved" not in rf and "Business" not in rf


def test_identical_filings_score_one_and_changes_score_lower():
    a = edgar.features(edgar.clean(DOC))
    same = edgar.compare(a, edgar.features(edgar.clean(DOC)))
    assert abs(same["cos"] - 1) < 1e-12 and same["sent_jac"] == 1 and same["new_frac"] == 0
    changed = DOC.replace("Competition from other widget makers may reduce our margins over time.",
                          "A cyber attack on our factories could halt production and expose us to large lawsuits.")
    d = edgar.compare(edgar.features(edgar.clean(changed)), a)
    assert d["cos"] < 1 and d["sent_jac"] < 1 and 0 < d["new_frac"] < 1


def test_prior_is_same_form_a_year_earlier():
    df = pd.DataFrame({"form": ["10-K", "10-Q", "10-Q", "10-Q", "10-K", "10-Q"],
                       "report": pd.to_datetime(["2020-12-31", "2021-03-31", "2021-06-30", "2021-09-30", "2021-12-31", "2022-03-31"]),
                       "filed": pd.to_datetime(["2021-02-20", "2021-05-01", "2021-08-01", "2021-11-01", "2022-02-20", "2022-05-01"])})
    assert edgar.prior_index(df) == [None, None, None, None, 0, 1]
