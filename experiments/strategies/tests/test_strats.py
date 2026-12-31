import json

import numpy as np
import pandas as pd
import pytest

from strats import cli, cluc, copy, crypto, data, live, rules, site, stops


def prices(n=600, seed=0, tickers=None):
    rng = np.random.default_rng(seed)
    tickers = tickers or [*rules.TREND_ETFS, *(f"S{i:02d}" for i in range(40))]
    idx = pd.bdate_range("2018-01-02", periods=n)
    drift = np.where(np.arange(len(tickers)) % 2 == 0, 0.0008, -0.0008)
    r = rng.normal(drift, 0.01, (n, len(tickers)))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=tickers)


def test_trend_follows_the_sign_of_the_year_and_caps_gross():
    px = prices()
    w = rules.trend_weights(px, px.index[-1])
    for t, x in w.items():
        mom = px[t].iloc[-1] / px[t].iloc[-1 - rules.TREND_LOOKBACK] - 1
        assert np.sign(x) == np.sign(mom)
    assert 0 < sum(abs(x) for x in w.values()) <= rules.TREND_GROSS + 1e-9
    assert rules.trend_weights(px.iloc[:100], px.index[99]) == {}       # not a year of data yet


def test_reversal_buys_the_worst_week():
    px = prices()
    members = [c for c in px.columns if c.startswith("S")]
    d = px.index[-1]
    w = rules.reversal_weights(px, d, members)
    r = px[members].iloc[-1] / px[members].iloc[-1 - rules.REVERSAL_DAYS] - 1
    assert set(w) == set(r.nsmallest(rules.REVERSAL_N).index) and abs(sum(w.values()) - 1) < 1e-9


def test_event_rules():
    cal = pd.DataFrame({"symbol": ["A", "B", "C", "D"], "date": ["2024-01-02"] * 4,
                        "epsActual": [1.10, 1.02, None, 0.02], "epsEstimate": [1.00, 1.00, 1.0, 0.001]})
    assert list(rules.earnings_beats(cal)["symbol"]) == ["A"]       # B too small, C no result, D estimate ~0
    tx = pd.DataFrame({"symbol": ["X"] * 4 + ["Y"] * 3, "name": ["a", "b", "c", "c", "a", "b", "b"],
                       "transactionCode": ["P", "P", "P", "P", "P", "P", "S"], "change": [10, 5, 3, 3, 1, 1, -1],
                       "filingDate": ["2024-03-01", "2024-03-10", "2024-03-20", "2024-03-21", "2024-03-01", "2024-03-02", "2024-03-03"]})
    assert rules.insider_clusters(tx, pd.Timestamp("2024-03-25")) == ["X"]
    assert rules.insider_clusters(tx, pd.Timestamp("2024-05-25")) == []      # outside the 30-day window
    assert rules.event_weights({"A": 3}) == {"A": 1 / rules.EVENT_SLOTS}
    assert sum(rules.event_weights({f"T{i}": 5 for i in range(40)}).values()) == 1.0


def test_calendar_helpers():
    assert rules.is_last_session_of_month(pd.Timestamp("2026-10-30")) and not rules.is_last_session_of_month(pd.Timestamp("2026-10-29"))
    assert rules.is_last_session_of_week(pd.Timestamp("2026-10-23")) and not rules.is_last_session_of_week(pd.Timestamp("2026-10-22"))
    idx = pd.bdate_range("2026-01-26", "2026-02-06")
    assert list(idx[rules.month_end(idx).values]) == [pd.Timestamp("2026-01-30")]


def test_step_marks_books_and_holds_events():
    px = prices()
    members = [c for c in px.columns if c.startswith("S")]
    d0, d1, d2 = px.index[-3], px.index[-2], px.index[-1]
    earn = pd.DataFrame({"symbol": ["S01"], "date": [str((d0 - pd.Timedelta(days=1)).date())], "epsActual": [2.0], "epsEstimate": [1.0]})
    tx = pd.DataFrame({"symbol": ["S02"] * 3, "name": ["a", "b", "c"], "transactionCode": ["P"] * 3, "change": [1, 1, 1],
                       "filingDate": [str(d0.date())] * 3})
    st = {}
    live.step(st, px.loc[:d0], d0, members, earn, tx)
    assert st["start"] == str(d0.date()) and st["events"]["pead"] == {"S01": rules.PEAD_HOLD}
    assert st["events"]["insider"] == {"S02": rules.INSIDER_HOLD}
    assert all(len(v) == 1 for v in st["pots"].values())
    rep = live.step(st, px.loc[:d1], d1, members, earn, tx)
    pe = st["pots"]["pead"]
    want = rules.book_return(pe[0]["w"], px, d0, d1)
    assert abs(pe[1]["ret"] - want) < 1e-12 and st["events"]["pead"] == {"S01": rules.PEAD_HOLD - 1}   # same event not bought twice
    assert live.step(st, px.loc[:d1], d1, members, earn, tx)["trend"].startswith("already")
    # the trend book is kept until the month ends; the index compounds the day returns
    live.step(st, px, d2, members, earn, tx)
    tr = st["pots"]["trend"]
    assert tr[1]["w"] == tr[0]["w"] or rules.is_last_session_of_month(d1)
    assert abs(tr[-1]["index"] - np.prod([1 + r["ret"] for r in tr])) < 1e-12
    assert "insider" in rep


def test_missed_rebalance_is_caught_up():
    rows = [{"date": "2026-09-30", "reb": True}, {"date": "2026-10-28", "reb": False}]
    assert live.due_now(rows, pd.Timestamp("2026-11-03"), "M", rules.is_last_session_of_month)        # October's was missed
    rows[0]["date"] = "2026-10-30"
    assert not live.due_now(rows, pd.Timestamp("2026-11-03"), "M", rules.is_last_session_of_month)


def test_replay_and_site(tmp_path):
    px = prices(700)
    members = [c for c in px.columns if c.startswith("S")]
    rp = live.replay_summary(live.replay(px, members, start="2019-03-01"))
    assert {"trend", "reversal", "SPY"} <= set(rp) and rp["trend"]["vol"] > 0
    st = {}
    live.step(st, px, px.index[-1], members, pd.DataFrame(), pd.DataFrame())
    out = site.write(tmp_path, st, rp, {})
    assert out["sessions"] == 1
    head = (tmp_path / "data" / "daily.csv").read_text().splitlines()[0]
    assert head == "date,trend,pead,insider,best_ideas,conviction,pelosi,reversal,reversal_stop,btc_donchian,btc_donchian_vol,cluc_basket,straddle8,straddle8_news,btc_callwing"
    s = json.loads((tmp_path / "data" / "summary.json").read_text())
    assert s["strategies"]["pead"]["category"] == rules.LONG_TERM and "cash" in s["strategies"]["pead"]["position"]
    page = (tmp_path / "index.html").read_text()
    assert '<main class="wrap">' in page and "</head>" in page and "Weekly reversal" in page


def test_cli_offline(tmp_path):
    px = prices(400)
    (tmp_path / "data" / "prices").mkdir(parents=True)
    for t in px.columns:
        px[t].rename("adj_close").to_csv(tmp_path / "data" / "prices" / f"{t}.csv", index_label="date")
    pd.DataFrame({"ticker": [c for c in px.columns if c.startswith("S")]}).to_csv(tmp_path / "data" / "sp500.csv", index=False)
    rep = cli.run(tmp_path / "data", tmp_path / "state" / "state.json", tmp_path / "site", fetch=False)
    assert rep["last_close"] == str(px.index[-1].date()) and (tmp_path / "site" / "index.html").exists()
    assert json.loads((tmp_path / "state" / "state.json").read_text())["pots"]["reversal"]


def copy_data(px):
    d = px.index
    q = lambda per, filed, tops, acc: {"period": per, "filed": filed, "accession": acc, "total": 100.0, "stock_total": 100.0,  # noqa: E731
                                       "top": [{"cusip": c, "issuer": c, "title": "COM", "value": v} for c, v in tops]}
    f1 = {"cik": "1", "name": "A", "quarters": [q("2019-12-31", str(d[30].date()), [("cS01", 40), ("cS02", 30), ("cS03", 8)], "a1"),
                                                q("2020-03-31", str(d[90].date()), [("cS04", 50), ("cS01", 10)], "a2")]}
    f2 = {"cik": "2", "name": "B", "quarters": [q("2019-12-31", str(d[31].date()), [("cSPY", 60), ("cS02", 20)], "b1")]}
    cusips = {f"c{t}": t for t in px.columns}
    pel = copy.pelosi_frame([{"ticker": "S05", "type": "P", "date": str(d[5].date()), "filed": str(d[20].date())},
                             {"ticker": "S05", "type": "P", "date": str(d[5].date()), "filed": str(d[20].date())},
                             {"ticker": "S05", "type": "S (partial)", "date": str(d[50].date()), "filed": str(d[70].date())},
                             {"ticker": "S06", "type": "P", "date": str(d[60].date()), "filed": str(d[61].date())}])
    return {"filers": [f1, f2], "cusips": cusips, "pelosi": pel}


def test_copy_pots():
    px = prices()
    d = px.index
    cp = copy_data(px)
    assert copy.best_ideas_weights(cp, px, d[30]) == {}                     # filed that day: not public before the close
    assert copy.best_ideas_weights(cp, px, d[31]) == {"S01": 1.0}
    assert copy.best_ideas_weights(cp, px, d[40]) == {"S01": 0.5, "S02": 0.5}   # B's top is SPY, an index fund: next one
    assert copy.best_ideas_weights(cp, px, d[91])["S04"] == 0.5
    # conviction: 7.5%+ names of the 2019-12-31 books, from the first session on or after 2020-02-16
    reb = d[d.searchsorted(pd.Timestamp("2019-12-31") + pd.Timedelta(days=copy.CONV_LAG_DAYS))]
    w = copy.conviction_weights(cp, px, reb)
    assert list(w) == ["S02", "S01", "S03"] and abs(sum(w.values()) - 1) < 1e-12   # S02 is in both books, so first
    assert copy.conviction_weights(cp, px, reb - pd.Timedelta(days=1)) == {}
    # pelosi: shares + calls on one day are one buy; held from the close after the filing until the sale is disclosed
    assert copy.pelosi_weights(cp, px, d[20]) == {}
    assert copy.pelosi_weights(cp, px, d[21]) == {"S05": 1.0}
    assert copy.pelosi_weights(cp, px, d[62]) == {"S05": 0.5, "S06": 0.5}
    assert copy.pelosi_weights(cp, px, d[71]) == {"S06": 1.0}
    assert copy.pelosi_weights(cp, px, d[62 + copy.PELOSI_HOLD]) == {}
    assert {"S01", "S02", "S03", "S04", "S05", "S06"} <= copy.tickers(cp, since="2000-01-01") and "SPY" not in copy.tickers(cp, "2000")


def test_copy_pots_step_and_replay():
    px = prices()
    cp = copy_data(px)
    st = {}
    live.step(st, px.loc[:px.index[100]], px.index[100], [], pd.DataFrame(), pd.DataFrame(), cp)
    assert st["pots"]["pelosi"][-1]["w"] == {"S06": 1.0} and st["pots"]["best_ideas"][-1]["w"]
    st2 = {}
    rep = live.step(st2, px, px.index[-1], [], pd.DataFrame(), pd.DataFrame())
    assert "pelosi" not in st2["pots"]                                     # no data: the pot waits
    assert rep["pelosi"].startswith("no filings")
    rp = live.replay(px, [], start="2019-03-01", cp=cp)
    assert {"best_ideas", "conviction", "pelosi"} <= set(rp.columns)
    s = live.replay_summary(rp)
    assert "pelosi" in s["corr_spy"]


def test_copy_load(tmp_path):
    d = tmp_path / "copy"
    (d / "13f").mkdir(parents=True)
    (d / "ptr").mkdir()
    (d / "13f" / "1.json").write_text(json.dumps({"cik": "1", "name": "A", "quarters": []}))
    (d / "cusips.json").write_text("{}")
    (d / "ptr" / "2024.json").write_text(json.dumps({"year": 2024, "docs": {
        "1": {"last": "Pelosi", "filed": "2024-01-05", "rows": [{"ticker": "nvda", "type": "P", "date": "2024-01-02"}]},
        "2": {"last": "Smith", "filed": "2024-01-05", "rows": [{"ticker": "X", "type": "P", "date": "2024-01-02"}]}}}))
    cp = copy.load(tmp_path)
    assert list(cp["pelosi"]["ticker"]) == ["NVDA"] and copy.has_data(cp)


def test_live_quote_of_an_open_session_is_dropped():
    px = prices(10)
    today = px.index[-1]
    ny = lambda h: (today + pd.Timedelta(hours=h)).tz_localize("America/New_York")  # noqa: E731
    assert cli.closed(px, ny(11)).index[-1] == px.index[-2]
    assert cli.closed(px, ny(17)).index[-1] == today


def btc_bars(n=400, seed=3, start="2026-08-01"):
    rng = np.random.default_rng(seed)
    c = 60000 * np.exp(np.cumsum(rng.normal(0.002, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range(start, periods=n, freq="4h")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999, "close": c}, index=idx)


def test_btc_rule_trades_breakouts_at_the_next_open():
    d = btc_bars()
    eq = crypto.run_rule(d, cost=0.0)
    hi = d.high.rolling(crypto.CHANNEL).max().shift()
    sma = d.close.rolling(crypto.TREND).mean()
    first = d.index[((d.close > hi) & (d.close > sma)).to_numpy()][0]
    j = d.index.get_loc(first)
    assert not eq["held"].iloc[j] and eq["after"].iloc[j] and eq["held"].iloc[j + 1]
    assert eq["equity"].iloc[j + 1] == pytest.approx(d.close.iloc[j + 1] / d.open.iloc[j + 1])
    assert (eq["equity"].iloc[: j + 1] == 1.0).all()
    assert crypto.run_rule(d)["equity"].iloc[-1] < eq["equity"].iloc[-1]       # costs bite


def test_btc_mark_bar_is_the_last_bar_closed_by_the_us_close():
    eq = crypto.run_rule(btc_bars())
    # 2026-09-10 16:00 New York = 20:00 UTC: the bar opening 16:00 UTC is the last one closed
    assert crypto.mark_bar(eq, pd.Timestamp("2026-09-10")) == pd.Timestamp("2026-09-10 16:00")
    assert crypto.mark_bar(eq, pd.Timestamp("2026-01-05")) is None


def test_btc_pot_steps_with_the_rule_equity():
    d = btc_bars()
    px = prices()
    st = {}
    days = [pd.Timestamp("2026-09-08"), pd.Timestamp("2026-09-09"), pd.Timestamp("2026-09-10")]
    for day in days:
        live.step(st, px, day, [], pd.DataFrame(), pd.DataFrame(), None, d)
    rows = st["pots"]["btc_donchian"]
    eq = crypto.run_rule(d, stop=stops.STOPS["btc_donchian"])["equity"]
    assert [r["date"] for r in rows] == ["2026-09-08", "2026-09-09", "2026-09-10"] and rows[0]["ret"] == 0.0
    b0, b2 = pd.Timestamp(rows[0]["bar"]), pd.Timestamp(rows[2]["bar"])
    assert rows[2]["index"] == pytest.approx(eq[b2] / eq[b0])
    assert "BTC" in site.position_text("btc_donchian", rows[-1], {}) or "cash" in site.position_text("btc_donchian", rows[-1], {})
    st2 = {}
    live.step(st2, px, days[0], [], pd.DataFrame(), pd.DataFrame(), None, None)
    assert "btc_donchian" not in st2["pots"]                 # no bars: the pot waits


def test_btc_vol_sized_pot_scales_the_same_signal():
    d = btc_bars()
    plain, sized = crypto.run_rule(d, cost=0.0), crypto.run_rule(d, cost=0.0, size=True)
    assert (plain["after"] == sized["after"]).all()                       # same signal, only the size differs
    w = crypto.vol_weights(d)
    assert ((w > 0) & (w <= crypto.VOL_CAP)).all()
    lr = np.log(d.close).diff()
    vol = np.sqrt((lr ** 2).rolling(crypto.VOL_DAYS * 6).sum() / crypto.VOL_DAYS)
    j = int(np.flatnonzero(crypto.us_close_bars(d.index) & vol.notna().to_numpy())[0])
    assert w[j] == pytest.approx(min(crypto.VOL_TARGET / vol.iloc[j], crypto.VOL_CAP))   # first size: no band yet
    k = j + 1 + int(np.argmax(sized["held"].to_numpy()[j + 1:]))
    if sized["held"].iloc[k] and sized["held"].iloc[k + 1] and w[k] == w[k - 1]:
        g = sized["equity"].iloc[k + 1] / sized["equity"].iloc[k] - 1
        assert g == pytest.approx(w[k] * (d.close.iloc[k + 1] / d.close.iloc[k] - 1))
    assert crypto.run_rule(d)["equity"].equals(crypto.run_rule(d, size=False)["equity"])
    px = prices()
    st = {}
    for day in [pd.Timestamp("2026-09-08"), pd.Timestamp("2026-09-09"), pd.Timestamp("2026-09-10")]:
        live.step(st, px, day, [], pd.DataFrame(), pd.DataFrame(), None, d)
    rows = st["pots"]["btc_donchian_vol"]
    eq = crypto.run_rule(d, stop=stops.STOPS["btc_donchian_vol"], size=True)
    b0, b2 = pd.Timestamp(rows[0]["bar"]), pd.Timestamp(rows[2]["bar"])
    assert rows[2]["index"] == pytest.approx(eq.equity[b2] / eq.equity[b0])
    if rows[-1]["w"]:
        assert rows[-1]["w"]["BTC"] == pytest.approx(eq.w[b2], abs=1e-4)
        assert "of the pot" in site.position_text("btc_donchian_vol", rows[-1], {}) or rows[-1]["w"]["BTC"] == 1.0


def test_pots_added_later_are_replayed_from_the_origin():
    px = prices()
    members = [c for c in px.columns if c.startswith("S")]
    o, d = px.index[-6], px.index[-1]
    earn = pd.DataFrame({"symbol": ["S01"], "date": [str((px.index[-4] - pd.Timedelta(days=1)).date())], "epsActual": [2.0], "epsEstimate": [1.0]})
    # stepped by hand, close by close, from the origin
    ref = {}
    for s in px.index[-6:]:
        live.step(ref, px.loc[:s], s, members, earn, pd.DataFrame(), origin=str(s.date()))
    # a state whose pots only started at the last session but one is rebuilt from the origin on the next run
    st = {}
    live.step(st, px.loc[:px.index[-2]], px.index[-2], members, earn, pd.DataFrame(), origin=str(px.index[-2].date()))
    rep = live.step(st, px, d, members, earn, pd.DataFrame(), origin=str(o.date()))
    assert rep["trend_replayed"] == f"replayed 5 sessions from {o.date()}" and st["start"] == str(o.date())
    for k in ("trend", "pead", "insider", "reversal"):
        rows = st["pots"][k]
        assert [r["date"] for r in rows] == [r["date"] for r in ref["pots"][k]]
        assert rows[-1]["index"] == pytest.approx(ref["pots"][k][-1]["index"])
        assert all(r.get("replayed") for r in rows[:-1]) and not rows[-1].get("replayed")
    assert st["events"]["pead"] == ref["events"]["pead"]
    # once a pot reaches back to the origin it is not rebuilt again
    assert not any(k.endswith("_replayed") for k in live.step(st, px, d, members, earn, pd.DataFrame(), origin=str(o.date())))
    out = site.page({"strategies": {"trend": {"name": "Trend following", "category": rules.LONG_TERM, "what": "", "position": ""}}}, st["pots"])
    assert f"replayed with the same rule up to the {px.index[-2].date()} close" in out


def ohlc(px, low_cut=None, high_pop=None, gap=None):
    """Daily bars around the closes; low_cut/high_pop/gap: {(date, ticker): fraction of the previous close}."""
    op, lo, hi = px.shift().fillna(px), px * 0.995, px * 1.005
    lo, hi = np.minimum(lo, op), np.maximum(hi, op)
    for (d, t), f in (low_cut or {}).items():
        lo.at[d, t] = px.shift().at[d, t] * f
    for (d, t), f in (high_pop or {}).items():
        hi.at[d, t] = px.shift().at[d, t] * f
    for (d, t), f in (gap or {}).items():
        op.at[d, t] = lo.at[d, t] = px.shift().at[d, t] * f
    return {"open": op, "low": lo, "high": hi}


def test_stop_sells_at_the_stop_or_the_gap_and_shorts_use_the_high():
    px = prices(30)
    d0, d1, d2 = px.index[10], px.index[11], px.index[12]
    a, b, c = "S00", "S01", "S02"
    bars = ohlc(px, low_cut={(d1, a): 0.90}, high_pop={(d1, b): 1.10}, gap={(d1, c): 0.85})
    w = {a: 0.5, b: -0.25, c: 0.25}
    r, hit = stops.held_return(w, px, bars, d0, d1, 0.08)
    p0 = px.loc[d0]
    want = 0.5 * -0.08 - 0.25 * 0.08 + 0.25 * -0.15
    assert sorted(hit) == [a, b, c] and r == pytest.approx(want)
    assert stops.held_return(w, px, bars, d0, d1, None) == (pytest.approx(rules.book_return(w, px, d0, d1)), [])
    # over two sessions the stop is checked against each previous close; a stopped position earns nothing after
    r2, hit2 = stops.held_return({a: 1.0}, px, bars, d0, d2, 0.08)
    assert hit2 == [a] and r2 == pytest.approx(-0.08)
    assert p0[a] > 0


def test_stopped_position_is_cash_at_the_close_and_bought_back():
    px = prices()
    members = [f"S{i:02d}" for i in range(40)]
    d0, d1 = px.index[-2], px.index[-1]
    st = {}
    live.step(st, px.loc[:d0], d0, members, pd.DataFrame(), pd.DataFrame(), origin=str(d0.date()))
    held = st["pots"]["reversal_stop"][-1]["w"]
    t = sorted(held)[0]
    bars = ohlc(px, low_cut={(d1, t): 0.80})
    rep = live.step(st, px, d1, members, pd.DataFrame(), pd.DataFrame(), origin=str(d0.date()), bars=bars)
    row = st["pots"]["reversal_stop"][-1]
    assert row["stopped"] == [t] and "stopped out" in rep["reversal_stop"]
    assert "stopped" not in st["pots"]["reversal"][-1]                  # the twin without a stop keeps holding
    plain = rules.book_return(held, px, d0, d1)
    lost = held[t] * (px.at[d1, t] / px.at[d0, t] - 1)
    rebuy = live.COST * rules.turnover({k: v for k, v in held.items() if k != t}, row["w"])     # back in at the close
    assert row["ret"] == pytest.approx(plain - lost + held[t] * -stops.REVERSAL_CAP - live.COST * held[t] - rebuy, abs=1e-12)


def test_btc_stop_sells_and_waits_for_the_us_close():
    d = btc_bars()
    base = crypto.run_rule(d, cost=0.0)
    j = int(np.argmax(base["held"].to_numpy())) + 2           # a bar while the rule holds BTC
    d2 = d.copy()
    d2.iloc[j, d2.columns.get_loc("low")] = d2.close.iloc[j - 1] * 0.5
    eq = crypto.run_rule(d2, cost=0.0, stop=0.06)
    assert eq["held"].iloc[j] and not eq["after"].iloc[j]
    mark = crypto.us_close_bars(d2.index)
    k = j + int(np.argmax(mark[j:]))                           # back in after the next US close, if the rule still wants it
    assert not eq["held"].iloc[j + 1: k + 1].any()
    assert eq["equity"].iloc[j] < base["equity"].iloc[j]
    assert crypto.run_rule(d, stop=None)["equity"].equals(crypto.run_rule(d)["equity"])


def test_yahoo_bars_are_adjusted_like_the_close():
    ts = [int(pd.Timestamp(f"2026-10-0{i} 20:00", tz="UTC").timestamp()) for i in (1, 2)]
    payload = {"chart": {"result": [{"timestamp": ts, "indicators": {
        "quote": [{"open": [10.0, 11.0], "low": [9.0, 10.0], "high": [11.0, 12.0], "close": [10.0, 11.5]}],
        "adjclose": [{"adjclose": [5.0, 5.75]}]}}]}}
    b = data.parse_yahoo_bars(payload)
    assert list(b["adj_low"]) == [4.5, 5.0] and list(b["adj_open"]) == [5.0, 5.5]


def test_stop_backtest_and_explain_run():
    px = prices()
    members = [f"S{i:02d}" for i in range(40)]
    res = stops.backtest(px, ohlc(px), members, str(px.index[300].date()), {"reversal": [0.0, 0.05], "trend": [0.0]}, live.COST)
    assert set(res) == {"reversal stop 0%", "reversal stop 5%", "trend stop 0%"}
    st = {}
    for s in px.index[-3:]:
        live.step(st, px.loc[:s], s, members, pd.DataFrame(), pd.DataFrame(), origin=str(px.index[-3].date()))
    ex = stops.explain(st, px, px.index[-1])
    assert "reversal_stop" in ex and len(ex["reversal"]["worst"]) == 5


def test_btc_tick_journals_a_trade_only_when_the_rule_flips(tmp_path):
    d = btc_bars()
    (tmp_path / "crypto").mkdir()
    d.to_csv(tmp_path / "crypto" / "btc_4h.csv", index_label="t")
    jf = tmp_path / "crypto" / "journal.json"
    eq = crypto.run_rule(d)
    flips = eq.index[eq["after"].ne(eq["after"].shift()) & (np.arange(len(eq)) > crypto.TREND)]
    b = flips[0]
    before = b - crypto.BAR                                      # last bar before the flip
    r = crypto.tick(tmp_path, jf, now=before + crypto.BAR, fetch=False)
    assert "journal started" in r["tick"] and r["held"] == bool(eq.at[before, "after"])
    r = crypto.tick(tmp_path, jf, now=b + crypto.BAR, price=(123.0, "test"), fetch=False)
    j = json.loads(jf.read_text())
    assert len(j["trades"]) == 1 and j["trades"][0]["price"] == 123.0 and j["trades"][0]["bar"] == str(b)
    assert j["trades"][0]["side"] == ("buy" if eq.at[b, "after"] else "sell")
    crypto.tick(tmp_path, jf, now=b + crypto.BAR + pd.Timedelta(minutes=30), price=(1.0, "test"), fetch=False)
    assert len(json.loads(jf.read_text())["trades"]) == 1        # same bar again: no new trade
    rows = crypto.journal_rows(j, d)
    assert rows[0]["rule_price"] == pytest.approx(d.at[b + crypto.BAR, "open"])
    html = site._btc_live(rows, j)
    assert "123.00" in html and "Rule fill" in html


def chain(d, spot, legs):
    """A Cboe-like chain: legs = {(expiry, strike, type): (bid, ask)}."""
    return pd.DataFrame([{"expiration": pd.Timestamp(x), "option_type": t, "strike": k, "bid": b, "ask": a, "iv": 0.5,
                          "open_interest": 1, "volume": 1} for (x, k, t), (b, a) in legs.items()])


def test_straddle_picks_atm_in_first_usable_expiry_and_sells_at_bid():
    from strats import straddle
    d = pd.Timestamp("2026-11-02")
    legs = {("2026-11-03", 100, "call"): (2.0, 2.1), ("2026-11-03", 100, "put"): (2.0, 2.1),     # expires tomorrow: skipped
            ("2026-11-06", 95, "call"): (6.0, 6.2), ("2026-11-06", 95, "put"): (1.0, 1.1),
            ("2026-11-06", 100, "call"): (3.0, 3.2), ("2026-11-06", 100, "put"): (2.9, 3.1)}
    s = straddle.pick_straddle(chain(d, 101, legs), 101.0, d)
    assert s["expiry"] == "2026-11-06" and s["strike"] == 100 and abs(s["ask"] - 6.3) < 1e-9
    wide = {k: (0.1, 3.0) for k in legs}
    assert straddle.pick_straddle(chain(d, 101, wide), 101.0, d) is None           # spread too wide to trade
    v, how = straddle.value_at_bid(s, chain(d, 110, {("2026-11-06", 100, "call"): (10.5, 10.7), ("2026-11-06", 100, "put"): (0.2, 0.3)}), 110.0)
    assert how == "bid" and abs(v - 10.7) < 1e-9
    v, how = straddle.value_at_bid(s, None, 92.0)
    assert how == "exercise value" and v == 8.0


def test_straddle_pot_steps_forward_only():
    from strats import straddle
    px = prices()
    members = [c for c in px.columns if c.startswith("S")]
    d0, d1 = px.index[-2], px.index[-1]
    ranked = pd.Series([0.3, 0.2], index=["S01", "S02"])
    exp = str((d1 + pd.Timedelta(days=7)).date())
    c0 = {t: (chain(d0, 100, {(exp, 100, "call"): (2.9, 3.0), (exp, 100, "put"): (2.9, 3.0)}), 100.0, "x") for t in ranked.index}
    st = {}
    live.step(st, px.loc[:d0], d0, members, pd.DataFrame(), pd.DataFrame(), straddle_in={"ranked": ranked, "chains": c0})
    row = st["pots"][straddle.KEY][0]
    assert set(row["straddles"]) == {"S01", "S02"} and abs(sum(row["w"].values()) - straddle.ALLOC) < 1e-9
    c1 = {"S01": (chain(d1, 108, {(exp, 100, "call"): (8.4, 8.6), (exp, 100, "put"): (0.0, 0.1)}), 108.0, "x"),
          "S02": (chain(d1, 100, {(exp, 100, "call"): (1.4, 1.5), (exp, 100, "put"): (1.4, 1.5)}), 100.0, "x")}
    live.step(st, px, d1, members, pd.DataFrame(), pd.DataFrame(), straddle_in={"ranked": ranked.iloc[:0], "chains": c1})
    rows = st["pots"][straddle.KEY]
    assert len(rows) == 2 and not rows[0].get("replayed")                         # never rebuilt from the origin
    want = straddle.ALLOC / 2 * (8.4 / 6.0 - 1) + straddle.ALLOC / 2 * (2.8 / 6.0 - 1)
    assert abs(rows[1]["ret"] - want) < 1e-9 and rows[1]["w"] == {}
    assert "straddles sold" in site._straddle_log(rows)


def test_news_pot_tilts_by_lean_and_sells_both_legs():
    from strats import straddle
    px = prices()
    members = [c for c in px.columns if c.startswith("S")]
    d0, d1 = px.index[-2], px.index[-1]
    ranked = pd.Series([0.3, 0.2], index=["S01", "S02"])
    exp = str((d1 + pd.Timedelta(days=7)).date())
    c0 = {t: (chain(d0, 100, {(exp, 100, "call"): (2.9, 3.0), (exp, 100, "put"): (2.9, 3.0)}), 100.0, "x") for t in ranked.index}
    leans = {"S01": {"lean": 0.6, "n": 9}, "S02": {"lean": 0.1, "n": 4}}
    st = {}
    live.step(st, px.loc[:d0], d0, members, pd.DataFrame(), pd.DataFrame(),
              straddle_in={"ranked": ranked, "chains": c0, "leans": leans})
    b = st["pots"][straddle.NEWS_KEY][0]["straddles"]
    assert (b["S01"]["calls"], b["S01"]["puts"], b["S01"]["ask"]) == (2, 1, 9.0)  # good news: 2 calls + 1 put
    assert (b["S02"]["calls"], b["S02"]["puts"]) == (1, 1)                          # weak lean: plain straddle
    assert "calls" not in st["pots"][straddle.KEY][0]["straddles"]["S01"]           # the plain pot is untouched
    c1 = {"S01": (chain(d1, 108, {(exp, 100, "call"): (8.4, 8.6), (exp, 100, "put"): (0.0, 0.1)}), 108.0, "x"),
          "S02": (chain(d1, 100, {(exp, 100, "call"): (1.4, 1.5), (exp, 100, "put"): (1.4, 1.5)}), 100.0, "x")}
    live.step(st, px, d1, members, pd.DataFrame(), pd.DataFrame(), straddle_in={"ranked": ranked.iloc[:0], "chains": c1, "leans": {}})
    rows = st["pots"][straddle.NEWS_KEY]
    want = straddle.ALLOC / 2 * (16.8 / 9.0 - 1) + straddle.ALLOC / 2 * (2.8 / 6.0 - 1)
    assert abs(rows[1]["ret"] - want) < 1e-9
    assert "2 + 1 (+0.6)" in site._straddle_log(rows)


def test_news_mask_hides_name_and_ticker():
    from strats import news
    assert news.mask("Intel's (INTC) shares jump as Intel beats; $INTC", "Intel", "INTC") == \
        "the company (the company) shares jump as the company beats; the company"


def cluc_equity(end="2026-11-20"):
    """A fake freqtrade equity capture every 5 minutes from just after START, with one coin held part of the time."""
    idx = pd.date_range(cluc.START + cluc.BAR, end, freq="5min")
    eq = pd.DataFrame({"equity": 1000 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 1e-4, len(idx))))}, index=idx)
    for b in cluc.BASES:
        eq[b] = 0.0
    eq.loc[idx.hour < 12, "SOL"] = 1 / 6
    return eq


def test_cluc_pot_marks_freqtrade_equity_at_each_us_close_from_origin():
    eq = cluc_equity()
    px = prices(tickers=["SPY"])
    px.index = pd.bdate_range("2026-10-01", periods=len(px))
    px = px.loc[:"2026-11-18"]
    st = {}
    live.step(st, px.loc[:"2026-11-17"], pd.Timestamp("2026-11-17"), [], pd.DataFrame(), pd.DataFrame(), cluc_eq=eq)
    rows = st["pots"]["cluc_basket"]
    assert rows[0]["date"] == live.ORIGIN and rows[0]["ret"] == 0.0 and rows[0]["replayed"]     # rebuilt from the origin
    live.step(st, px, pd.Timestamp("2026-11-18"), [], pd.DataFrame(), pd.DataFrame(), cluc_eq=eq)
    last = rows[-1]
    t = cluc.mark_time(pd.Timestamp("2026-11-18"))
    assert last["date"] == "2026-11-18" and pd.Timestamp(last["bar"]) == t == pd.Timestamp("2026-11-18 21:00")   # 16:00 New York
    assert last["index"] == pytest.approx(eq.at[t, "equity"] / cluc.WALLET)          # the daily returns chain to freqtrade's equity
    assert last["w"] == {} and "cash" in site.position_text("cluc_basket", last, {})
    st2 = {}
    live.step(st2, px, pd.Timestamp("2026-11-18"), [], pd.DataFrame(), pd.DataFrame(), cluc_eq=None)
    assert "cluc_basket" not in st2["pots"]                  # no equity yet: the pot waits


def test_cluc_mark_uses_only_captures_up_to_the_close():
    eq = cluc_equity("2026-10-21 03:00")
    assert cluc.mark(eq, pd.Timestamp("2026-10-16")) == cluc.START                     # before any capture: starting cash
    assert cluc.mark(eq, pd.Timestamp("2026-10-20")) == pd.Timestamp("2026-10-20 20:00")   # EDT
    assert cluc.mark(eq, pd.Timestamp("2026-10-21")) == eq.index[-1]                   # captures stop early: the last one
    rows = []
    cluc.step(rows, None, eq, pd.Timestamp("2026-10-16"), "2026-10-16")
    cluc.step(rows, rows[-1], eq, pd.Timestamp("2026-10-20"), "2026-10-20")
    assert rows[1]["ret"] == pytest.approx(eq.at[pd.Timestamp("2026-10-20 20:00"), "equity"] / 1000 - 1)



def _cw_market(S, now, iv=0.5, bid_mult=1.0):
    from strats import callwing
    exp = (now + pd.Timedelta(days=30)).normalize() + pd.Timedelta(hours=8)
    ks = np.arange(0.9, 1.75, 0.05) * S
    T = (exp - now) / pd.Timedelta(days=365)
    px = callwing.black(S, ks, T, iv)[0] / S
    ch = pd.DataFrame({"instrument_name": [f"BTC-X-{k:.0f}-C" for k in ks], "exp": exp, "K": ks, "type": "call",
                       "bid_price": px * 0.95 * bid_mult, "ask_price": px * 1.05 * bid_mult, "mark_price": px * bid_mult,
                       "mark_iv": iv * 100, "underlying_price": S})
    return {"chain": ch, "index": S, "deliveries": {}, "time": now}


def test_callwing_gate_sizes_and_settles():
    from strats import callwing
    sig = {"f30": 0.30 ** 2, "jp": {"lam": 18.0, "muJ": 0.0, "sJ": 0.06}}
    rows = []
    now = pd.Timestamp("2027-01-04 21:40")
    callwing.step(rows, None, now.normalize(), "2027-01-04", _cw_market(50000, now, iv=0.6), sig)   # IV 60% vs forecast 30%: sells
    r0 = rows[-1]
    assert r0["entry"]["sell"] and len(r0["tranches"]) == 1
    assert r0["hedge_btc"] > 0 and abs(r0["value"] - 1000) < 20          # sold at the bid, marked at the ask: a small loss
    # gate off when the calls are cheap against the forecast
    rows2 = []
    callwing.step(rows2, None, now.normalize(), "2027-01-04", _cw_market(50000, now, iv=0.2), sig)
    assert not rows2[-1]["entry"]["sell"] and not rows2[-1]["tranches"]
    # expiry: BTC unchanged, calls expire worthless; the premium is kept
    later = now + pd.Timedelta(days=31)
    m = _cw_market(50000, later, iv=0.6, bid_mult=0.0)
    m["deliveries"] = {r0["tranches"][0]["expiry"][:10]: 50000.0}
    callwing.step(rows, r0, later.normalize(), "2027-02-04", m, None)
    r1 = rows[-1]
    assert not r1["tranches"] and len(r1["closed"]) == 1 and r1["closed"][0]["paid"] == 0
    assert r1["value"] > 1000 and r1["hedge_btc"] == 0
    assert "In cash" in callwing.position_text(r1)
