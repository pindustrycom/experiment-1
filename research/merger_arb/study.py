"""Merger arbitrage on S&P 500 takeover targets, 2009-2026: find the deals, backtest buying them, test the result.

Paper research only. Inputs (merger-arb-data release, unpacked into DATA): filings.csv, fts_hits.csv, ciks_extra.csv,
tickers.csv, partner_prices.csv, funds.csv, wiki_changes.csv; plus the S&P 500 price panel (sp500-data, point in time,
dead companies included) as PANEL.pkl (adj = adjusted closes, date x ticker) and membership_intervals.parquet.

Deals
  * A company is a candidate while it is in the S&P 500 (+-30 days). Its merger paperwork comes from two places: the
    EDGAR form index (PREM14A, DEFM14A, PREM14C, DEFM14C, SC 14D9, SC 13E3, SC TO-T filed under it) and EDGAR full-text
    search (425, S-4, SC TO-T and amendments that name it with another company, which gives the deal partner).
    Filings less than a year apart are one episode.
  * Announcement day = the largest abnormal return (stock - beta x SPY, beta from the past year) from 130 trading days
    before the episode's first filing to 3 days after it.
  * Roles: a 425 / SC TO-T header lists the subject company (the target) first and the filer after it, so the company
    is the target when it is listed first and a buyer otherwise. SC 14D9, SC 13E3 and 14C are target-only forms.
    A merger proxy (PREM14A/DEFM14A) can be either side; it is ignored when the company is a buyer within 180 days.
  * Takeover target if it has a target-side filing and the jump is >= 5% (a premium), or only a merger proxy and the
    jump is >= 10%.
  * Stock deal if a 425/S-4 names it as the subject; the partner on those filings (if we have its prices) is the
    acquirer and is shorted. Otherwise a cash deal.
  * Outcome from prices only: stopped trading within 2 years = completed; still trading = broken, or pending if the
    announcement is under a year old.

Trades (no look-ahead: everything known at the close it trades on)
  * Buy the target at the close of the day after the announcement (the jump day itself is not tradeable).
  * Stock deals: short the acquirer, hedge = slope of the target's daily returns on the acquirer's over the days
    since entry (0.7 before 5 days are in), clipped to 0..1.2. Borrow 0.5%/yr on the short, no rebate.
  * Exit at the last trade before delisting (the deal consideration), after 504 trading days, or at the data end.
    Variant "stop": also exit after an abnormal day of -8% or worse (deal news gone bad).
  * Portfolio: each open deal gets 1/max(open deals, 10) of capital; the rest earns T-bills. Costs 10 bp per side per
    leg (Sharma ch.3: ~5 bp for S&P 500 names, doubled for event-day liquidity); a 25 bp variant too.

Tests (Holm across these and the fund tests): excess return over T-bills > 0, alpha vs SPY > 0 (Newey-West, monthly).

    python study.py DATA PANEL.pkl MEMBERSHIP.parquet CIKS.csv OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from funds import FUNDS, monthly, stats

TARGET_FORMS = {"PREM14A", "DEFM14A", "PREM14C", "DEFM14C", "SC 14D9", "SC 13E3", "SC TO-T"}
TARGET_ONLY = {"SC 14D9", "SC 13E3", "PREM14C", "DEFM14C"}
LOOKBACK, GAP_DAYS, MAX_HOLD = 130, 365, 504
MIN_JUMP, MIN_JUMP_PROXY = 0.05, 0.10
CONFIRM, MAX_PIN = 20, 0.5


def abnormal(adj: pd.DataFrame, spy: pd.Series) -> pd.DataFrame:
    r = adj.pct_change(fill_method=None)
    m = spy.pct_change()
    beta = r.rolling(250, min_periods=120).cov(m).div(m.rolling(250, min_periods=120).var(), axis=0)
    return r - beta.shift(1).clip(0, 3).fillna(1.0).mul(m, axis=0)


def load_filings(data: Path, ck: pd.DataFrame, iv: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_csv(data / "filings.csv", parse_dates=["date"])
    f = f[f["form"].isin(TARGET_FORMS - {"SC TO-T"})][["cik", "date", "form"]].assign(partners="")
    f["role"] = np.where(f["form"].isin(TARGET_ONLY), "target", "either")
    h = pd.read_csv(data / "fts_hits.csv", parse_dates=["date"]).dropna(subset=["ciks"])
    h["form"] = h["form"].astype(str).str.replace("/A", "", regex=False)
    h["partners"] = [",".join(str(int(x)) for x in s.split("|") if x and int(x) != c) for c, s in zip(h["cik"], h["ciks"])]
    # the filing header lists the subject company (the target) first, then whoever filed it
    h["role"] = ["target" if int(s.split("|")[0]) == c else "acquirer" for c, s in zip(h["cik"], h["ciks"])]
    h = h[(h["partners"] != "") & h["form"].isin(["425", "S-4", "SC TO-T"])][["cik", "date", "form", "partners", "role"]]
    h = h[(h["role"] == "target") | (h["form"] != "S-4")]
    allf = pd.concat([f, h]).merge(ck, on="cik")
    allf = allf.merge(iv, on="ticker")
    keep = (allf["date"] >= allf["start"] - pd.Timedelta(days=30)) & (allf["date"] <= allf["end"] + pd.Timedelta(days=30))
    return allf[keep].sort_values(["ticker", "date"])


def pinned(adj: pd.DataFrame, t: str, acq: str | None, ia: int) -> float:
    """Volatility over the CONFIRM days after the announcement over the 60 days before it. A cash target's price is
    pinned to the offer; a stock target moves with its acquirer, so the residual after the acquirer counts (lower of
    the two). Low = the market prices the deal as likely to close."""
    r = adj[t].pct_change(fill_method=None)
    pre = r.iloc[max(ia - 60, 0):ia].std()
    post = r.iloc[ia + 1:ia + 1 + CONFIRM]
    if not pre > 0 or post.notna().sum() < 10:
        return np.nan
    out = post.std() / pre
    if acq is not None and acq in adj.columns:
        a = adj[acq].pct_change(fill_method=None).iloc[ia + 1:ia + 1 + CONFIRM]
        m = post.notna() & a.notna()
        if m.sum() >= 10 and a[m].var() > 0:
            b = np.cov(a[m], post[m])[0, 1] / a[m].var()
            out = min(out, (post[m] - b * a[m]).std() / pre)
    return float(out)


def find_deals(fil: pd.DataFrame, adj: pd.DataFrame, ab: pd.DataFrame, pprice: dict) -> pd.DataFrame:
    days = adj.index
    rows = []
    for t, g in fil.groupby("ticker"):
        if t not in adj.columns:
            continue
        buys = g[g["role"] == "acquirer"]["date"].values
        if len(buys):
            near = [(np.abs((buys - d).astype("timedelta64[D]").astype(int)) <= 180).any() for d in g["date"].values]
            g = g[(g["role"] == "target") | ((g["role"] == "either") & ~np.array(near))]
        else:
            g = g[g["role"] != "acquirer"]
        if g.empty:
            continue
        eps, cur = [], []
        for r in g.itertuples(index=False):
            if cur and (r.date - cur[-1].date).days > GAP_DAYS:
                eps.append(cur)
                cur = []
            cur.append(r)
        eps.append(cur)
        s = adj[t]
        for e in eps:
            first = e[0].date
            i1 = days.searchsorted(first)
            if i1 >= len(days):
                continue
            w = ab[t].iloc[max(i1 - LOOKBACK, 0):min(i1 + 3, len(days) - 1) + 1].dropna()
            if w.empty:
                continue
            a = w.idxmax()
            ia, jump = days.get_loc(a), float(w.max())
            forms = {x.form for x in e}
            roles = {x.role for x in e}
            partners = sorted({p for x in e if x.role == "target" for p in str(x.partners).split(",") if p})
            stockish = any(x.role == "target" and x.form in ("425", "S-4") for x in e)
            acq, n_seen = None, {}
            for x in e:
                if x.role == "target" and x.form in ("425", "S-4"):
                    for p in str(x.partners).split(","):
                        ps = pprice.get(int(p)) if p else None
                        if ps and ps in adj.columns and ps != t:
                            n_seen[ps] = n_seen.get(ps, 0) + 1
            if n_seen:
                acq = max(n_seen, key=n_seen.get)
            vr = pinned(adj, t, acq, ia)
            if "target" in roles:
                target = jump >= MIN_JUMP
            else:  # merger proxy only (no buyer-side filing within 180 days): needs a takeover-size jump
                target = jump >= MIN_JUMP_PROXY
            last = s.last_valid_index()
            rows.append({"ticker": t, "first_filing": first.date(), "announce": a.date(), "jump_abn": round(jump, 4),
                         "forms": ",".join(sorted(forms)), "roles": ",".join(sorted(roles)), "n_partners": len(partners), "acquirer": acq,
                         "stock_component": stockish,
                         "vol_ratio": round(vr, 3) if np.isfinite(vr) else np.nan,
                         "target": target,
                         "last_trade": last.date(), "days_to_last": days.get_loc(last) - ia})
    d = pd.DataFrame(rows)
    d = d[d["target"]].drop_duplicates(["ticker", "announce"]).copy()
    end = days[-1]
    gone = pd.to_datetime(d["last_trade"]) < end - pd.Timedelta(days=7)
    young = pd.to_datetime(d["announce"]) > end - pd.Timedelta(days=365)
    d["outcome"] = np.where(gone & (d["days_to_last"] <= MAX_HOLD), "completed",
                            np.where(gone, "delisted_late", np.where(young, "pending", "broken")))
    d["type"] = np.where(d["stock_component"], "stock", "cash")
    d["confirmed"] = d["vol_ratio"] <= MAX_PIN
    return d.sort_values("announce").reset_index(drop=True)


def backtest(deals: pd.DataFrame, adj: pd.DataFrame, ab: pd.DataFrame, rf_d: pd.Series, *, hedge: bool = True,
             stop: bool = False, cost: float = 0.0010, only: str | None = None, confirmed: bool = True, slots: int = 10,
             start: str = "2009-06-01") -> tuple[pd.Series, pd.DataFrame]:
    days = adj.index[adj.index >= start]
    r = adj.pct_change(fill_method=None)
    pos = []  # open positions
    trades = []
    sched = {}
    for d in deals.itertuples(index=False):
        if (only and d.type != only) or (confirmed and not d.confirmed):
            continue
        ia = adj.index.get_loc(pd.Timestamp(d.announce))
        lag = 1 + CONFIRM if confirmed else 1  # a confirmed deal is only known once the CONFIRM days are over
        if ia + lag < len(adj.index) and adj[d.ticker].iloc[ia + lag:].notna().sum() > 1:
            sched.setdefault(adj.index[ia + lag], []).append(d)
    port = []
    for day in days:
        # returns of positions held from yesterday's close
        n = len(pos)
        w = 1.0 / max(n, slots) if n else 0.0
        ret, exits = 0.0, []
        for p in pos:
            rt = r.at[day, p["t"]]
            last = p["last"]
            if not np.isfinite(rt):
                rt = 0.0
            leg = rt
            if p["acq"] and hedge:
                ra = r.at[day, p["acq"]] if p["acq"] in r.columns else np.nan
                ra = 0.0 if not np.isfinite(ra) else ra
                leg = rt - p["h"] * ra - p["h"] * 0.005 / 252
                p["xs"].append(ra)
                p["ys"].append(rt)
                if len(p["xs"]) >= 5:
                    x, y = np.array(p["xs"][-60:]), np.array(p["ys"][-60:])
                    v = x.var()
                    p["h"] = float(np.clip((np.cov(x, y, bias=True)[0, 1] / v) if v > 0 else 0.7, 0, 1.2))
            p["eq"] *= 1 + leg
            ret += w * leg
            p["age"] += 1
            done = day >= last or p["age"] >= MAX_HOLD or day == days[-1]
            if stop and np.isfinite(ab.at[day, p["t"]]) and ab.at[day, p["t"]] <= -0.08:
                done = True
            if done:
                exits.append(p)
        ret += (1 - w * n) * rf_d.get(day, 0.0)
        for p in exits:
            legs = 2 if (p["acq"] and hedge) else 1
            ret -= w * cost * legs
            pos.remove(p)
            trades.append({"ticker": p["t"], "type": p["type"], "outcome": p["outcome"], "entry": p["entry"].date(), "exit": day.date(),
                           "days": p["age"], "ret": p["eq"] * (1 - cost * legs) ** 2 - 1})
        for d in sched.get(day, []):
            if d.ticker in [p["t"] for p in pos]:
                continue
            acq = d.acquirer if isinstance(d.acquirer, str) else None
            pos.append({"t": d.ticker, "acq": acq, "h": 0.7, "xs": [], "ys": [], "eq": 1.0, "age": 0, "entry": day,
                        "last": adj[d.ticker].last_valid_index(), "type": d.type, "outcome": d.outcome})
            n2 = len(pos)
            ret -= (1.0 / max(n2, slots)) * cost * (2 if (acq and hedge) else 1)
        port.append((day, ret, len(pos)))
    s = pd.DataFrame(port, columns=["date", "ret", "open"]).set_index("date")
    return s, pd.DataFrame(trades)


def to_monthly_prices(daily: pd.Series) -> pd.Series:
    return (1 + daily).cumprod()


def main(data: str, panel: str, membership: str, ciks: str, out: str) -> None:
    data, outp = Path(data), Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    adj = pd.read_pickle(panel)["adj"]
    iv = pd.read_parquet(membership)
    iv["start"] = pd.to_datetime(iv["start"])
    iv["end"] = pd.to_datetime(iv["end"]).fillna(pd.Timestamp("2100-01-01"))
    ck = pd.read_csv(ciks)
    extra = pd.read_csv(data / "ciks_extra.csv")[["ticker", "cik"]]
    ck = pd.concat([ck, extra]).drop_duplicates()
    pp = pd.read_csv(data / "partner_prices.csv", index_col=0, parse_dates=True)
    tk = pd.read_csv(data / "tickers.csv").drop_duplicates("cik")
    adj = adj.join(pp[[c for c in pp.columns if c not in adj.columns]].reindex(adj.index), how="left")
    pprice = {}
    for c, t in zip(tk["cik"], tk["ticker"].astype(str).str.replace(".", "-", regex=False)):
        if t in adj.columns:
            pprice[int(c)] = t
    for c, t in zip(ck["cik"], ck["ticker"]):
        pprice[int(c)] = t
    ab = abnormal(adj, adj["SPY"])
    fil = load_filings(data, ck, iv)
    deals = find_deals(fil, adj, ab, pprice)
    deals.to_csv(outp / "deals.csv", index=False)

    # recall check: Wikipedia removals 2010-2025 whose reason says the company was acquired
    w = pd.read_csv(data / "wiki_changes.csv")
    w["date"] = pd.to_datetime(w["Effective Date"], errors="coerce", format="mixed")
    acqd = w[(w["date"] >= "2010-01-01") & w["Reason"].astype(str).str.contains("acqui", case=False)]
    found = set(t.split("-")[0] for t in deals["ticker"])
    recall = {"wiki_acquired_removals": int(len(acqd)), "found": int(acqd["Removed_Ticker"].isin(found).sum())}

    px = pd.read_csv(data / "funds.csv", index_col=0, parse_dates=True)
    rf_d = (px["^IRX"] / 100 / 252).shift(1).reindex(adj.index).ffill().fillna(0)
    variants = {
        "hedged_10bp": dict(), "unhedged_10bp": dict(hedge=False), "hedged_25bp": dict(cost=0.0025),
        "hedged_stop": dict(stop=True), "cash_only": dict(only="cash"), "deals_only_1slot": dict(slots=1),
        "deals_only_unhedged": dict(slots=1, hedge=False), "unconfirmed_day1": dict(confirmed=False),
    }
    res, curves, mr = {}, {}, {}
    rm, rf_m = monthly(px)
    for k, kw in variants.items():
        s, tr = backtest(deals, adj, ab, rf_d, **kw)
        curves[k] = s["ret"]
        if k == "hedged_10bp":
            tr.to_csv(outp / "trades.csv", index=False)
            s.to_csv(outp / "daily.csv")
        eq = to_monthly_prices(s["ret"]).resample("ME").last()
        mr[k] = eq.pct_change().dropna()
        st = stats(mr[k], rf_m, rm["SPY"])
        st["avg_open"] = round(float(s["open"].mean()), 1)
        st["deals_traded"] = int(len(tr))
        if len(tr):
            st["per_deal"] = {o: {"n": int(len(g)), "mean": round(float(g["ret"].mean()), 4), "median": round(float(g["ret"].median()), 4),
                                  "days": int(g["days"].median())} for o, g in tr.groupby("outcome")}
            st["hit_rate"] = round(float((tr["ret"] > 0).mean()), 3)
        res[k] = st
    fund = {f: stats(rm[f], rf_m, rm["SPY"]) for f in FUNDS}
    names, pv = [], []
    for k in variants:
        for kind in ["excess", "alpha"]:
            names.append(f"{k}:{kind}")
            pv.append(res[k][f"{kind}_p"] / 2 if res[k][f"{kind}_t"] > 0 else 1 - res[k][f"{kind}_p"] / 2)
    for f in FUNDS:
        for kind in ["excess", "alpha"]:
            names.append(f"{f}:{kind}")
            pv.append(fund[f][f"{kind}_p"] / 2 if fund[f][f"{kind}_t"] > 0 else 1 - fund[f][f"{kind}_p"] / 2)
    holm = multipletests(pv, method="holm")[1]
    tests = {n: {"p_one_sided": round(float(p), 4), "holm": round(float(h), 4)} for n, p, h in zip(names, pv, holm)}
    # yearly, broken deals and the 2020 crash
    daily = pd.DataFrame(curves)
    yearly = {k: {str(y): round(float((1 + g).prod() - 1), 4) for y, g in daily[k].groupby(daily.index.year)} for k in daily}
    spy = adj["SPY"].pct_change().reindex(daily.index)
    yearly["SPY"] = {str(y): round(float((1 + g).prod() - 1), 4) for y, g in spy.groupby(spy.index.year)}
    yearly["T-bills"] = {str(y): round(float((1 + g).prod() - 1), 4) for y, g in rf_d.reindex(daily.index).groupby(daily.index.year)}
    summary = {"deals": {"n": int(len(deals)), "by_outcome": deals["outcome"].value_counts().to_dict(),
                         "by_type": deals["type"].value_counts().to_dict(), "recall": recall},
               "backtest": res, "funds": fund, "tests": tests, "yearly": yearly}
    json.dump(summary, open(outp / "results.json", "w"), indent=1, default=str)
    daily.to_csv(outp / "variants_daily.csv")
    print(json.dumps(summary["deals"], default=str))
    cols = ["cagr", "spy_cagr", "tbill_cagr", "vol", "sharpe", "spy_sharpe", "max_dd", "alpha_pa", "alpha_t", "beta", "beta_up",
            "beta_down", "avg_open", "deals_traded", "hit_rate"]
    print(pd.DataFrame(res).T[cols].to_string())
    for k in ["hedged_10bp"]:
        print(k, json.dumps(res[k].get("per_deal")))
    print(pd.DataFrame(tests).T.sort_values("holm").to_string())


if __name__ == "__main__":
    main(*sys.argv[1:6])
