"""The strategy pots' page and data files, published under /strategies/ by pages.yml:
  data/daily.csv     one row per session: each pot's return (fraction, after costs); read by experiments/hub/portfolio.py
  data/summary.json  each pot's current positions in words, and the replay results
  index.html         one section per pot, grouped long-term / short-term
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from . import callwing, cluc, crypto, rules, straddle

e = html.escape
CSS = """
*{box-sizing:border-box}body{margin:0;background:#000;color:#f5f5f7;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:0 16px}main.wrap{padding-top:22px;padding-bottom:40px}h1{font-size:28px;margin:0 0 4px}
h2{font-size:22px;margin:30px 0 10px}h3{font-size:18px;margin:0 0 4px}.muted{color:#98989f}.small{font-size:13px}
.panel{border-radius:20px;padding:16px 18px;margin:12px 0}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin:10px 0}
.stat{border-radius:14px;padding:8px 10px}.stat .k{font-size:12px;color:#98989f}.stat .v{font-size:18px;font-weight:650}
.pos{color:#30d158}.neg{color:#ff453a}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;padding:4px 6px;border-bottom:1px solid rgba(255,255,255,.08)}
th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}
"""


def pct(v: float | None, sign: bool = True, digits: int = 1) -> str:
    if v is None:
        return "–"
    cls = "pos" if v > 0.00005 else "neg" if v < -0.00005 else ""
    return f'<span class="{cls}">{v:+.{digits}%}</span>' if sign else f"{v:.{digits}%}"


def position_text(key: str, row: dict | None, events: dict) -> str:
    if key in crypto.KEYS:
        return crypto.position_text(row)
    if key in cluc.KEYS:
        return cluc.position_text(row)
    if key in straddle.KEYS:
        return straddle.position_text(row)
    if key in callwing.KEYS:
        return callwing.position_text(row)
    if not row:
        return "No positions yet: the first book is formed after the next close."
    w = row["w"]
    if not w:
        return f"In cash after the {row['date']} close: nothing qualifies."
    inv = sum(abs(x) for x in w.values())
    if key == "trend":
        legs = sorted(w.items(), key=lambda kv: -abs(kv[1]))
        return f"From the {row['date']} close: " + ", ".join(f"{'long' if x > 0 else 'short'} {t} {abs(x):.0%}" for t, x in legs)
    names = sorted(w)
    left = events.get(key, {})
    tail = "" if key.startswith("reversal") else f"; next to leave: {min(left, key=left.get)} in {min(left.values())} sessions" if left else ""
    return (f"From the {row['date']} close: {len(names)} stocks, {inv:.0%} invested, the rest in cash: "
            + ", ".join(names[:25]) + (" …" if len(names) > 25 else "") + tail)


def write(out: Path, state: dict, summary_replay: dict | None, info: dict, btc_trades: list[dict] | None = None,
          btc_journal: dict | None = None, cluc_trades: dict | None = None) -> dict:
    (out / "data").mkdir(parents=True, exist_ok=True)
    pots = state.get("pots", {})
    dates = sorted({r["date"] for rows in pots.values() for r in rows})
    by = {k: {r["date"]: r["ret"] for r in rows} for k, rows in pots.items()}
    with (out / "data" / "daily.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["date", *rules.STRATEGIES])
        for d in dates:
            wr.writerow([d, *(f"{by.get(k, {}).get(d):.8f}" if d in by.get(k, {}) else "" for k in rules.STRATEGIES)])
    summary = {"start": state.get("start"), "last": dates[-1] if dates else None, "info": info,
               "strategies": {k: {"name": n, "category": c, "what": w,
                                  "position": position_text(k, (pots.get(k) or [None])[-1], state.get("events", {}))}
                              for k, (n, c, w) in rules.STRATEGIES.items()},
               "replay": summary_replay}
    (out / "data" / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "index.html").write_text(page(summary, pots, _btc_live(btc_trades or [], btc_journal), _cluc_log(cluc_trades)))
    return {"sessions": len(dates), "last": summary["last"]}


def _replay_block(key: str, rp: dict | None) -> str:
    if key == crypto.KEY:
        return ('<p class="small muted">Backtest January 2019 to September 2026 (research/github_bots, Binance 4-hour bars): '
                '+52.2% a year, Sharpe 1.28, worst drop -50%, against holding BTC +49.5%, 0.97, -77% at 10 bp a side; '
                '+45.2% and Sharpe 1.15 at the 25 bp this pot pays. In BTC about 44% of the time.</p>')
    if key == crypto.VOL_KEY:
        return ('<p class="small muted">Backtest January 2019 to October 2026 with this pot\'s rules (Binance 4-hour bars, 25 bp a side, '
                '6% daily stop): +53.8% a year, Sharpe 1.31, worst drop -40%, against the plain breakout pot +36.2%, 1.00, -50%. '
                'From 2021: +18.7% a year against +7.6% (research/btc_ssm, round 2). Average size while in BTC is about 1x; '
                'it holds up to 2x in calm stretches and as little as a third in wild ones.</p>')
    if key == cluc.KEY:
        return ('<p class="small muted">Out-of-sample backtest January 2023 to October 2026 (research/bot_edge; the strategy file '
                'has not changed since December 2022), same 12 coins, 6 slots, 10 bp a side: +21.7% a year, Sharpe 1.64, worst '
                'drop -11.7%, against holding the 12 coins equally +24.1%, 0.66, -68.6%. In coins about a fifth of the time; it '
                'beat 20,000 random-timing shuffles (z 8.8) in both halves. The five best days gave a quarter of the profit, '
                'mostly crash rebounds where fills at the next 5-minute open are the least certain.</p>')
    if key == "reversal_stop":
        return ('<p class="small muted">Replay 2019 to October 2026 with the 5% stop (research/stop_losses): +22.4% a year '
                'against +28.1% without it; days below -5% fell from 23 to 11, worst day -17% (overnight gaps) against -24%.</p>')
    if not rp or key not in rp or not rp[key]:
        if key in ("pead", "insider"):
            return '<p class="muted small">No replay: the free data does not reach back far enough for earnings and insider events, so this pot is tested forward only.</p>'
        return '<p class="muted small">The replay appears after the first run.</p>'
    s, spy = rp[key], rp.get("SPY") or {}
    years = sorted(s.get("years", {}))
    yt = ("<div class=\"scroll\"><table><tr><th>Year</th>" + "".join(f"<th>{y}</th>" for y in years) + "</tr>"
          f"<tr><td>{e(rules.STRATEGIES[key][0])}</td>" + "".join(f"<td>{pct(s['years'][y])}</td>" for y in years) + "</tr>"
          "<tr><td>SPY</td>" + "".join(f"<td>{pct(spy.get('years', {}).get(y))}</td>" for y in years) + "</tr></table></div>")
    note = {"reversal": " Uses today's S&P 500 members, so it looks better than it really was.",
            "best_ideas": " The 23 funds were picked because they are famous today, which flatters it; most of the gain is Scion's GameStop in 2020-21.",
            "conviction": " The funds were picked because they are famous today, which flatters it.",
            "pelosi": " Pelosi was picked because her record is famous today; about 60 buys, mostly big tech, and she trades calls, we copy with shares.",
            }.get(key, "")
    return (f'<p class="small muted">Replay {e(rp["from"])} to {e(rp["to"])}, same rule, 1 bp per side.{note}</p><div class="stats">'
            f'<div class="stat"><div class="k">Per year</div><div class="v">{pct(s["cagr"])}</div></div>'
            f'<div class="stat"><div class="k">SPY per year</div><div class="v">{pct(spy.get("cagr"))}</div></div>'
            f'<div class="stat"><div class="k">Sharpe (SPY)</div><div class="v">{s["sharpe"]:.2f} ({spy.get("sharpe", 0):.2f})</div></div>'
            f'<div class="stat"><div class="k">Worst drop (SPY)</div><div class="v">{pct(s["max_dd"])} ({pct(spy.get("max_dd"))})</div></div>'
            f'<div class="stat"><div class="k">Correlation with SPY</div><div class="v">{rp["corr_spy"][key]:+.2f}</div></div></div>{yt}')


def _btc_live(trades: list[dict], journal: dict | None) -> str:
    """The 4-hour run's journal: when each trade was placed and at what price, against the rule's fill."""
    if not journal:
        return '<p class="small muted">Live 4-hour runs start with the next scheduled run (every 4 hours, every day).</p>'
    runs = journal.get("runs") or []
    head = (f'<p class="small">Checked every 4 hours, every day; last check {e(runs[-1]["at"])} UTC'
            f'{", holding BTC" if runs[-1]["held"] else ", in cash"}.</p>') if runs else ""
    if not trades:
        start = journal.get("start") or {}
        return head + f'<p class="small muted">No live trades yet (journal started {e(start.get("at", "?"))} UTC).</p>'
    rows = "".join(f'<tr><td>{e(t["at"])}</td><td>{e(t["side"])}</td><td>{t["price"]:,.2f}</td>'
                   f'<td>{"–" if t.get("rule_price") is None else f"{t['rule_price']:,.2f}"}</td>'
                   f'<td>{"–" if t.get("gap") is None else f"{t['gap']:+.2%}"}</td></tr>' for t in trades)
    return (head + '<div class="scroll"><table><tr><th>Placed (UTC)</th><th>Side</th><th>Live price</th>'
            '<th>Rule fill (next bar open)</th><th>Difference</th></tr>' + rows + "</table></div>"
            '<p class="small muted">The pot is valued on the rule\'s fills; the difference column shows what placing the trade at the live run cost or saved.</p>')


def _tilt_cell(t: dict) -> str:
    c = f'{t.get("calls", 1)} + {t.get("puts", 1)}'
    return c + ("" if t.get("lean") is None else f' ({t["lean"]:+.1f})')


def _straddle_log(rows: list[dict]) -> str:
    """Every straddle sold so far: what it cost against the stock's price, how far the stock moved, and the result."""
    done = [dict(t, sold=r["date"]) for r in rows for t in r.get("closed") or []]
    if not done:
        return '<p class="small muted">No straddles sold yet: the first ones are sold at the close after they are bought.</p>'
    wins = sum(t["ret"] > 0 for t in done)
    avg = sum(t["ret"] for t in done) / len(done)
    body = "".join(f'<tr><td>{e(t["sold"])}</td><td>{e(t["ticker"])}</td><td>{t["strike"]:g} ({e(t["expiry"])})</td>'
                   f'<td>{t["implied_move"]:.1%}</td><td>{"–" if t.get("stock_move") is None else f"{t['stock_move']:+.1%}"}</td>'
                   f'<td>{t["p8"]:.0%}</td><td>{_tilt_cell(t)}</td><td>{t["ret"]:+.0%}</td></tr>' for t in reversed(done[-60:]))
    return (f'<p class="small">{len(done)} straddles sold, {wins} at a profit; average {avg:+.1%} each on its cost.</p>'
            '<div class="scroll"><table><tr><th>Sold</th><th>Stock</th><th>Strike (expiry)</th><th>Cost, % of stock</th>'
            '<th>Stock move</th><th>Flag P(8%)</th><th>Calls + puts (news lean)</th><th>Straddle</th></tr>' + body + "</table></div>"
            '<p class="small muted">A straddle wins when the stock moves more than its cost in either direction. Bought at the '
            'ask after the close, sold at the bid the next close (Cboe delayed quotes); a leg with no bid counts at its exercise value.</p>')


def _callwing_log(rows: list[dict]) -> str:
    done = [c for r in rows for c in r.get("closed", []) if "paid" in c]
    days = [r for r in rows if r.get("entry")]
    sold = sum(1 for r in days if r["entry"].get("sell"))
    head = (f'<p class="small">{len(days)} closes checked, calls sold on {sold}; {len(done)} tranches settled.</p>')
    if not done:
        return head + '<p class="small muted">Tranches settle about 30 days after they are sold, at Deribit\'s delivery price.</p>'
    body = "".join(f'<tr><td>{e(c["entry"])}</td><td>{e(c["expiry"][:10])}</td><td>{c["premium"]:,.2f}</td><td>{c["paid"]:,.2f}</td>'
                   f'<td>{c["hedge_pnl"]:+,.2f}</td><td>{c["settle"]:,.0f}</td></tr>' for c in reversed(done[-60:]))
    return (head + '<div class="scroll"><table><tr><th>Sold</th><th>Expiry</th><th>Premium (USD, after fees)</th>'
            '<th>Paid at expiry</th><th>Hedge P/L</th><th>BTC delivery</th></tr>' + body + "</table></div>")


def _cluc_log(trades: dict | None) -> str:
    rows = cluc.trade_rows(trades)
    if not rows:
        return '<p class="small muted">No trades yet: they appear after the first hourly run (cluc-5m.yml).</p>'
    body = ""
    for t in rows:
        sold = "" if t["close_rate"] is None else f'{t["close_rate"]:,.6g}'
        net = pct(t["profit"], digits=2) if t["profit"] is not None else "–"
        body += (f'<tr><td>{e(t["coin"])}</td><td>{e(t["open_date"])}</td><td>{t["open_rate"]:,.6g}</td>'
                 f'<td>{e(t["close_date"] or "still open")}</td><td>{sold}</td><td>{net}</td><td>{e(t["exit"] or "")}</td></tr>')
    n = len([t for t in trades.get("trades", []) if not t["open"]])
    return (f'<p class="small">Trades (UTC, freqtrade\'s fills at the next 5-minute open; {n} closed so far, bars up to '
            f'{e(str(trades.get("end", "?")))} UTC):</p><div class="scroll"><table><tr><th>Coin</th><th>Bought</th><th>Price</th>'
            f'<th>Sold</th><th>Price</th><th>Net</th><th>Exit</th></tr>{body}</table></div>')


def page(summary: dict, pots: dict, btc_live: str = "", cluc_log: str = "") -> str:
    rp = summary.get("replay")
    parts = []
    for cat in (rules.LONG_TERM, rules.SHORT_TERM):
        parts.append(f"<h2>{cat}</h2>")
        for k, s in summary["strategies"].items():
            if s["category"] != cat:
                continue
            rows = pots.get(k) or []
            live = (rows[-1]["index"] - 1) if rows else None
            rp_rows = [r for r in rows if r.get("replayed")]
            since = (f' (replayed with the same rule up to the {e(rp_rows[-1]["date"])} close, using only what was known each day; '
                     f'traded live after that)') if rp_rows else ""
            parts.append(f'<section class="panel" id="{k}"><h3>{e(s["name"])}</h3><p class="muted">{e(s["what"])}</p>'
                         f'<p class="small">Total return since the {e(rows[0]["date"]) if rows else "next"} close: <b>{pct(live, digits=2)}</b> in USD{since} '
                         f'(the Markets page shows it in CAD)</p>'
                         f'<p class="small">{e(s["position"])}</p>{btc_live if k == crypto.KEY else ""}{cluc_log if k == cluc.KEY else ""}'
                         f'{_straddle_log(rows) if k in straddle.KEYS else ""}{_callwing_log(rows) if k in callwing.KEYS else ""}{_replay_block(k, rp)}</section>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>Strategy pots</title><style>{CSS}</style></head><body>
<main class="wrap"><h1>Strategy pots</h1><p class="muted">{len(summary["strategies"])} rules, each traded every day on paper with its own
1,000 CAD from the same first close as the other pots; a pot added later is replayed from there.
Long-term pots hold positions for weeks or months; short-term ones for days. Last close: {e(summary.get("last") or "none yet")}.</p>
{"".join(parts)}<p class="muted small">Fake money: no orders are placed anywhere. Prices from Yahoo, earnings and insider filings from Finnhub,
13Fs from SEC EDGAR, Pelosi's trades from the House Clerk.</p></main></body></html>"""
