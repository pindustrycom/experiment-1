"""Fetch the benchmark data the sandbox cannot reach (runs in GitHub Actions, see .github/workflows/prediction-markets.yml).

Paper research only. Pulls public, keyless data:
  1. FRED daily series (VIX, VXN, S&P 500, Nasdaq-100, fed funds effective rate, 10y yield, FX, WTI).
  2. CBOT 30-day fed funds futures contract closes from Yahoo (one contract per month, 2021-2026), best effort.
  3. (kept for reference, not used) Polymarket's gamma API answered 406 to the GitHub runner on 2026-12-07, so the
     study uses the public on-chain archive instead (poly_extract.py).
Writes everything under out/ for the prediction-markets-data release.
"""
import io, json, os, sys, time
import urllib.request, urllib.parse

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "research-fetch/1.0"}


def get(url, tries=4, as_json=True):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                b = r.read()
            return json.loads(b) if as_json else b
        except Exception as e:  # noqa
            err = e
            time.sleep(2 * (i + 1))
    print("FAIL", url, err, flush=True)
    return None


def fred():
    ids = ["VIXCLS", "VXNCLS", "SP500", "NASDAQ100", "DFF", "DGS10", "DEXJPUS", "DEXUSEU", "DCOILWTICO", "DTB3"]
    for s in ids:
        b = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", as_json=False)
        if b:
            open(f"{OUT}/fred_{s}.csv", "wb").write(b)
            print("fred", s, len(b), flush=True)


def fed_funds_futures():
    import yfinance as yf
    codes = "FGHJKMNQUVXZ"
    rows = []
    for yy in range(21, 27):
        for i, c in enumerate(codes):
            t = f"ZQ{c}{yy}.CBT"
            try:
                h = yf.Ticker(t).history(start="2020-06-01", end="2026-12-31", auto_adjust=False)
            except Exception as e:  # noqa
                print("yf fail", t, e); continue
            if h is None or h.empty:
                print("yf empty", t); continue
            for d, r in h.iterrows():
                rows.append((t, 2000 + yy, i + 1, d.strftime("%Y-%m-%d"), float(r["Close"])))
            print("yf", t, len(h), flush=True)
    with open(f"{OUT}/zq_futures.csv", "w") as f:
        f.write("ticker,year,month,date,close\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")


def polymarket():
    tags = ["fed-rates", "fed", "fomc", "economy", "economic-policy", "inflation", "cpi", "jobs", "jobs-report",
            "unemployment", "gdp", "stocks", "sp-500", "s-p-500", "nasdaq", "indices", "finance", "interest-rates",
            "recession", "treasuries", "oil", "commodities"]
    markets = {}
    for tag in tags:
        off = 0
        while True:
            q = urllib.parse.urlencode({"tag_slug": tag, "closed": "true", "limit": 100, "offset": off})
            ev = get(f"https://gamma-api.polymarket.com/events?{q}")
            if not ev:
                break
            for e in ev:
                for m in e.get("markets", []) or []:
                    m["_event"] = {k: e.get(k) for k in ("id", "slug", "title", "startDate", "endDate")}
                    m["_tag"] = tag
                    markets.setdefault(m.get("conditionId") or m.get("id"), m)
            off += 100
            if len(ev) < 100 or off > 20000:
                break
        print("tag", tag, len(markets), flush=True)
    keep = []
    for m in markets.values():
        try:
            vol = float(m.get("volumeNum") or m.get("volume") or 0)
            toks = json.loads(m.get("clobTokenIds") or "[]")
            prices = json.loads(m.get("outcomePrices") or "[]")
        except Exception:  # noqa
            continue
        if vol < 20000 or not toks or len(prices) < 2:
            continue
        m["_vol"] = vol; m["_toks"] = toks; m["_final"] = prices
        keep.append(m)
    keep.sort(key=lambda m: -m["_vol"])
    keep = keep[:4000]
    print("markets kept", len(keep), flush=True)
    meta = []
    hist = open(f"{OUT}/poly_prices.csv", "w")
    hist.write("condition_id,t,p\n")
    for n, m in enumerate(keep):
        tok = m["_toks"][0]
        meta.append({"condition_id": m.get("conditionId"), "question": m.get("question"), "slug": m.get("slug"),
                     "event_title": m["_event"]["title"], "event_slug": m["_event"]["slug"], "tag": m["_tag"],
                     "outcomes": m.get("outcomes"), "final": m["_final"], "volume": m["_vol"],
                     "start": m.get("startDate"), "end": m.get("endDate"), "closed_time": m.get("closedTime"),
                     "uma": m.get("umaResolutionStatus"), "fee_bps": m.get("makerBaseFee"), "taker_fee": m.get("takerBaseFee")})
        end = m.get("closedTime") or m.get("endDate")
        try:
            from datetime import datetime
            e_ts = int(datetime.fromisoformat(end.replace("Z", "+00:00").replace(" ", "T").split("+")[0]).timestamp()) + 86400
        except Exception:  # noqa
            continue
        s_ts = e_ts - 120 * 86400
        pts = {}
        a = s_ts
        while a < e_ts:
            b = min(a + 14 * 86400, e_ts)
            r = get(f"https://clob.polymarket.com/prices-history?market={tok}&startTs={a}&endTs={b}&fidelity=60")
            for h in (r or {}).get("history", []):
                pts[h["t"]] = h["p"]
            a = b
        for t in sorted(pts):
            hist.write(f"{m.get('conditionId')},{t},{pts[t]}\n")
        if n % 100 == 0:
            print("hist", n, len(pts), flush=True)
    hist.close()
    json.dump(meta, open(f"{OUT}/poly_markets.json", "w"))


if __name__ == "__main__":
    part = os.environ.get("PART", "all")
    if part in ("all", "fred"):
        fred()
    if part in ("all", "zq"):
        fed_funds_futures()
    if part in ("all", "poly"):
        polymarket()
