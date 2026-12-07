"""Round 2 data for the merger arbitrage study (GitHub Actions: SEC, Wikipedia and Yahoo are reachable there).

1. CIKs for S&P 500 members since mid-2008 that ciks.csv lacks (need_cik.csv): names from Wikipedia's list of index
   changes (a 2025 revision, the live page dropped the table in 2026) matched to SEC's list of every filer name.
   All candidate CIKs are kept; the analysis picks the one that filed merger forms. The change table (with its
   reason column) is saved too.
2. Deal partners: EDGAR full-text search for every 425, S-4 and SC TO-T that names each CIK (2009 onward). A filing
   lists all its companies, so the other CIKs on a target's filings are its acquirers.
3. Yahoo adjusted closes of partners that SEC's current ticker file names and the S&P price set may lack.

    python fetch2.py DATA_DIR OUT_DIR      (DATA_DIR = the unpacked merger-arb-data release)
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).parent
UA = {"User-Agent": os.environ.get("SEC_USER_AGENT") or "experiment-1 research (github.com/pindustrycom/experiment-1)"}
WUA = {"User-Agent": "experiment-1 research (https://github.com/pindustrycom/experiment-1)"}
DROP = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "THE", "LLC", "LP", "NV", "SA",
        "AG", "HOLDING", "HOLDINGS", "GROUP", "DE", "NEW", "CLASS", "A", "B"}


def norm(name: str) -> str:
    w = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("&", " AND ")).split()
    return " ".join(x for x in w if x not in DROP)


def get(url: str, params: dict | None = None, headers: dict = UA) -> requests.Response:
    for i in range(6):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=60)
            if r.status_code == 200:
                time.sleep(0.12)
                return r
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    raise RuntimeError(url)


def wiki_changes() -> pd.DataFrame:
    js = get("https://en.wikipedia.org/w/api.php", {"action": "query", "prop": "revisions", "titles": "List of S&P 500 companies",
             "rvlimit": 1, "rvstart": "2025-12-31T00:00:00Z", "rvdir": "older", "rvprop": "ids", "format": "json"}, WUA).json()
    rid = next(iter(js["query"]["pages"].values()))["revisions"][0]["revid"]
    html = get("https://en.wikipedia.org/w/index.php", {"oldid": rid}, WUA).text
    for t in pd.read_html(io.StringIO(html)):
        cols = ["_".join(dict.fromkeys(str(x) for x in c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        t.columns = cols
        if any("Removed" in c for c in cols) and any("Reason" in c for c in cols):
            return t
    return pd.DataFrame()


def filer_names() -> pd.DataFrame:
    txt = get("https://www.sec.gov/Archives/edgar/cik-lookup-data.txt").content.decode("latin-1")
    rows = []
    for line in txt.splitlines():
        name, _, rest = line.rpartition(":")[0].rpartition(":")
        if rest.strip().isdigit():
            rows.append((name, int(rest)))
    df = pd.DataFrame(rows, columns=["name", "cik"])
    df["key"] = df["name"].map(norm)
    return df


def fts(cik: int) -> list[dict]:
    out, start = [], 0
    while True:
        js = get("https://efts.sec.gov/LATEST/search-index", {"q": "", "ciks": f"{cik:010d}", "forms": "425,S-4,SC TO-T",
                 "dateRange": "custom", "startdt": "2008-06-01", "enddt": "2026-12-31", "from": start}).json()
        hits = js.get("hits", {}).get("hits", [])
        for h in hits:
            s = h.get("_source", {})
            out.append({"cik": cik, "adsh": s.get("adsh"), "form": s.get("form") or s.get("file_type"), "date": s.get("file_date"),
                        "ciks": "|".join(s.get("ciks", [])), "names": "|".join(s.get("display_names", []))})
        total = js.get("hits", {}).get("total", {}).get("value", 0)
        start += len(hits)
        if not hits or start >= min(total, 1000):
            return out


def main(data: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ch = wiki_changes()
    ch.to_csv(out / "wiki_changes.csv", index=False)
    cols = list(ch.columns)
    rt = next(c for c in cols if "Removed" in c and ("Ticker" in c or "Symbol" in c))
    rn = next(c for c in cols if "Removed" in c and "Security" in c)
    need = pd.read_csv(HERE / "need_cik.csv")
    names = filer_names()
    rows = []
    for t in need["ticker"]:
        base = t.split("-")[0]
        cand = ch[ch[rt].astype(str) == base][rn].dropna().unique()
        for nm in cand:
            for c in names[names["key"] == norm(nm)]["cik"].unique():
                rows.append({"ticker": t, "name": nm, "cik": int(c)})
    extra = pd.DataFrame(rows, columns=["ticker", "name", "cik"])
    extra.to_csv(out / "ciks_extra.csv", index=False)
    print("extra CIK candidates", len(extra), "for", extra["ticker"].nunique(), "of", len(need), "tickers", flush=True)

    allc = sorted(set(pd.read_csv(HERE / "ciks.csv")["cik"]) | set(extra["cik"]))
    hits = []
    for i, c in enumerate(allc):
        try:
            hits += fts(int(c))
        except Exception as e:
            print("fts failed", c, e)
        if i % 100 == 0:
            print("fts", i, len(allc), len(hits), flush=True)
    h = pd.DataFrame(hits)
    h.to_csv(out / "fts_hits.csv", index=False)
    print("fts hits", len(h))

    tk = pd.read_csv(data / "tickers.csv").drop_duplicates("cik").set_index("cik")["ticker"]
    part = set()
    for s in h["ciks"].dropna():
        part |= {int(x) for x in s.split("|") if x}
    syms = sorted({str(tk[c]).replace(".", "-") for c in part - set(allc) if c in tk.index})
    print("partner symbols", len(syms), flush=True)
    import yfinance as yf
    px = {}
    for i in range(0, len(syms), 80):
        d = yf.download(syms[i:i + 80], start="2008-01-01", auto_adjust=True, progress=False, threads=True)
        if d.empty:
            continue
        c = d["Close"]
        for t in c.columns:
            s = c[t].dropna()
            if len(s):
                px[t] = s
    pd.DataFrame(px).to_csv(out / "partner_prices.csv")
    json.dump({"partners": len(part), "symbols": len(syms), "priced": len(px)}, open(out / "fetch2.json", "w"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
