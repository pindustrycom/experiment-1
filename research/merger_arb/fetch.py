"""Data for the merger arbitrage study (runs in GitHub Actions, where SEC and Yahoo are reachable).

Writes to OUT_DIR:
  filings.csv   every merger-related EDGAR filing 2009-2026 (form, company, cik, date, path) from the quarterly
                full-index: target filings (SC 14D9, SC TO-T, PREM14A, DEFM14A, PREM14C, DEFM14C, SC 13E3) and deal
                communications/registrations (425, S-4). A 425 or S-4 is listed under each company it names, so rows
                that share a path pair a target with its acquirer.
  tickers.csv   SEC's current ticker -> CIK file (to find acquirers' prices).
  funds.csv     Yahoo daily adjusted closes of real merger arbitrage funds and ETFs, SPY and the 13-week T-bill rate.
  acq_prices.csv  Yahoo adjusted closes of acquirers that are not in the S&P 500 price set.

    python fetch.py OUT_DIR
"""
from __future__ import annotations

import gzip
import io
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

UA = {"User-Agent": os.environ.get("SEC_USER_AGENT") or "experiment-1 research (github.com/pindustrycom/experiment-1)"}
FORMS = {"SC 14D9", "SC TO-T", "PREM14A", "DEFM14A", "PREM14C", "DEFM14C", "SC 13E3", "425", "S-4",
         "SCHEDULE 14D9", "SCHEDULE TO-T", "SCHEDULE 13E3"}
LINE = re.compile(r"^(\S.*?)\s{2,}(.+?)\s{2,}(\d+)\s{2,}(\d{4}-\d{2}-\d{2})\s{2,}(\S+)\s*$")
FUNDS = ["MERFX", "ARBFX", "MNA", "MRGR", "ARB", "EVNT", "SPY", "^IRX"]
HERE = Path(__file__).parent


def sec_get(url: str) -> bytes:
    for i in range(5):
        r = requests.get(url, headers=UA, timeout=120)
        if r.status_code == 200:
            time.sleep(0.15)
            return r.content
        time.sleep(2 ** i)
    r.raise_for_status()
    return b""


def filings() -> pd.DataFrame:
    rows = []
    for y in range(2009, 2027):
        for q in range(1, 5):
            url = f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.gz"
            try:
                raw = gzip.decompress(sec_get(url)).decode("latin-1")
            except Exception as e:  # future quarter
                print("skip", url, e)
                continue
            n = 0
            for line in raw.splitlines():
                m = LINE.match(line)
                if m and m.group(1).strip() in FORMS:
                    rows.append(m.groups())
                    n += 1
            print(y, q, n, flush=True)
    df = pd.DataFrame(rows, columns=["form", "company", "cik", "date", "path"])
    df["form"] = df["form"].str.replace("SCHEDULE ", "SC ", regex=False)
    return df


def yahoo(tickers: list[str], start: str = "2000-01-01") -> pd.DataFrame:
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), 50):
        chunk = tickers[i:i + 50]
        d = yf.download(chunk, start=start, auto_adjust=True, progress=False, threads=True)
        if d.empty:
            continue
        c = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].rename(columns={"Close": chunk[0]})
        for t in c.columns:
            s = c[t].dropna()
            if len(s):
                out[t] = s
    return pd.DataFrame(out)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    f = filings()
    f.to_csv(out / "filings.csv", index=False)
    print("filings", len(f), f["form"].value_counts().to_dict())
    js = requests.get("https://www.sec.gov/files/company_tickers.json", headers=UA, timeout=60).json()
    tk = pd.DataFrame(js.values()).rename(columns={"cik_str": "cik"})[["ticker", "cik", "title"]]
    tk.to_csv(out / "tickers.csv", index=False)
    funds = yahoo(FUNDS, "1990-01-01")
    funds.to_csv(out / "funds.csv")
    print("funds", {c: str(funds[c].first_valid_index())[:10] for c in funds})
    # acquirers named on a 425/S-4 together with a target we price, that are not S&P 500 names we already have
    ours = pd.read_csv(HERE / "ciks.csv")
    deal = f[f["form"].isin(["425", "S-4"])]
    paths = deal[deal["cik"].astype(int).isin(ours["cik"])]["path"].unique()
    other = deal[deal["path"].isin(paths)]["cik"].astype(int)
    need = sorted(set(other) - set(ours["cik"]))
    tick = tk.drop_duplicates("cik").set_index("cik")["ticker"]
    syms = sorted({tick[c].replace(".", "-") for c in need if c in tick.index})
    print("acquirer symbols to fetch", len(syms))
    acq = yahoo(syms)
    acq.columns = [str(c) for c in acq.columns]
    acq.to_csv(out / "acq_prices.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
