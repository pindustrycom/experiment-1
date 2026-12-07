"""Fetch free short-selling data for the short squeeze / borrow fee study (runs on a GitHub runner).

  python fetch.py si    OUT      FINRA bi-monthly short interest, every settlement date the CDN still serves
  python fetch.py shvol OUT Y    FINRA Reg SHO daily short volume for year Y (consolidated CNMS files)
  python fetch.py ftd   OUT      SEC fails-to-deliver, half-month files
  python fetch.py ibd   OUT TICKERS_FILE   iBorrowDesk (IBKR) borrow fee + availability history per ticker
  python fetch.py ib    OUT      today's IBKR short-stock snapshot (fee, rebate, shares available)
  python fetch.py px    OUT TICKERS_FILE   daily adjusted prices (yfinance) for tickers outside the S&P 500 set

Research only. Writes parquet / csv into OUT.
"""
import concurrent.futures as cf, datetime as dt, gzip, io, json, os, sys, time, zipfile
import pandas as pd, requests

UA = os.environ.get("SEC_USER_AGENT") or "research-script contact@example.com"
S = requests.Session(); S.headers["User-Agent"] = UA


def get(url, tries=3, timeout=40):
    for i in range(tries):
        try:
            r = S.get(url, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * i)
    return None


def days(a, b):
    d = a
    while d <= b:
        if d.weekday() < 5:
            yield d
        d += dt.timedelta(days=1)


def si(out):
    """Settlement dates are ~15th and month end; try every weekday since 2014 (cheap 403s)."""
    ds = list(days(dt.date(2014, 1, 1), dt.date.today()))
    frames = []
    def one(d):
        r = get(f"https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d:%Y%m%d}.csv", tries=2)
        if r is None or len(r.content) < 1000:
            return None
        df = pd.read_csv(io.BytesIO(r.content), sep="|", dtype=str, quoting=3, on_bad_lines="skip")
        return df
    with cf.ThreadPoolExecutor(16) as ex:
        for d, df in zip(ds, ex.map(one, ds)):
            if df is not None:
                frames.append(df); print("si", d, len(df), flush=True)
    df = pd.concat(frames)
    keep = ["symbolCode", "issueName", "marketClassCode", "currentShortPositionQuantity", "previousShortPositionQuantity",
            "averageDailyVolumeQuantity", "daysToCoverQuantity", "stockSplitFlag", "settlementDate"]
    df = df[keep]
    for c in ["currentShortPositionQuantity", "previousShortPositionQuantity", "averageDailyVolumeQuantity", "daysToCoverQuantity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_parquet(f"{out}/finra_si.parquet", index=False)
    print("si rows", len(df), "dates", df.settlementDate.nunique(), df.settlementDate.min(), df.settlementDate.max())


def si_recent(out):
    """Settlement dates newer than the CDN files, from the public FINRA Query API (no key)."""
    url = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
    rows, off = [], 0
    while True:
        body = {"limit": 5000, "offset": off,
                "dateRangeFilters": [{"fieldName": "settlementDate", "startDate": "2026-08-20", "endDate": "2027-12-31"}]}
        r = S.post(url, json=body, headers={"Accept": "application/json"}, timeout=90)
        if r.status_code not in (200, 206):
            print("api", r.status_code, r.text[:300]); break
        js = r.json() if r.text.strip() else []
        rows += js; off += len(js); print("api rows", off, flush=True)
        if len(js) < 5000:
            break
        time.sleep(1)
    df = pd.DataFrame(rows)
    df.to_parquet(f"{out}/finra_si_recent.parquet", index=False)
    print("recent", len(df), df.get("settlementDate", pd.Series(dtype=str)).unique())


def shvol(out, year):
    year = int(year)
    ds = list(days(dt.date(year, 1, 1), min(dt.date(year, 12, 31), dt.date.today())))
    def one(d):
        r = get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d:%Y%m%d}.txt", tries=2)
        if r is None:
            return None
        df = pd.read_csv(io.StringIO(r.text), sep="|", dtype={"Symbol": str}, quoting=3, on_bad_lines="skip")
        df = df[df["Date"].astype(str).str.fullmatch(r"20\d{6}")]
        return df[["Date", "Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume"]]
    frames = []
    with cf.ThreadPoolExecutor(8) as ex:
        for d, df in zip(ds, ex.map(one, ds)):
            if df is not None:
                frames.append(df)
    if not frames:
        print("shvol none", year); return
    df = pd.concat(frames)
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
    for c in ["ShortVolume", "ShortExemptVolume", "TotalVolume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    df.to_parquet(f"{out}/shvol_{year}.parquet", index=False)
    print("shvol", year, len(frames), "days", len(df), "rows")


def ftd(out):
    frames = []
    months = pd.period_range("2004-01", dt.date.today().strftime("%Y-%m"), freq="M")
    names = [f"cnsfails{p.year}{p.month:02d}{h}" for p in months for h in "ab"]
    def one(n):
        for url in (f"https://www.sec.gov/files/data/fails-deliver-data/{n}.zip",
                    f"https://www.sec.gov/files/{n}.zip"):
            r = get(url, tries=2)
            if r is not None and r.content[:2] == b"PK":
                z = zipfile.ZipFile(io.BytesIO(r.content))
                raw = z.read(z.namelist()[0]).decode("latin-1")
                df = pd.read_csv(io.StringIO(raw), sep="|", dtype=str, quoting=3, on_bad_lines="skip")
                df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
                return df
        return None
    with cf.ThreadPoolExecutor(4) as ex:   # SEC fair-access: keep it slow
        for n, df in zip(names, ex.map(one, names)):
            if df is not None:
                frames.append(df); print("ftd", n, len(df), flush=True)
    df = pd.concat(frames)
    cols = [c for c in df.columns if c.startswith("SETTLEMENT") or c in ("SYMBOL", "QUANTITY_(FAILS)", "QUANTITY", "PRICE", "CUSIP")]
    df = df[cols]
    df.to_parquet(f"{out}/sec_ftd.parquet", index=False)
    print("ftd rows", len(df))


def ibd(out, tick_file):
    ticks = [t.strip() for t in open(tick_file) if t.strip()]
    rows = []
    stop = time.time() + 25 * 60   # hard budget: whatever is fetched in 25 minutes
    def one(t):
        if time.time() > stop:
            return t, None
        r = get(f"https://www.iborrowdesk.com/api/ticker/{t}", tries=1, timeout=15)
        time.sleep(0.2)
        if r is None:
            return t, None
        try:
            return t, r.json()
        except ValueError:
            try:
                return t, json.loads(gzip.decompress(r.content))
            except Exception:
                return t, None
    with cf.ThreadPoolExecutor(6) as ex:
        for t, js in ex.map(one, ticks):
            if not js:
                continue
            for k in ("daily", "real_time"):
                for x in js.get(k) or []:
                    x = dict(x); x["ticker"] = t; x["kind"] = k; rows.append(x)
    df = pd.DataFrame(rows)
    df.to_parquet(f"{out}/iborrowdesk.parquet", index=False)
    print("ibd tickers", df.ticker.nunique() if len(df) else 0, "rows", len(df), df.get("date", pd.Series()).min(), df.get("date", pd.Series()).max())


def ib(out):
    import subprocess
    subprocess.run(["curl", "-s", "-m", "120", "--user", "shortstock:", "ftp://ftp2.interactivebrokers.com/usa.txt",
                    "-o", f"{out}/ib_usa_{dt.date.today():%Y%m%d}.txt"], check=False)


def px(out, tick_file):
    import yfinance as yf
    ticks = [t.strip() for t in open(tick_file) if t.strip()]
    frames = []
    for i in range(0, len(ticks), 200):
        chunk = [t.replace(".", "-").replace("/", "-") for t in ticks[i:i + 200]]
        for k in range(3):
            try:
                d = yf.download(chunk, start="2017-06-01", auto_adjust=True, progress=False, threads=True, group_by="column")
                break
            except Exception as e:
                print("retry", e); time.sleep(20)
        else:
            continue
        if d is None or d.empty:
            continue
        c = d["Close"].stack().rename("close"); v = d["Volume"].stack().rename("volume")
        f = pd.concat([c, v], axis=1).reset_index(); f.columns = ["date", "ticker", "close", "volume"]
        frames.append(f); print("px", i, len(f), flush=True)
        time.sleep(2)
    df = pd.concat(frames)
    df["close"] = df.close.astype("float32"); df["volume"] = df.volume.astype("float32")
    df.to_parquet(f"{out}/px_{os.path.basename(tick_file).split('.')[0]}.parquet", index=False)
    print("px tickers", df.ticker.nunique(), "rows", len(df))


if __name__ == "__main__":
    cmd, out, *rest = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    {"si": si, "si_recent": si_recent, "shvol": shvol, "ftd": ftd, "ibd": ibd, "ib": ib, "px": px}[cmd](out, *rest)
# resume 2026-12-07
