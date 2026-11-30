"""Download Dukascopy 1-minute BID candles (public datafeed, no key) for one symbol and one year.

Used because NQ/ES futures history is not free; Dukascopy's USATECHIDXUSD (Nasdaq-100 CFD) and USA500IDXUSD
(S&P 500 CFD) trade almost 24h, so they carry the Asia / London / 8:00 NY pre-market sessions the videos use.
Output: <out>/<SYM>_<year>.csv.gz with UTC minute, open, high, low, close, tick volume (raw integer prices;
scale is fixed later by comparing with QQQ/SPY).
Run in GitHub Actions (the research sandbox cannot reach the datafeed).
"""
import gzip, io, lzma, struct, sys, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import urllib.request

SYM, YEAR, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
HALF = int(sys.argv[4]) if len(sys.argv) > 4 else 0   # 0 = whole year, 1 = Jan-Jun, 2 = Jul-Dec
URL = "https://datafeed.dukascopy.com/datafeed/{s}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"


def day(date):
    url = URL.format(s=SYM, y=date.year, m=date.month - 1, d=date.day)  # month is 0-based
    for i in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=30) as r:
                raw = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return date, []
            time.sleep(min(60, 3 * 2 ** i))
        except Exception:
            time.sleep(min(60, 3 * 2 ** i))
    else:
        return date, None
    if not raw:
        return date, []
    data = lzma.decompress(raw)
    base = dt.datetime(date.year, date.month, date.day, tzinfo=dt.timezone.utc)
    rows = []
    for off in range(0, len(data) - 23, 24):
        t, o, c, lo, hi, v = struct.unpack(">5if", data[off:off + 24])
        if v > 0:
            rows.append(((base + dt.timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M"), o, hi, lo, c, round(v, 2)))
    return date, rows


start = dt.date(YEAR, 7, 1) if HALF == 2 else dt.date(YEAR, 1, 1)
end = min(dt.date(YEAR, 6, 30) if HALF == 1 else dt.date(YEAR, 12, 31), dt.date.today() - dt.timedelta(days=1))
TAG = f"{YEAR}" + (f"h{HALF}" if HALF else "")
days = [start + dt.timedelta(n) for n in range((end - start).days + 1)]
with ThreadPoolExecutor(8) as ex:
    res = dict(ex.map(day, days))
for _ in range(3):   # second and third pass over days the datafeed refused (it throttles)
    retry = [d for d, r in res.items() if r is None]
    if not retry:
        break
    time.sleep(30)
    for d in retry:
        res[d] = day(d)[1]
res = sorted(res.items())
failed = [d for d, r in res if r is None]
buf = io.StringIO()
buf.write("utc,open,high,low,close,ticks\n")
n = 0
for d, rows in res:
    for r in rows or []:
        buf.write(",".join(map(str, r)) + "\n"); n += 1
with gzip.open(f"{OUT}/{SYM}_{TAG}.csv.gz", "wt") as f:
    f.write(buf.getvalue())
print(SYM, TAG, "rows", n, "failed days", len(failed), failed[:10])
if failed:
    with open(f"{OUT}/{SYM}_{TAG}.failed.txt", "w") as f:
        f.write("\n".join(map(str, failed)) + "\n")
