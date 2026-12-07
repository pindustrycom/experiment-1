"""Extract Polymarket on-chain trades for finance/economics markets from the public SII-WANGZJ/Polymarket_data
archive on Hugging Face (quant.parquet: every CLOB fill 2022-11 .. 2026-10-04, YES-normalised prices).
Reads only the columns and row groups it needs over HTTP range requests (~5 GB instead of 45 GB)."""
import sys, duckdb, fsspec, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from concurrent.futures import ThreadPoolExecutor
POLY = sys.argv[1]; OUTF = sys.argv[2]
U = "https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/main/quant.parquet"
PAT = r"(fed |fomc|interest rate|rate cut|rate hike|cpi|inflation|jobs report|nonfarm|payroll|unemployment|s&p 500|spx|nasdaq|\bspy\b|\bqqq\b|recession|gdp|ecb |treasury|10-year|yield)"
m = duckdb.sql(f"""select id from '{POLY}/markets.parquet' where closed=1 and volume >= 10000
                  and regexp_matches(lower(event_title || ' ' || question), '{PAT}')""").df()
ids = pa.array(m.id.astype(str).tolist()); print("markets", len(ids), flush=True)
fs = fsspec.filesystem("http", client_kwargs={"trust_env": True})
meta = pq.ParquetFile(fs.open(U, block_size=2**20)).metadata
N = meta.num_row_groups

def work(r):
    pf = pq.ParquetFile(fs.open(U, block_size=4 * 2**20))
    mid = pf.read_row_group(r, columns=["market_id"]).column(0)
    mask = pc.is_in(mid, value_set=ids)
    if not pc.any(mask).as_py():
        return None
    t = pf.read_row_group(r, columns=["timestamp", "market_id", "price", "usd_amount", "side"])
    return t.filter(mask)

w = None
with ThreadPoolExecutor(12) as ex:
    for i, t in enumerate(ex.map(work, range(N))):
        if t is not None and t.num_rows:
            w = w or pq.ParquetWriter(OUTF, t.schema)
            w.write_table(t)
        if i % 50 == 0:
            print("row group", i, "/", N, flush=True)
w.close()
