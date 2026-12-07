"""Extract market-related Kalshi series from the TrevorJS/kalshi-trades Hugging Face dump.
usage: python kalshi_extract.py <dir with markets-*.parquet and trades-*.parquet> <out dir>"""
import sys, duckdb
D, O = sys.argv[1], sys.argv[2]
from common import SERIES2GROUP
pat = "^(KX)?(" + "|".join(SERIES2GROUP) + ")$"
c = duckdb.connect()
c.execute(f"""create table fm as select *, regexp_replace(split_part(event_ticker,'-',1),'^KX','') series from '{D}/markets-*.parquet'
              where result in ('yes','no') and regexp_matches(split_part(event_ticker,'-',1), '{pat}')""")
c.execute(f"copy fm to '{O}/fin_markets.parquet'")
c.execute(f"copy (select t.* from '{D}/trades-*.parquet' t semi join fm on t.ticker=fm.ticker) to '{O}/fin_trades.parquet'")
