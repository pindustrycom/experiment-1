#!/usr/bin/env bash
# Which free short-interest / short-volume / borrow-fee sources answer from a GitHub runner.
set -u
out=/tmp/sq; mkdir -p $out
UA="${SEC_USER_AGENT:-research contact@example.com}"
p() { code=$(curl -sL -m 40 -A "$UA" -o $out/p.bin -w "%{http_code} %{size_download}" "$1"); echo "$code $1"; head -c 400 $out/p.bin | tr -d '\r'; echo; echo ---; }
{
for d in 20260814 20260731 20250815 20240815 20230815 20220815 20210813 20200814 20190815 20180815 20150814; do
  p "https://cdn.finra.org/equity/otcmarket/biweekly/shrt$d.csv"
done
p "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest?limit=3"
p "https://api.finra.org/data/group/equity/name/equityShortInterestStandardized?limit=3"
p "https://cdn.finra.org/equity/regsho/daily/CNMSshvol20240102.txt"
p "https://cdn.finra.org/equity/regsho/daily/CNMSshvol20100104.txt"
p "https://www.sec.gov/files/data/fails-deliver-data/cnsfails202401a.zip"
p "https://iborrowdesk.com/api/ticker/GME"
p "https://www.iborrowdesk.com/api/ticker/GME"
curl -s -m 60 --user shortstock: "ftp://ftp2.interactivebrokers.com/usa.txt" -o $out/usa.txt; echo "ibftp rc=$? $(wc -l < $out/usa.txt 2>/dev/null)"; head -5 $out/usa.txt
curl -s -m 60 --user shortstock: "ftp://ftp3.interactivebrokers.com/usa.txt" -o $out/usa3.txt; echo "ibftp3 rc=$? $(wc -l < $out/usa3.txt 2>/dev/null)"; head -5 $out/usa3.txt
p "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt"
p "https://api.nasdaq.com/api/quote/GME/short-interest?assetClass=stocks"
} > $out/probe.txt 2>&1
cat $out/probe.txt
