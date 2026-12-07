"""Crawl S&P Dow Jones Indices press releases (press.spglobal.com) for S&P 500 change announcements.

Runs in GitHub Actions (the research container cannot reach press.spglobal.com). Writes one JSON file with every
release whose title looks like an index-change notice, with its date, title and the first ~8000 characters of text.
Matching releases to S&P 500 adds/drops happens later in events.py, against the point-in-time membership data.

    python scrape_spdji.py OUT_DIR [FIRST_YEAR]
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36")
BASE = "https://press.spglobal.com/index.php"
CATEGORY = "784"  # S&P Dow Jones Indices
PAGE = 100
LINK = re.compile(r'<a[^>]*href="(https://press\.spglobal\.com/(\d{4})-(\d{2})-(\d{2})-[^"]*)"[^>]*>(.*?)</a>', re.S)
TAG = re.compile(r"<[^>]+>")
TITLE_OK = re.compile(r"S&(?:amp;)?P\s*500|S&(?:amp;)?P\s*MidCap|S&(?:amp;)?P\s*SmallCap|Join|Replace|U\.S\. Indices",
                      re.I)


def get(url: str, tries: int = 3) -> str:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:  # noqa: S310
                return r.read().decode("utf-8", errors="ignore")
        except (urllib.error.URLError, TimeoutError) as e:
            if i == tries - 1:
                print(f"fail {url}: {e}", flush=True)
                raise
            time.sleep(2 + 3 * i)
    return ""


def listing(first_year: int) -> list[dict]:
    rows, seen = [], set()
    for year in range(first_year, 2027):
        off, n_year = 0, 0
        while True:
            try:
                html = get(f"{BASE}?s=2429&category={CATEGORY}&year={year}&o={off}&l={PAGE}")
            except Exception:  # noqa: BLE001
                break
            m = LINK.findall(html)
            new = 0
            for url, y, mo, d, t in m:
                if url in seen:
                    continue
                seen.add(url)
                new += 1
                rows.append({"url": url, "date": f"{y}-{mo}-{d}",
                             "title": TAG.sub("", t).strip().replace("&amp;", "&")})
            n_year += new
            if len(m) < PAGE or new == 0:
                break
            off += PAGE
            time.sleep(0.2)
        print(f"{year}: {n_year} releases", flush=True)
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rows = listing(first)
    (out / "listing.json").write_text(json.dumps(rows))
    cand = [r for r in rows if TITLE_OK.search(r["title"])]
    print(f"{len(rows)} releases, {len(cand)} index-change candidates", flush=True)
    for i, r in enumerate(cand):
        try:
            html = get(r["url"])
        except Exception:  # noqa: BLE001
            continue
        t = re.sub(r"\s+", " ", TAG.sub(" ", html).replace("&amp;", "&"))
        k = t.find("NEW YORK")
        r["text"] = t[k:k + 12000] if k >= 0 else t[:12000]
        m = re.search(r'<meta[^>]+(?:article:published_time|og:updated_time|pubdate)[^>]+content="([^"]+)"', html)
        r["published"] = m.group(1) if m else None
        if i % 100 == 0:
            print(f"  bodies {i}/{len(cand)}", flush=True)
        time.sleep(0.15)
    (out / "releases.json").write_text(json.dumps(cand))
    print(f"saved {sum('text' in r for r in cand)} bodies", flush=True)


if __name__ == "__main__":
    main()
