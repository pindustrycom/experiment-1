"""Lazy prices (Cohen, Malloy and Nguyen, "Lazy Prices", Journal of Finance 2020): how much each 10-K / 10-Q changed
from the same filing a year earlier.

For every filing the company's main document is downloaded from SEC EDGAR, stripped of HTML, inline-XBRL headers and
tables (numbers change every year; the paper's signal is in the words), and compared with the filing of the same form
whose period ended about a year earlier (10-K with last year's 10-K, a Q2 10-Q with last year's Q2 10-Q):

  cos       cosine similarity of word counts (the paper's main measure)
  jac       Jaccard similarity of the sets of words used
  sent_jac  Jaccard similarity of the sets of sentences (close to the paper's "minimum edit" measure: a sentence that
            was reworded or added counts as changed)
  new_frac  share of this filing's sentences that were not in last year's
  rf_*      the same for the Risk Factors section (Item 1A), where the paper found the strongest effect

Only these numbers are kept; no filing text is stored.
"""
from __future__ import annotations

import html
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass

import pandas as pd
import requests

log = logging.getLogger("lazy.edgar")
UA = os.environ.get("SEC_USER_AGENT") or "experiment-1 research (github.com/pindustrycom/experiment-1)"
FORMS = {"10-K": "10-K", "10-K405": "10-K", "10-Q": "10-Q"}
_lock = threading.Lock()
_last = [0.0]
_session = threading.local()
RATE = float(os.environ.get("SEC_RATE", "7"))


def get(url: str, tries: int = 5) -> requests.Response:
    """GET from sec.gov under its fair-access limit (10 requests a second for everyone sharing this IP)."""
    if not hasattr(_session, "s"):
        _session.s = requests.Session()
        _session.s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
    for k in range(tries):
        with _lock:
            wait = _last[0] + 1 / RATE - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            r = _session.s.get(url, timeout=90)
            if r.status_code in (429, 503):
                log.warning("throttled (%s), backing off", r.status_code)
                time.sleep(10 * (k + 1))
                continue
            return r
        except requests.RequestException:
            time.sleep(2 ** (k + 1))
    raise RuntimeError(f"failed: {url}")


def filings(cik: int, since: str = "2003-01-01") -> pd.DataFrame:
    """10-K and 10-Q filings (no amendments): form, filed, report (period end), accn, doc."""
    js = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    parts = [js.get("filings", {}).get("recent", {})]
    for f in js.get("filings", {}).get("files", []):
        if f.get("filingTo", "9999") >= since:
            parts.append(get(f"https://data.sec.gov/submissions/{f['name']}").json())
    keys = ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument")
    df = pd.concat([pd.DataFrame({k: p.get(k, []) for k in keys}) for p in parts], ignore_index=True)
    df = df[df["form"].isin(list(FORMS)) & (df["filingDate"] >= since) & (df["primaryDocument"].astype(str).str.len() > 0)]
    df = df.rename(columns={"filingDate": "filed", "reportDate": "report", "accessionNumber": "accn", "primaryDocument": "doc"})
    df["form"] = df["form"].map(FORMS)
    df["filed"] = pd.to_datetime(df["filed"])
    df["report"] = pd.to_datetime(df["report"], errors="coerce").fillna(df["filed"] - pd.Timedelta(days=45))
    return df.drop_duplicates("accn").sort_values("filed").reset_index(drop=True)


_HIDDEN = re.compile(r"<ix:header>.*?</ix:header>|<script.*?</script>|<style.*?</style>|<table.*?</table>|<head>.*?</head>",
                     re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[a-z]{2,}")
_SENT = re.compile(r"(?<=[.!?;])\s+|\n\s*\n")
_SPACE = re.compile(r"[ \t\r\f\v]+")


def clean(raw: str) -> str:
    """Narrative text of a filing: no tags, no tables, no XBRL header. Block tags become line breaks."""
    t = _HIDDEN.sub(" ", raw)
    t = re.sub(r"</?(p|div|br|tr|li|h\d)[^>]*>", "\n\n", t, flags=re.IGNORECASE)
    t = html.unescape(_TAG.sub(" ", t)).replace("\xa0", " ")
    return _SPACE.sub(" ", t)


_RF_START = re.compile(r"item\s*1a\s*[.:\-–—]?\s*risk\s+factors", re.IGNORECASE)
_RF_END = re.compile(r"item\s*(1b|2)\s*[.:\-–—]?\s*(unresolved|properties|unregistered|management)", re.IGNORECASE)


def risk_factors(text: str) -> str:
    """Item 1A Risk Factors: the longest stretch from an "Item 1A. Risk Factors" heading to the next item heading
    (the table of contents gives a short one, the section itself the long one)."""
    best = ""
    for m in _RF_START.finditer(text):
        e = _RF_END.search(text, m.end())
        seg = text[m.end(): e.start() if e else min(len(text), m.end() + 400_000)]
        if len(seg) > len(best):
            best = seg
    return best


@dataclass
class Features:
    tf: Counter
    sents: frozenset
    words: int


def features(text: str) -> Features:
    low = text.lower()
    words = _WORD.findall(low)
    sents = set()
    for s in _SENT.split(low):
        w = _WORD.findall(s)
        if len(w) >= 5:
            sents.add(" ".join(w))
    return Features(Counter(words), frozenset(sents), len(words))


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return math.nan
    small, big = (a, b) if len(a) < len(b) else (b, a)
    dot = sum(v * big.get(k, 0) for k, v in small.items())
    return dot / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))


def jaccard(a, b) -> float:
    if not a or not b:
        return math.nan
    return len(a & b) / len(a | b)


def compare(cur: Features, prev: Features, prefix: str = "") -> dict:
    return {f"{prefix}cos": cosine(cur.tf, prev.tf), f"{prefix}jac": jaccard(set(cur.tf), set(prev.tf)),
            f"{prefix}sent_jac": jaccard(cur.sents, prev.sents),
            f"{prefix}new_frac": (len(cur.sents - prev.sents) / len(cur.sents)) if cur.sents else math.nan}


def prior_index(df: pd.DataFrame) -> list[int | None]:
    """For each filing, the row of the same form whose period ended 330-400 days earlier (closest to a year)."""
    out = []
    for i, r in df.iterrows():
        gap = (r["report"] - df["report"]).dt.days
        m = df[(df["form"] == r["form"]) & gap.between(330, 400) & (df["filed"] < r["filed"])]
        out.append(int((gap[m.index] - 365).abs().idxmin()) if len(m) else None)
    return out


def doc_url(cik: int, accn: str, doc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/{doc}"


def company(cik: int, windows: list[tuple[pd.Timestamp, pd.Timestamp]], fetch=None) -> list[dict]:
    """Similarity rows for every filing of the company that falls in one of its S&P 500 membership windows."""
    fetch = fetch or (lambda url: get(url))
    df = filings(cik)
    if df.empty:
        return []
    inwin = pd.Series(False, index=df.index)
    for s, e in windows:
        inwin |= (df["filed"] >= s) & (df["filed"] <= e)
    prev = prior_index(df)
    need = set(df.index[inwin]) | {prev[i] for i in df.index[inwin] if prev[i] is not None}
    feats: dict[int, tuple[Features, Features | None]] = {}
    for i in sorted(need):
        r = df.loc[i]
        try:
            resp = fetch(doc_url(cik, r["accn"], r["doc"]))
            if resp.status_code != 200:
                continue
            text = clean(resp.text)
        except Exception as ex:  # noqa: BLE001 - a missing document just drops that filing
            log.warning("%s %s: %s", cik, r["accn"], ex)
            continue
        rf = risk_factors(text)
        feats[i] = (features(text), features(rf) if len(rf) > 300 else None)
    rows = []
    for i in df.index[inwin]:
        r = df.loc[i]
        p = prev[i]
        if i not in feats:
            continue
        cur, cur_rf = feats[i]
        row = {"cik": cik, "form": r["form"], "accn": r["accn"], "filed": r["filed"].date(), "report": r["report"].date(),
               "words": cur.words, "rf_words": cur_rf.words if cur_rf else 0}
        if p is not None and p in feats:
            pf, pf_rf = feats[p]
            row.update({"prev_accn": df.loc[p, "accn"], "prev_words": pf.words, **compare(cur, pf)})
            if cur_rf and pf_rf:
                row.update(compare(cur_rf, pf_rf, "rf_"))
        rows.append(row)
    return rows
