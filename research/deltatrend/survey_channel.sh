#!/usr/bin/env bash
# List every upload of youtube.com/@deltatrendtrading and grab English captions (auto or manual), no video download.
# Runs in GitHub Actions (YouTube is not reachable from the research sandbox). Output: /tmp/survey
set -u
mkdir -p /tmp/survey/subs && cd /tmp/survey
for tab in videos shorts streams; do
  yt-dlp --flat-playlist -J "https://www.youtube.com/@deltatrendtrading/$tab" > "list_$tab.json" 2> "list_$tab.err" || true
done
python3 - <<'PY'
import json, glob
rows = []
for f in sorted(glob.glob("list_*.json")):
    try:
        d = json.load(open(f)) or {}
    except Exception:
        continue
    for e in d.get("entries") or []:
        rows.append((f[5:-5], e.get("id"), e.get("title"), e.get("duration"), e.get("view_count")))
with open("videos.tsv", "w") as out:
    out.write("tab\tid\ttitle\tduration\tviews\n")
    for r in rows:
        out.write("\t".join("" if x is None else str(x) for x in r) + "\n")
with open("ids_videos.txt", "w") as out:
    out.write("\n".join(r[1] for r in rows if r[1]) + "\n")
print(len(rows), "entries")
PY
# full metadata (description, upload date) + captions for every upload (long-form and shorts)
while read -r id; do
  [ -z "$id" ] && continue
  yt-dlp --skip-download --write-info-json --write-auto-subs --write-subs --sub-langs "en.*,en" --sub-format vtt \
    --sleep-requests 1 -o "subs/%(upload_date)s_%(id)s.%(ext)s" "https://www.youtube.com/watch?v=$id" >> subs.log 2>&1 || true
done < ids_videos.txt
ls subs | wc -l
