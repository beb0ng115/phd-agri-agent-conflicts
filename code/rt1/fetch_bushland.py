"""Download the Bushland, Texas maize weighing-lysimeter collection (USDA-ARS; Ag Data Commons on Figshare; CC0).
Parent record: doi:10.15482/USDA.ADC/1526317 (Evett et al., Scientific Data 12:209, 2025).
Files are fetched through the public Figshare API and checked against the MD5 the API reports.
Only the maize seasons (1989, 1990, 1994, 2013, 2016, 2018) are taken from the soil-water and weather records.
Usage: python fetch_bushland.py <out_dir>
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
ARTICLES = {25316362: "docs", 24855957: "water_balance", 24855873: "calendars", 24855909: "growth_yield", 24855858: "soil_water", 25012460: "weather", 24855930: "lysimeter"}
YEARS = ("1989", "1990", "1994", "2013", "2016", "2018")
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)


log = []
for aid, sub in ARTICLES.items():
    meta = json.load(get(f"https://api.figshare.com/v2/articles/{aid}"))
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / "figshare_record.json").write_text(json.dumps({k: meta.get(k) for k in ("id", "title", "doi", "license", "url_public_html", "published_date")}, indent=1))
    for f in meta.get("files", []):
        name = f["name"]
        if sub == "soil_water" and "Maize" not in name:
            continue
        if sub == "weather" and not name.startswith(YEARS):
            continue
        p = d / name
        if p.exists() and p.stat().st_size == f["size"]:
            log.append((sub, name, f["size"], "already there"))
            continue
        h = hashlib.md5()
        with get(f["download_url"]) as r, open(p, "wb") as w:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                w.write(b)
                h.update(b)
        ok = (h.hexdigest() == f.get("computed_md5")) if f.get("computed_md5") else None
        log.append((sub, name, f["size"], "md5 ok" if ok else ("md5 MISMATCH" if ok is False else "no md5 given")))
        print(sub, name, round(f["size"] / 1e6, 1), "MB", log[-1][3], flush=True)
(OUT / "download_log.json").write_text(json.dumps(log, indent=1))
print("done:", len(log), "files,", round(sum(x[2] for x in log) / 1e6, 1), "MB; problems:", [x for x in log if "MISMATCH" in x[3]])
