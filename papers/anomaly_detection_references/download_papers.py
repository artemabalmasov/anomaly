#!/usr/bin/env python3
"""Download all open-access PDFs listed in papers.csv into ./pdfs/.

Usage:   python download_papers.py
Needs:   Python 3.8+ only (standard library). Run it on a machine with normal internet access.
Paywalled papers (open_access = no) are skipped and listed at the end with their DOI link.
"""
import csv, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "pdfs")
os.makedirs(OUT, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (paper-downloader)"}

ok, failed, manual = [], [], []
with open(os.path.join(HERE, "papers.csv"), newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        url = row["pdf_url"].strip()
        if not url:
            manual.append(row)
            continue
        dest = os.path.join(OUT, row["id"] + ".pdf")
        if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
            print(f"[skip] {row['id']} (already downloaded)")
            ok.append(row); continue
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            with open(dest, "wb") as out:
                out.write(data)
            print(f"[ok]   {row['id']}  ({len(data)//1024} KB)")
            ok.append(row)
        except Exception as e:
            print(f"[fail] {row['id']}: {e}")
            failed.append(row)
        if "arxiv.org" in url:
            time.sleep(3)  # be polite to arXiv

print(f"\nDownloaded {len(ok)} PDFs into {OUT}")
if failed:
    print("\nFailed (open the landing page manually):")
    for r in failed: print(f"  - {r['title']}: {r['landing_url']}")
if manual:
    print("\nNot open access / no stable PDF (get via your library or the DOI):")
    for r in manual: print(f"  - {r['title']}: {r['landing_url']}")
