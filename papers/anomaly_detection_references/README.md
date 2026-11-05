# Anomaly Detection References (banking / Databricks)

Contents
- `references.md`   – reading list grouped by topic, with clickable links (open this first)
- `references.bib`  – BibTeX for all papers (import into Zotero / Mendeley / LaTeX)
- `papers.csv`      – master list: title, authors, venue, PDF link, DOI/landing page
- `download_papers.py` – fetches every open-access PDF into `pdfs/`

Getting the PDFs
    python download_papers.py

Works on Windows/macOS/Linux with Python 3.8+ and no extra packages. Papers marked
"no" in the open_access column (OC-SVM, Chandola survey, Dal Pozzolo, Hilal, HBOS)
are paywalled or have no stable PDF; the script prints their DOI links for library access.

On Databricks you can run it in a notebook cell (%sh python download_papers.py)
after uploading the folder to a Workspace or a Volume.
