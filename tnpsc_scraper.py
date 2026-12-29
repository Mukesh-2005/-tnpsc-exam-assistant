#!/usr/bin/env python3
"""
Auto-fetch pipeline for the TNPSC website (tnpsc.gov.in) — an alternative to
manually downloading PDFs into C:/Users/starm/Downloads/TNPSC.

Two capabilities:

1. Live-table scraping (scrape_live_tables): Annual Planner and Selection
   Schedule are NOT PDFs on the live site — they're plain HTML tables
   (confirmed via raw requests.get, no JS rendering needed). The two PDFs of
   the same name in the local corpus are scanned/image-only and were left
   unextracted (OCR deferred). Scraping the live page instead sidesteps OCR
   entirely for these two sources. Output is written straight into
   extracted_text/ in the same "{name}_text.txt" format extract_pdf.py
   produces, using the same render_table() so downstream chunking/embedding
   code needs no changes.

2. PDF-link discovery (discover_* functions): lists {title, pdf_url} pairs
   from the Notifications, Answer Keys, and Syllabus pages. This only
   reports what's available — it does not bulk-download, since most of the
   570+ PDFs linked from these pages are old notifications already in the
   local corpus or unrelated (regulations, instruction sheets). Review the
   list and download selectively.

Usage:
  python tnpsc_scraper.py --scrape-live-tables   # writes extracted_text/*.txt
  python tnpsc_scraper.py --list-notifications
  python tnpsc_scraper.py --list-answerkeys
  python tnpsc_scraper.py --list-syllabus
"""

import argparse
import json
import os
import re
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from extract_pdf import render_table, OUTPUT_FOLDER as EXTRACTED_FOLDER

SOURCE_URLS_PATH = "./source_urls.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (TNPSC-RAG research project; contact via project owner)"}
BASE = "https://www.tnpsc.gov.in"

ANNUAL_PLANNER_URL = f"{BASE}/DynamicPortals/AnnualPlanner/AnnualPlanner.aspx"
SELECTION_SCHEDULE_URL = f"{BASE}/DynamicPortals/SelectionSchedule/SelectionSchedule.aspx"
NOTIFICATION_URL = f"{BASE}/English/Notification.aspx"
ANSWERKEYS_URL = f"{BASE}/English/answerkeys.aspx"
SYLLABUS_URL = f"{BASE}/English/syllabus.html"


def _get(url):
    r = requests.get(url, timeout=20, headers=HEADERS)
    r.raise_for_status()
    return r.text


def _table_rows_as_lists(table):
    """Convert a BeautifulSoup <table> into render_table()'s expected input:
    a list of rows, each a list of cell strings."""
    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
        if cells:
            rows.append(cells)
    return rows


def scrape_page_tables_as_text(url, heading):
    """Fetch a page, render every <table> on it with the shared render_table()
    format, and return a single text blob prefixed with `heading`."""
    html = _get(url)
    soup = BeautifulSoup(html, "lxml")
    blocks = []
    for table in soup.find_all("table"):
        rendered = render_table(_table_rows_as_lists(table))
        if rendered:
            blocks.append(rendered)
    body = "\n\n".join(blocks)
    return f"{heading}\n(Source: live page {url}, scraped {time.strftime('%Y-%m-%d')})\n\n{body}"


def save_scraped_text(name, text):
    os.makedirs(EXTRACTED_FOLDER, exist_ok=True)
    path = os.path.join(EXTRACTED_FOLDER, f"{name}_text.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def scrape_live_tables():
    """Scrape Annual Planner + Selection Schedule and write them into
    extracted_text/, replacing the OCR-gap for these two sources."""
    results = {}

    text = scrape_page_tables_as_text(ANNUAL_PLANNER_URL, "TNPSC Annual Planner - Programme of Examinations")
    path = save_scraped_text("AnnualPlanner_live", text)
    results["AnnualPlanner_live"] = path
    print(f"  Saved {path} ({len(text):,} chars)")

    text = scrape_page_tables_as_text(SELECTION_SCHEDULE_URL, "TNPSC Selection Schedule")
    path = save_scraped_text("SelectionSchedule_live", text)
    results["SelectionSchedule_live"] = path
    print(f"  Saved {path} ({len(text):,} chars)")

    return results


def _normalize_notification_number(s):
    """'01/2024', '4 / 2024', 'Notification No. 4/2024' -> '4/2024' (leading
    zeros stripped, whitespace removed) so live-site and local-document
    formatting always compare equal."""
    m = re.search(r'(\d+)\s*/\s*(\d{4})', s)
    return f"{int(m.group(1))}/{m.group(2)}" if m else None


def scrape_notification_url_map():
    """{normalized notification number -> live notification PDF URL}, read
    directly from the Notification.aspx table's own Notification Number
    column (exact, not inferred) — e.g. '1/2024' -> '.../1_2024-Eng.pdf'."""
    html = _get(NOTIFICATION_URL)
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    mapping = {}
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if len(cells) < 3:
            continue
        notif_num = _normalize_notification_number(cells[1].get_text(strip=True))
        if not notif_num:
            continue
        a = cells[2].find("a", href=True)
        if a and a["href"].lower().endswith(".pdf"):
            mapping.setdefault(notif_num, urljoin(NOTIFICATION_URL, a["href"]))
    return mapping


def build_source_urls(out_path=SOURCE_URLS_PATH):
    """Build and save source_urls.json: a notification-number -> live-URL
    map (from the Notifications page) plus fixed entries for the two
    live-scraped HTML-table sources, whose URL is already known directly."""
    by_notification_number = scrape_notification_url_map()
    by_filename = {
        "AnnualPlanner_live.pdf": ANNUAL_PLANNER_URL,
        "SelectionSchedule_live.pdf": SELECTION_SCHEDULE_URL,
    }
    data = {"by_notification_number": by_notification_number, "by_filename": by_filename}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved {out_path}: {len(by_notification_number)} notification numbers, {len(by_filename)} fixed filenames")
    return data


def discover_pdf_links(page_url, href_filter=None):
    """Return [{title, url}] for every PDF link on a page, resolved to
    absolute URLs. href_filter(href) -> bool can narrow to a specific
    folder pattern (e.g. only '/Document/' links, skipping the regulations/
    instructions PDFs mixed into the same page)."""
    html = _get(page_url)
    soup = BeautifulSoup(html, "lxml")
    out = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.lower().endswith(".pdf"):
            continue
        if href_filter and not href_filter(href):
            continue
        abs_url = urljoin(page_url, href)
        if abs_url in seen:
            continue
        seen.add(abs_url)
        title = a.get_text(strip=True) or os.path.basename(href)
        out.append({"title": title, "url": abs_url})
    return out


def discover_notification_pdfs():
    return discover_pdf_links(NOTIFICATION_URL, href_filter=lambda h: "/document/" in h.lower())


def discover_answerkey_pdfs():
    return discover_pdf_links(ANSWERKEYS_URL, href_filter=lambda h: "/document/" in h.lower())


def discover_syllabus_pdfs():
    return discover_pdf_links(SYLLABUS_URL, href_filter=lambda h: "static_pdf/syllabus" in h.lower())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scrape-live-tables", action="store_true", help="Scrape Annual Planner + Selection Schedule into extracted_text/")
    parser.add_argument("--build-source-urls", action="store_true", help="Build source_urls.json (notification number -> live PDF URL map)")
    parser.add_argument("--list-notifications", action="store_true")
    parser.add_argument("--list-answerkeys", action="store_true")
    parser.add_argument("--list-syllabus", action="store_true")
    args = parser.parse_args()

    if args.scrape_live_tables:
        scrape_live_tables()

    if args.build_source_urls:
        build_source_urls()

    if args.list_notifications:
        links = discover_notification_pdfs()
        print(f"\n{len(links)} notification PDFs found:")
        for l in links:
            print(f"  {l['title'][:70]:70s} {l['url']}")

    if args.list_answerkeys:
        links = discover_answerkey_pdfs()
        print(f"\n{len(links)} answer key PDFs found:")
        for l in links:
            print(f"  {l['title'][:70]:70s} {l['url']}")

    if args.list_syllabus:
        links = discover_syllabus_pdfs()
        print(f"\n{len(links)} syllabus PDFs found:")
        for l in links:
            print(f"  {l['title'][:70]:70s} {l['url']}")


if __name__ == "__main__":
    main()
