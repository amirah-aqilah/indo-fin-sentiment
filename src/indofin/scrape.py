"""Scrape headlines from CNBC Indonesia's Market channel index.

The index lives at https://www.cnbcindonesia.com/market/indeks/5?page=N
(~20 headlines per page, newest first). robots.txt allows crawling. Article
URLs embed a timestamp, e.g. /market/20261208065749-17-791848/slug, which we
use as the publish time (WIB).

Usage:
    uv run python -m indofin.scrape --pages 1000

The scrape is resumable: rows are appended to the CSV after every page and
already-seen URLs are skipped, so you can stop with Ctrl-C and rerun.
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from indofin.config import HEADLINES_CSV, ensure_dirs

INDEX_URL = "https://www.cnbcindonesia.com/market/indeks/5"
ARTICLE_RE = re.compile(
    r"^https?://www\.cnbcindonesia\.com/market/(\d{14})-(\d+)-(\d+)/([a-z0-9\-]+)"
)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (academic research project; Columbia University APAN 5910) "
        "python-requests"
    ),
    "Accept-Language": "id-ID,id;q=0.9,en;q=0.8",
}
FIELDS = ["article_id", "published", "headline", "url"]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_index_page(html: str) -> list[dict]:
    """Return one dict per unique market article linked from an index page.

    Cards usually wrap the title in an <h2>/<h3> inside the <a>. If no heading
    is found we fall back to the anchor text, then the image alt/title text.
    """
    soup = BeautifulSoup(html, "html.parser")
    found: dict[str, dict] = {}
    for a in soup.find_all("a", href=True):
        m = ARTICLE_RE.match(a["href"].split("?")[0])
        if not m:
            continue
        ts, _channel, art_id, _slug = m.groups()
        url = m.group(0)
        heading = a.find(["h1", "h2", "h3", "h4"])
        title = _clean(heading.get_text(" ")) if heading else ""
        if not title:
            title = _clean(a.get("title", ""))
        if not title:
            img = a.find("img")
            title = _clean(img.get("alt", "")) if img else ""
        if not title:
            title = _clean(a.get_text(" "))
        # keep the longest title seen for this URL (image + text links share URLs)
        prev = found.get(url)
        if prev is None or len(title) > len(prev["headline"]):
            found[url] = {
                "article_id": art_id,
                "published": datetime.strptime(ts, "%Y%m%d%H%M%S").isoformat(),
                "headline": title,
                "url": url,
            }
    # drop entries where we never found real text (e.g. bare thumbnail links)
    return [r for r in found.values() if len(r["headline"]) >= 15]


def _load_seen(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {row["url"] for row in csv.DictReader(f)}


def scrape(pages: int, start_page: int, delay: float, out: Path) -> None:
    ensure_dirs()
    seen = _load_seen(out)
    new_file = not out.exists()
    session = requests.Session()
    session.headers.update(HEADERS)
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        empty_streak = 0
        for page in range(start_page, start_page + pages):
            url = INDEX_URL if page == 1 else f"{INDEX_URL}?page={page}"
            try:
                resp = session.get(url, timeout=20)
                resp.raise_for_status()
            except requests.RequestException as e:
                print(f"page {page}: {e} -- retrying once in 10s")
                time.sleep(10)
                try:
                    resp = session.get(url, timeout=20)
                    resp.raise_for_status()
                except requests.RequestException as e2:
                    print(f"page {page}: giving up ({e2})")
                    continue
            rows = parse_index_page(resp.text)
            fresh = [r for r in rows if r["url"] not in seen]
            for r in fresh:
                writer.writerow(r)
                seen.add(r["url"])
            f.flush()
            oldest = min((r["published"] for r in rows), default="-")
            print(f"page {page}: {len(rows)} found, {len(fresh)} new, oldest {oldest}, total {len(seen)}")
            empty_streak = empty_streak + 1 if not rows else 0
            if empty_streak >= 3:
                print("3 empty pages in a row -- stopping (layout change or end of index)")
                break
            time.sleep(delay)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pages", type=int, default=1000, help="number of index pages to fetch")
    p.add_argument("--start-page", type=int, default=1)
    p.add_argument("--delay", type=float, default=1.5, help="seconds between requests (be polite)")
    p.add_argument("--out", type=Path, default=HEADLINES_CSV)
    args = p.parse_args()
    scrape(args.pages, args.start_page, args.delay, args.out)


if __name__ == "__main__":
    main()
