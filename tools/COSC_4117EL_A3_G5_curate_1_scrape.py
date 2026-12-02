# -*- coding: utf-8 -*-
"""
COSC-4117EL Assignment 3 - data curation step 1: web image search.

For every class, run the search queries from COSC_4117EL_A3_G5_common.py and download the
result images into data/raw/web/<class>/. The query is the provisional
label. Every download is logged in data/raw/web_manifest.csv with its
source URL so the dataset can be cited and audited.

Usage: python COSC_4117EL_A3_G5_curate_1_scrape.py [--per-query 40] [--only CLASS]

Generative AI note: this file was written with the help of Claude (Anthropic).
"""

import argparse
import csv
import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from ddgs import DDGS
from PIL import Image

from COSC_4117EL_A3_G5_common import RAW, build_queries

MANIFEST = RAW / "web_manifest.csv"
FIELDS = ["file", "class", "query", "image_url", "page_url", "width", "height"]
MIN_SIDE = 256
HEADERS = {"User-Agent": "Mozilla/5.0 (dataset-builder; coursework)"}


def download(item):
    """Fetch one image, check it decodes and is big enough; return a row or None."""
    cls, query, hit = item
    url = hit["image"]
    try:
        response = requests.get(url, timeout=10, headers=HEADERS)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
    except Exception:
        return None
    if min(image.size) < MIN_SIDE:
        return None

    # Name by URL hash so the same image is never saved twice.
    name = hashlib.sha1(url.encode()).hexdigest()[:16] + ".jpg"
    folder = RAW / "web" / cls
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists():
        image.thumbnail((1280, 1280))
        image.save(path, quality=92)
    return {
        "file": str(path.relative_to(RAW)), "class": cls, "query": query,
        "image_url": url, "page_url": hit.get("url", ""),
        "width": image.width, "height": image.height,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-query", type=int, default=40)
    parser.add_argument("--only", default=None, help="scrape a single class")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    done_queries, seen_files = set(), set()
    if MANIFEST.exists():
        with open(MANIFEST) as handle:
            for row in csv.DictReader(handle):
                done_queries.add((row["class"], row["query"]))
                seen_files.add(row["file"])

    with open(MANIFEST, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not seen_files:
            writer.writeheader()

        for cls, queries in build_queries().items():
            if args.only and cls != args.only:
                continue
            for query in queries:
                if (cls, query) in done_queries:
                    continue  # resume support
                hits = []
                for attempt in range(3):
                    try:
                        hits = DDGS().images(query, max_results=args.per_query, safesearch="on")
                        break
                    except Exception as error:
                        print(f"  search failed ({error}); retrying")
                        time.sleep(10 * (attempt + 1))

                with ThreadPoolExecutor(16) as pool:
                    rows = list(pool.map(download, [(cls, query, hit) for hit in hits]))
                kept = 0
                for row in rows:
                    if row and row["file"] not in seen_files:
                        seen_files.add(row["file"])
                        writer.writerow(row)
                        kept += 1
                handle.flush()
                print(f"[{cls}] {query!r}: {kept} new / {len(hits)} hits")
                time.sleep(1.5)  # be polite to the search service


if __name__ == "__main__":
    main()
