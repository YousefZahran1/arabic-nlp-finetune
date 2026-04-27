"""Minimal corpus builder using RSS feeds.

Extends to scrapy spiders for full sites; RSS-only here keeps the dependency
graph small and the legal surface clean.

Usage:
    python -m src.ingest.scrape configs/sources.yml --out data/raw.parquet
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import feedparser
import pandas as pd
import yaml


def fetch_rss(url: str) -> list[dict]:
    feed = feedparser.parse(url)
    rows: list[dict] = []
    for e in feed.entries:
        text = (e.get("summary") or e.get("title") or "").strip()
        if not text:
            continue
        rows.append(
            {
                "id": hashlib.sha1(((e.get("link") or "") + text).encode("utf-8")).hexdigest()[:16],
                "source_url": e.get("link", ""),
                "title": e.get("title", ""),
                "text": text,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/raw.parquet"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    rows: list[dict] = []
    for s in cfg["sources"]:
        if s["type"] != "rss":
            print(f"  skipping non-RSS source: {s['name']}")
            continue
        new = fetch_rss(s["url"])
        for r in new:
            r["source"] = s["name"]
            r["language"] = s.get("language", "ar")
        rows.extend(new)
        print(f"  {s['name']}: {len(new)} entries")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).drop_duplicates("id")
    df.to_parquet(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
