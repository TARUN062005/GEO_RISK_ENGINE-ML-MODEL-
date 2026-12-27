"""Shared admission rules for reviewed news. No model fitting happens here."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

LABELS = ("conflict", "protest", "sanctions", "disaster", "terrorism", "safe",
          "military", "shipping", "piracy", "cyber", "airspace", "diplomacy")
CORPUS = Path("data/reviewed_corpus.jsonl")
MIN_ROWS = 1500
MIN_PER_CLASS = 50


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def voted(row, votes):
    """Positive evidence only. An absent class is unknown, never a negative."""
    if row.get("review_source") != "gdelt-weak" or row.get("status") != "pending":
        raise ValueError("Expected pending machine evidence")
    labels = sorted({label for source in votes.values() for label in source})
    return dict(row, votes=votes, suggested_labels=labels,
                unknown_labels=sorted(set(LABELS) - set(labels)))


def checked(records):
    seen_ids, seen_titles, seen_urls = set(), set(), set()
    for row in records:
        if (row.get("source") not in {"gdelt", "rss", "gnews", "newsapi"}
                or row.get("seeded") or row.get("ml", {}).get("classification_method") == "seed"
                or row.get("domain") != "headline" or row.get("status") != "reviewed"
                or row.get("review_source") != "human" or row.get("reviewed_label") not in LABELS
                or type(row.get("reviewed_intensity")) is not int or row["reviewed_intensity"] not in (0, 1)
                or (row.get("reviewed_label") == "safe" and row.get("reviewed_intensity") != 0)
                or not all(isinstance(row.get(k), str) and row[k].strip()
                           for k in ("reviewed_by", "reviewed_at", "event_id", "raw_text", "source_url"))):
            raise ValueError("Only completed human headline reviews are eligible")
        if datetime.fromisoformat(row["reviewed_at"].replace("Z", "+00:00")).tzinfo is None:
            raise ValueError("Missing review timezone")
        uid = row.get("canonical_event_id") or row["event_id"]
        title = " ".join(row["raw_text"].casefold().split())
        url = row["source_url"].split("#")[0]
        if not url.startswith(("http://", "https://")):
            raise ValueError("Missing source URL")
        if uid in seen_ids or title in seen_titles or url in seen_urls:
            raise ValueError("Duplicate story in reviewed corpus")
        seen_ids.add(uid)
        seen_titles.add(title)
        seen_urls.add(url)
        yield row


def require_corpus(records):
    data = list(checked(records))
    labels = Counter(row["reviewed_label"] for row in data)
    intensity = Counter(row["reviewed_intensity"] for row in data)
    short = {name: labels[name] for name in LABELS if labels[name] < MIN_PER_CLASS}
    if len(data) < MIN_ROWS or short or min(intensity[0], intensity[1]) < 5:
        raise ValueError(f"Training blocked: {len(data)}/{MIN_ROWS} reviewed headlines; "
                         f"below {MIN_PER_CLASS}/class: {short}; intensity counts: {dict(intensity)}")
    return data


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, nargs="?", default=CORPUS)
    path = parser.parse_args().path
    try:
        print("Eligible reviews:", len(require_corpus(rows(path) if path.exists() else ())))
    except ValueError as exc:
        raise SystemExit(str(exc))
