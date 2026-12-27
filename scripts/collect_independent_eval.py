"""Collect review leads only. Dry runs write aggregate coverage, never candidates."""
import argparse
from datetime import date
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re

from scripts import fetch_incident_advisories as feeds
from scripts import validate_candidates as v
from scripts.independent_adapters import ADAPTERS

BASE = feeds.BASE
CATEGORIES = ("cyber", "piracy", "airspace", "shipping", "terrorism")
GAPS = {"CISA": "previous HTTP 403; skipped, not retested"}
# Reuse official endpoints and parsers, without Batch 2's story-specific filters.
SIGNALS = {
    "cyber": r"exploit|compromis|breach|spyware|phishing|ransomware|incident|attack|malicious|targeting",
    "shipping": r"draft adjustment|suspension|closure|disrupt|restriction|transit limit|delays?",
    "terrorism": r"terror(?:ist)? attack|terrorism incident|terrorist incident",
}


def signature(row):
    text = row["headline"]
    words = set(v.title(text).split()) - {"a", "an", "in", "on", "the", "of", "at", "to"}
    return feeds.grams(text), words


class Screening:
    def __init__(self, protected, known=None):
        self.protected = protected
        self.known = known if known is not None else v.empty_index()
        self.guids = set()
        self.titles = []

    def check(self, row, reference=False):
        keys = v.keys(row)
        guid = row.get("source_event_id")
        grams, words = signature(row)
        if not reference:
            if any(h in self.protected[k] for k, h in keys.items()):
                return "holdout"
            if any(h in self.known[k] for k, h in keys.items()):
                return "duplicate"
            if guid and guid in self.guids:
                return "same_event"
            for old, tokens in self.titles:
                if 2 * len(old & grams) > .9 * (len(old) + len(grams)):
                    return "near_duplicate"
                # Conservative syndication screen, including reordered headlines.
                shared = len(tokens & words)
                if shared >= 5 and shared >= .8 * max(len(words), len(tokens)):
                    return "same_event"
        for k, h in keys.items():
            self.known[k].add(h)
        if guid:
            self.guids.add(guid)
        self.titles.append((grams, words))
        return None


def references():
    known, unresolved = v.existing()
    if unresolved or len(known["item"]) != 4443:
        raise ValueError("Incomplete frozen URL or item index")
    screen = Screening(v.read_index(BASE / "holdout-hashes.json"), known)
    export = BASE / "colab-final-export"
    summary = json.loads((export / "export-summary.json").read_bytes())
    path = export / "train_expanded.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["files"][path.name]:
        raise ValueError("Expanded training checksum mismatch")
    train = feeds.read(path)
    if len(train) != 3282 or len({r["item"] for r in train}) != 3282:
        raise ValueError("Invalid training inventory")
    counts = {path.name: len(train)}
    positives = {}
    for split, n in (("dev", 596), ("calibration", 599)):
        rows = feeds.read(BASE / "kaggle-train-only" / (split + ".jsonl"))
        if len(rows) != n:
            raise ValueError("Incomplete " + split)
        counts[split] = n
        positives[split] = Counter(k for r in rows if "unknown" not in r["labels"]
                                   for k in set(r["labels"]))
        screen.titles.extend(map(signature, rows))
    for r in train:
        known["item"].add(v.digest(r["item"]))
        known["headline"].add(v.digest(v.title(r["headline"])))
        if r.get("url"):
            known["url"].add(v.digest(v.url(r["url"])))
        if r.get("event_group"):
            known["event_group"].add(v.digest(r["event_group"]))
        screen.titles.append(signature(r))
    for name in ("prospective-approved", "archival-approved", "prospective-candidates",
                 "prospective-candidates-batch2", "prospective-candidates-batch3"):
        rows = feeds.read(BASE / (name + ".jsonl"))
        counts[name] = len(rows)
        for row in rows:
            screen.check(row, reference=True)
    return screen, counts, positives


def deficits(positives, target):
    return {k: {split: max(0, target - counter[k]) for split, counter in positives.items()}
            for k in CATEGORIES}


def sources():
    for key, (publisher, category, url, _) in feeds.RSS.items():
        def rss(body, hint=category):
            for record in feeds.entries(body):
                title = record[0]
                matched = isinstance(title, str) and re.search(SIGNALS[hint], title, re.I)
                yield hint if matched else None, record
        yield key, publisher, url, rss
    for key, source in ADAPTERS.items():
        yield key, *source


def make_lead(key, publisher, category, record, observed):
    if key == "recaap":
        title, link, stamp, guid = record
        if not stamp or date.fromisoformat(stamp) > observed.date():
            raise ValueError("Unknown issue date")
        row = dict(v.TEMPLATE, headline=title, publisher=publisher, canonical_url=link,
                   source_event_id=guid, item="feed-" + v.digest(link),
                   publication_date=stamp, publication_precision="day",
                   first_observed_utc=observed.isoformat(),
                   normalized_title_sha256=v.digest(v.title(title)),
                   event_group="provisional-" + v.digest(v.title(title)))
    else:
        row = feeds.candidate(publisher, category, record, observed)
    row.update(split="independent", status="unreviewed", review_source="unreviewed",
               proposed_split=None, target_category=None, suggested_category=category,
               suggested_source=key, eligible_for_evaluation=False, production_eligible=False)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-per-category", type=int, default=20)
    parser.add_argument("--exclude-training", action="store_true", required=True)
    parser.add_argument("--deduplicate-events", action="store_true", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.target_per_category < 1:
        parser.error("Target must be positive")
    screen, counts, positives = references()
    queue = BASE / "independent-candidates.jsonl"
    for prior in (queue, BASE / "independent-review.jsonl"):
        if prior.exists():
            for row in feeds.read(prior):
                screen.check(row, reference=True)
    stats = {}
    leads = []
    for key, publisher, url, adapter in sources():
        counter = stats[key] = Counter()
        try:
            body, observed = feeds.fetch(key, url, False)
            records = list(adapter(body))
            if not records:
                raise ValueError("No parseable records")
        except Exception as exc:
            stats[key] = {"failed": getattr(exc, "code", type(exc).__name__)}
            continue
        counter["fetched"] = len(records)
        for category, record in records:
            if not category:
                counter["screened_out"] += 1
                continue
            try:
                row = make_lead(key, publisher, category, record, observed)
                issue = screen.check(row)
            except (ValueError, TypeError, OverflowError):
                counter["invalid"] += 1
                continue
            counter[issue or "leads"] += 1
            if not issue:
                leads.append(row)
    gaps = deficits(positives, args.target_per_category)
    report = dict(observed=datetime.now(timezone.utc).isoformat(), dry_run=args.dry_run,
                  target_per_split=args.target_per_category, reference_rows=counts,
                  sources=stats, unavailable=GAPS, remaining=gaps,
                  total_remaining=sum(sum(g.values()) for g in gaps.values()),
                  unreviewed=Counter(r["suggested_category"] for r in leads))
    if not args.dry_run and leads:
        with queue.open("a", encoding="utf8") as stream:
            for row in leads:
                stream.write(json.dumps(row) + "\n")
    text = json.dumps(report, indent=2)
    report_name = "independent-coverage.json" if args.dry_run else "independent-export.json"
    (BASE / report_name).write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
