"""Run python -m scripts.fetch_rare_feeds [--dry-run]. No automatic promotion.

Feed categories are retrieval hints only. Add JSON Feed sources to FEEDS
using (publisher, category, https_url). Outside frozen windows, proposed_split
stays null and the intake validator intentionally refuses promotion.
"""
import argparse
import json
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

from scripts.validate_candidates import DATA, TEMPLATE, digest, keys, title

OUTPUT = DATA / "candidate-ai-staging/fetched-candidates.jsonl"
FEEDS = [
    ("Simple Flying", "airspace", "https://simpleflying.com/feed/"),
    ("The Guardian", "terrorism", "https://www.theguardian.com/world/terrorism/rss"),
    ("CISA", "cyber", "https://www.cisa.gov/cybersecurity-advisories/all.xml"),
    ("UK NCSC", "cyber", "https://www.ncsc.gov.uk/api/1/services/v1/all-rss-feed.xml"),
    ("gCaptain", "piracy", "https://gcaptain.com/tag/piracy/feed/"),
    ("Hellenic Shipping News", "shipping",
     "https://www.hellenicshippingnews.com/category/shipping-news/port-news/feed/"),
]


def entries(body):
    if body.lstrip().startswith(b"{"):
        for item in json.loads(body)["items"]:
            if isinstance(item, dict):
                yield item.get("title"), item.get("url"), item.get("date_published"), item.get("id")
        return
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper() or b"\x00" in body:
        raise ValueError
    root = ET.fromstring(body)
    if root.tag.split("}")[-1] not in ("rss", "feed", "RDF"):
        raise ValueError
    for item in root.iter():
        if item.tag.split("}")[-1] not in ("item", "entry"):
            continue
        link = item.find("{*}link")
        href = (link.get("href") or link.text) if link is not None else None
        yield (item.findtext("{*}title"), href,
               item.findtext("{*}pubDate") or item.findtext("{*}published"),
               item.findtext("{*}guid") or item.findtext("{*}id"))


def candidate(source, category, entry, now):
    headline, link, stamp, guid = entry
    if not all(isinstance(v, str) and v.strip() for v in (headline, link, stamp)):
        raise ValueError
    try:
        published = datetime.fromisoformat(stamp)
    except ValueError:
        published = parsedate_to_datetime(stamp)
    if published.utcoffset() is None or published > now or not title(headline):
        raise ValueError
    day = now.date().isoformat()
    split = None
    if "2026-09-01" <= day < "2026-12-20":
        split = "dev" if day < "2026-11-01" else "calibration"
    h = digest(title(headline))
    return dict(TEMPLATE, item="feed-" + digest(link), headline=headline.strip(),
                publisher=source, canonical_url=link, source_event_id=str(guid) if guid else None,
                published_utc=published.astimezone(timezone.utc).isoformat(),
                first_observed_utc=now.isoformat(), normalized_title_sha256=h,
                event_group="provisional-" + h, proposed_split=split, target_category=category,
                reason="Feed lead only. Check incident, event grouping, rights and eligibility.")


def collect(dry_run=False):
    seen = set()
    def duplicate(row):
        hashes = keys(row)
        pair = {hashes["headline"], hashes["url"]}
        if seen.intersection(pair):
            return True
        seen.update(pair)
        return False

    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf8") as existing:
            for line in existing:
                duplicate(json.loads(line))
    new = []
    successes = 0
    for source, category, address in FEEDS:
        try:
            req = Request(address, headers={"User-Agent": "RouteGuardianResearch/1.0"})
            with urlopen(req, timeout=15) as response:
                body = response.read(4_000_001)
            if len(body) > 4_000_000:
                raise ValueError
            items = list(entries(body))
        except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
            print(source, "unavailable", getattr(exc, "code", type(exc).__name__))
            continue
        successes += 1
        start = len(new)
        duplicates = invalid = 0
        now = datetime.now(timezone.utc)
        for entry in items:
            try:
                row = candidate(source, category, entry, now)
                if not duplicate(row):
                    new.append(row)
                else:
                    duplicates += 1
            except (ValueError, TypeError, OverflowError, IndexError):
                invalid += 1
        print(source, len(new)-start, "new leads from", len(items),
              "duplicates", duplicates, "invalid", invalid)
    if not successes:
        raise SystemExit("No feeds available")
    if new and not dry_run:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("a", encoding="utf8") as stream:
            for row in new:
                stream.write(json.dumps(row) + "\n")
    print("Dry run" if dry_run else "Staged", len(new))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    collect(parser.parse_args().dry_run)
