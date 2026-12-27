"""Official advisory intake. Run with --cached to replay the local source snapshot.
No approval or evaluation promotion. Only reviewed source types enter staging.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import re
from urllib.request import Request, urlopen

from scripts import validate_candidates as v
from scripts.fetch_rare_feeds import candidate, entries

BASE = v.DATA / "candidate-ai-staging"
CACHE = BASE / "advisory-cache"
OUT = BASE / "prospective-candidates-batch2.jsonl"
# Narrow selection of incident notices. A threat report or court action
# alone does not establish an incident. Keep these as review hints only.
RSS = {
    "news": ("UK NCSC", "cyber", "https://www.ncsc.gov.uk/api/1/services/v1/news-rss-feed.xml",
             r"active exploitation|incident affecting ASOS|exploitation of vulnerabilities affecting Citrix|"
             r"China-linked malicious actors|spyware used by Iranian|zero-click|global targeting of Fortinet"),
    "reports": ("UK NCSC", "cyber", "https://www.ncsc.gov.uk/api/1/services/v1/report-rss-feed.xml", r"^Incident affecting "),
    "police": ("Counter Terrorism Policing", "terrorism", "https://www.counterterrorism.police.uk/feed/",
               r"^Terrorist attack in "),
    "canal": ("Panama Canal Authority", "shipping", "https://pancanal.com/en/feed/",
              r"draft adjustment|transit suspension|closure of"),
}
# Curated official publication endpoints. Use first_published_at, never updated_at.
GOV = {
    "pir0": ("piracy", "https://www.gov.uk/api/content/government/news/hms-montrose-aids-german-ship-after-pirate-attack"),
    "pir3": ("piracy", "https://www.gov.uk/api/content/government/news/hms-monmouth-aids-ship-under-pirate-attack"),
    "pir24": ("piracy", "https://www.gov.uk/api/content/government/news/royal-navy-saves-spanish-vessel-from-pirate-attack"),
    "pir36": ("piracy", "https://www.gov.uk/api/content/government/news/hms-cornwall-rescues-hostages-from-pirates"),
    "ter3": ("terrorism", "https://www.gov.uk/api/content/government/news/uk-ambassador-condemns-terrorist-attack-in-mogadishu"),
    "ter4": ("terrorism", "https://www.gov.uk/api/content/government/news/foreign-secretary-condemns-pakistan-terrorist-attack"),
    "ter5": ("terrorism", "https://www.gov.uk/api/content/government/news/foreign-office-minister-condemns-terrorist-attack-in-beirut"),
    "dipl2": ("military", "https://www.gov.uk/api/content/government/news/uk-and-oman-sign-historic-joint-defence-agreement"),
    "hc2": ("airspace", "https://www.gov.uk/api/content/government/speeches/glasgow-2014-commonwealth-games-airspace-restrictions"),
    "hc3": ("airspace", "https://www.gov.uk/api/content/government/news/olympics-airspace-restrictions-begin"),
    "attack57": ("terrorism", "https://www.gov.uk/api/content/government/news/threat-level-increase-following-antisemitic-terror-attack"),
}


def fetch(key, address, cached):
    path = CACHE / key
    if cached:
        return path.read_bytes(), datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    req = Request(address, headers={"User-Agent": "RouteGuardianResearch/1.0"})
    with urlopen(req, timeout=15) as response:
        data = response.read(4_000_001)
    if len(data) > 4_000_000:
        raise ValueError
    return data, datetime.now(timezone.utc)


def leads(cached, counts):
    for key, (publisher, category, address, pattern) in RSS.items():
        try:
            body, observed = fetch(key, address, cached)
            records = list(entries(body))
        except Exception as err:
            print(key, "skipped", getattr(err, "code", type(err).__name__))
            continue
        counts["fetched"] += len(records)
        for record in records:
            if re.search(pattern, record[0] or "", re.I):
                yield publisher, category, record, observed
            else:
                counts["screened_out"] += 1
    for key, (category, address) in GOV.items():
        try:
            body, observed = fetch(key, address, cached)
            doc = json.loads(body)
            record = (doc["title"], "https://www.gov.uk" + doc["base_path"],
                      doc["first_published_at"], doc["content_id"])
        except Exception as err:
            print(key, "skipped", getattr(err, "code", type(err).__name__))
            continue
        counts["fetched"] += 1
        yield "GOV.UK", category, record, observed


def grams(text):
    s = v.title(text)
    return set(zip(s, s[1:], s[2:]))


def read(path):
    with path.open(encoding="utf8") as stream:
        return list(map(json.loads, stream))


def main(cached):
    protected = v.read_index(BASE / "holdout-hashes.json")
    index, missing = v.existing()
    if missing or len(index["item"]) != 4443:
        raise ValueError("Reference coverage incomplete")
    titles = [grams(r["headline"]) for name in ("supplemented-train", "dev", "calibration")
              for r in read(BASE / "kaggle-train-only" / (name + ".jsonl"))]

    def remember(row):
        for k, value in v.keys(row).items():
            index[k].add(value)
        titles.append(grams(row["headline"]))

    for name in ("prospective-candidates.jsonl", "prospective-approved.jsonl"):
        for row in read(BASE / name):
            remember(row)

    def check(row):
        keys = v.keys(row)
        if any(h in protected[k] for k, h in keys.items()):
            return "holdout"
        if any(h in index[k] for k, h in keys.items()):
            return "duplicate"
        g = grams(row["headline"])
        if any(2 * len(g & other) > .90 * (len(g) + len(other)) for other in titles):
            return "near_duplicate"
        if (row["split"] != "prospective" or row["status"] != "unreviewed"
                or row["eligible_for_evaluation"] is not False or row["production_eligible"] is not False
                or row["labels"] or row["proposed_split"] is not None
                or datetime.fromisoformat(row["published_utc"]) > datetime.fromisoformat(row["first_observed_utc"])):
            return "invalid"
        remember(row)
        return None

    previous = read(OUT) if OUT.exists() else []
    for row in previous:
        if check(row):
            raise ValueError("Existing batch failed validation")
    counts = Counter()
    added = []
    for source, category, record, observed in leads(cached, counts):
        try:
            row = candidate(source, category, record, observed)
            row.update(split="prospective", proposed_split=None, status="unreviewed",
                       military_hard_negative_candidate=category in {"military", "piracy"},
                       review_role="defence diplomacy control" if category == "military" else "incident candidate",
                       archival_publication=row["published_utc"][:10] < "2026-01-01")
            issue = check(row)
        except (TypeError, ValueError, OverflowError):
            issue = "invalid"
        if issue:
            counts[issue] += 1
        else:
            added.append(row)
    if added:
        with OUT.open("a", encoding="utf8") as stream:
            for row in added:
                stream.write(json.dumps(row) + "\n")
    saved = read(OUT)
    if saved != previous + added:
        raise ValueError("Write verification failed")
    print(dict(counts), "added", len(added), "validated", len(saved))
    print(dict(Counter(r["target_category"] for r in saved)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true")
    main(parser.parse_args().cached)
