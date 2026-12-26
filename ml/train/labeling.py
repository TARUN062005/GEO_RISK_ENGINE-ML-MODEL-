"""Freeze an offline GDELT benchmark without creating training targets."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re
from urllib.parse import urlsplit, parse_qsl, urlencode

from ml.classifier_heuristic import _heuristic_classify, _LOGISTICS
from ml.train.corpus import LABELS, voted
from scripts.gdelt_weak_labels import QUEUE, ROOT_LABEL, THEMES, build

ROOT = QUEUE / "frozen-v1"
SOURCES = ("cameo", "gkg", "heuristic", "keyword")
CLASSES = (*LABELS, *_LOGISTICS)
PLAN = {"train": "20260901", "dev": "20261101", "calibration": "20261220"}
CALIBRATION = "Per-class sigmoid on calibration only; equal trial budgets on dev, three fixed seeds."


def annotate(row):
    votes = {source: defaultdict(list) for source in SOURCES}
    for source, codes, table in [("cameo", row["cameo_roots"], ROOT_LABEL),
                                 ("gkg", row["themes"], THEMES)]:
        for code in codes:
            if code in table:
                votes[source][table[code]].append(code)
    title = row["raw_text"].casefold()
    for label, score in _heuristic_classify(title).scores.items():
        if score:
            votes["heuristic"][label].append(score)
    patterns = {
        "airspace": r"\b(?:airspace|airports?|flights?|airlines?|aviation)\b",
        "piracy": r"\b(?:piracy|pirates?|(?:ship|vessel) hijack(?:s|ed|ing)?)\b",
        "safe": r"\b(?:recipe|crossword|horoscope|box office|nba|nfl|football|premier league|baseball|celebrity)\b",
    }
    disruption = re.search(r"\b(?:clos|disrupt|cancel|suspend|restrict|delay|ground|strike|shutdown|divert|ban)\w*\b", title)
    for label, pattern in patterns.items():
        match = re.search(pattern, title)
        if match and (label != "airspace" or disruption):
            votes["keyword"][label].append(match.group())
            if label == "airspace":
                votes["keyword"][label].append(disruption.group())
    return voted(row, votes)


def identities(row):
    url = urlsplit(row["source_url"])
    query = sorted((k, v) for k, v in parse_qsl(url.query)
                   if not k.startswith("utm_") and k not in ("gclid", "fbclid"))
    yield "url", url.netloc.lower(), url.path.rstrip("/"), urlencode(query)
    yield "title", " ".join(re.findall(r"\w+", row["raw_text"].casefold())) or row["event_id"]
    yield "event", row["event_id"]
    if row.get("canonical_event_id"):
        yield "canonical", row["canonical_event_id"]
    for code in row.get("gdelt_event_ids", []):
        yield "gdelt", code


def representatives(records):
    # Union transitive matches. Keep the first observation, never backfill future votes.
    parent, owner = [], {}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(records):
        parent.append(i)
        for key in identities(row):
            a, b = root(i), root(owner.setdefault(key, i))
            parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(records))]


def partition(stamp):
    return next((name for name, limit in PLAN.items() if stamp[:8] < limit), "test")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(folder=ROOT):
    if folder.exists():
        raise FileExistsError("Frozen snapshot already exists")
    archive = QUEUE / "archives"
    inputs, records = {}, []
    for gkg in sorted(archive.glob("*.gkg.csv.zip")):
        stamp = gkg.name.split(".")[0]
        events = archive / f"{stamp}.export.CSV.zip"
        for path in (events, gkg):
            inputs[path.name] = digest(path)
        for row in build(events, gkg):
            records.append(dict(row, observed=stamp))
    if not records:
        raise ValueError("No cached archives")
    groups = representatives(records)
    counts, splits, unmatched = Counter(), Counter(), Counter()
    hits = {s: Counter() for s in SOURCES}
    folder.mkdir(parents=True)
    with (folder/"events.jsonl").open("x", encoding="utf8") as out, \
         (folder/"unlabelled.jsonl").open("x", encoding="utf8") as pool, \
         (folder/"duplicates.jsonl").open("x", encoding="utf8") as duplicates:
        for i, row in enumerate(records):
            event = annotate(row)
            event["group"] = records[groups[i]]["event_id"]
            if groups[i] != i:
                duplicates.write(json.dumps(event)+"\n")
                continue
            event["split"] = partition(event["observed"])
            splits[event["split"]] += 1
            counts[min(2, len(event["suggested_labels"]))] += 1
            for source, values in event["votes"].items():
                hits[source].update(values.keys())
            unmatched.update(t for t in event["themes"] if t not in THEMES)
            line = json.dumps(event, sort_keys=True)+"\n"
            out.write(line)
            if not event["suggested_labels"]:
                pool.write(line)
    n = sum(counts.values())
    report = dict(observations=len(records), headlines=n, buckets=dict(counts), splits=dict(splits),
                  exclusive_utc_cutoffs=PLAN, comparison=CALIBRATION, production_eligible=False,
                  inputs=inputs, snapshot=digest(folder/"events.jsonl"),
                  rates={s: {k: dict(hits=c[k], rate=c[k]/n) for k in CLASSES} for s, c in hits.items()},
                  unmatched_themes=dict(unmatched.most_common()))
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(n, counts, splits, unmatched.most_common(5))


if __name__ == "__main__":
    freeze()
