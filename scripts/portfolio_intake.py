"""Local quarantine only. Nothing in this queue is a release label."""
from collections import Counter
from datetime import datetime, timezone
import json
from urllib.parse import urlencode

from scripts.collect_independent_eval import BASE, feeds, references, sources, make_lead


def gov():
    for query in ("port closure", "military deployment", "protests", "sanctions",
                  "terrorist attack", "airspace closure", "cyber attack", "piracy",
                  "earthquake", "ceasefire", "armed conflict", "trade agreement"):
        url = "https://www.gov.uk/api/search.json?" + urlencode(dict(
            q=query, fields="title,link,public_timestamp", count=50, filter_format="press_release"))

        def records(body):
            for r in json.loads(body)["results"]:
                if r.get("public_timestamp") and r.get("link", "").startswith("/"):
                    yield None, (r["title"], "https://www.gov.uk"+r["link"],
                                 r["public_timestamp"], r["link"])
        yield "gov-"+query, "GOV.UK", url, records


def main():
    screen, _, _ = references()
    for pattern in ("independent-candidates*.jsonl", "cal-expansion-batch*.jsonl",
                    "rare-train-expansion.jsonl", "portfolio-intake-??????????????.jsonl"):
        for path in BASE.glob(pattern):
            for row in feeds.read(path):
                screen.check(row, reference=True)
    out = BASE / datetime.now(timezone.utc).strftime("portfolio-intake-%Y%m%d%H%M%S.jsonl")
    with out.open("x", encoding="utf8") as stream:
        for key, publisher, url, adapter in [*sources(), *gov()]:
            counts = Counter()
            try:
                body, now = feeds.fetch(key, url, False)
                for hint, record in adapter(body):
                    try:
                        row = make_lead(key, publisher, hint, record, now)
                        reason = screen.check(row)
                    except (ValueError, TypeError, OverflowError):
                        counts["invalid"] += 1
                        continue
                    counts[reason or "new"] += 1
                    if not reason:
                        row.update(split="quarantine", rights_check="pending",
                                   suggested_category=None, suggested_source=None)
                        print(json.dumps(row), file=stream)
            except Exception as exc:
                counts["error-"+str(getattr(exc, "code", type(exc).__name__))] += 1
            print(key, dict(counts), flush=True)


if __name__ == "__main__":
    main()
