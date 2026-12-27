"""Interactive review of local GDELT queues or unreviewed MongoDB events."""
import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
import json
import random
import re
from contextlib import ExitStack

from ml.train.corpus import LABELS, CORPUS, checked, rows
from scripts.gdelt_weak_labels import QUEUE, key

HISTORY = QUEUE / "human.jsonl"
ELIGIBLE = {"seeded": {"$ne": True}, "source": {"$in": ["gdelt", "rss", "newsapi", "gnews"]},
            "ml.classification_method": {"$ne": "seed"}, "source_url": {"$regex": "^https?://"}}
UNREVIEWED = {"reviewed_label": None, "reviewed_intensity": None}


def stratify(events):
    buckets = defaultdict(deque)
    for event in events:
        guesses = event.get("suggested_labels") or [event.get("ml", {}).get("label", "unclassified")]
        buckets[event.get("review_bucket") or guesses[0]].append(event)
    groups = sorted(buckets.values(), key=len)
    for group in groups:
        random.shuffle(group)
    while groups:
        for group in groups:
            yield group.popleft()
        groups = [group for group in groups if group]


def terminal(value):
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", str(value))


def snapshot(event):
    fields = ("raw_text", "source_url", "publisher", "source", "canonical_event_id",
              "suggested_labels", "review_bucket", "heuristic_guess", "keyword_hints", "gdelt_suggestions", "suggested_intensity", "batches", "title_source",
              "reviewed_label", "reviewed_intensity", "reviewed_by", "reviewed_at", "review_source")
    row = {k: event[k] for k in fields if k in event}
    if isinstance(row.get("reviewed_at"), datetime):
        row["reviewed_at"] = row["reviewed_at"].astimezone(timezone.utc).isoformat()
    row.update(event_id=str(event.get("_id") or event.get("event_id") or ""),
               domain="headline", status="reviewed")
    if event.get("domain", "headline") != "headline" or event.get("status", "reviewed") not in {"pending", "reviewed"}:
        raise ValueError("Only headline events are eligible")
    if event.get("review_source") == "gdelt-weak":
        row["suggestion_source"] = "gdelt-weak"
    return row


def prompt(event, reviewer):
    print("\n", terminal(event["raw_text"]), "\n", terminal(event.get("publisher", "")),
          terminal(event["source_url"]))
    verification = event.get("verification") or {}
    print("Credibility:", verification.get("credibility_score", "unknown"),
          "Suggestions:", terminal(event.get("suggested_labels") or event.get("ml", {}).get("label")),
          "Weak intensity:", event.get("suggested_intensity", "unknown"))
    print(" / ".join(LABELS))
    while True:
        answer = input("Label and intensity (0/1), Enter skips, q quits: ").strip().lower()
        if answer == "q":
            raise SystemExit(0)
        if not answer:
            return None
        parts = answer.split()
        if parts == ["safe", "1"]:
            print("Negative examples require intensity 0.")
            continue
        if len(parts) == 2 and parts[0] in LABELS and parts[1] in ("0", "1"):
            return dict(reviewed_label=parts[0], reviewed_intensity=int(parts[1]),
                        review_source="human", reviewed_by=reviewer,
                        reviewed_at=datetime.now(timezone.utc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mongo", action="store_true", help="Explicitly enable MongoDB review")
    parser.add_argument("--queue", type=Path, default=next((QUEUE/name for name in ("priority.jsonl","batch.jsonl") if (QUEUE/name).exists()), QUEUE/"gdelt.jsonl"))
    parser.add_argument("--reviewer")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--export", type=Path, nargs="?", const=CORPUS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--blind", choices=["A", "B"])
    group.add_argument("--agreement", action="store_true")
    group.add_argument("--export-blind", action="store_true")
    args = parser.parse_args()
    if args.blind or args.agreement or args.export_blind:
        if args.mongo or args.export:
            parser.error("Blind review is local only and separate from production export")
        from scripts.blind_review import export, run, ROOT
        if args.export_blind:
            return export()
        return run(ROOT, args.blind, args.reviewer, args.limit, args.agreement)
    history = list(checked(rows(HISTORY))) if HISTORY.exists() else []
    with ExitStack() as stack:
        collection = None
        if args.mongo:
            from config.settings import MONGO_URI, MONGO_DB, MONGO_COLLECTION
            from pymongo import MongoClient
            client = stack.enter_context(MongoClient(MONGO_URI, tz_aware=True, serverSelectionTimeoutMS=8000))
            collection = client[MONGO_DB][MONGO_COLLECTION]
            history.extend(snapshot(e) for e in collection.find({**ELIGIBLE, "review_source": "human"}))
        if args.export:
            verified = list(checked(history))
            if not verified:
                raise SystemExit("No human reviews to export")
            args.export.parent.mkdir(parents=True, exist_ok=True)
            with args.export.open("x", encoding="utf8") as out:
                for record in verified:
                    out.write(json.dumps(record, ensure_ascii=False, sort_keys=True)+"\n")
            print("Exported human reviews:", len(verified))
            return
        if not args.reviewer or not args.reviewer.strip() or args.limit < 1:
            parser.error("Provide --reviewer ID and a positive --limit")
        if collection is None:
            candidates = rows(args.queue)
        else:
            candidates = collection.find({**ELIGIBLE, **UNREVIEWED})
        seen = {r["event_id"] for r in history}
        count = 0
        for event in stratify(candidates):
            if collection is None and not (event.get("source") == "gdelt" and
                    event.get("domain") == "headline" and event.get("review_source") == "gdelt-weak"
                    and event.get("status") == "pending"):
                raise ValueError("Expected pending GDELT headlines")
            if not event.get("raw_text") or not key(event.get("source_url", "")):
                continue
            record = snapshot(event)
            if record["event_id"] in seen:
                continue
            count += 1
            decision = prompt(event, args.reviewer.strip())
            if decision:
                record.update(decision, reviewed_at=decision["reviewed_at"].isoformat())
                try:
                    list(checked([*history, record]))
                except ValueError as exc:
                    print("Skipped:", exc)
                    continue
                if collection is None:
                    HISTORY.parent.mkdir(parents=True, exist_ok=True)
                    with HISTORY.open("a", encoding="utf8") as f:
                        f.write(json.dumps(record, ensure_ascii=False)+"\n")
                else:
                    result = collection.update_one({**ELIGIBLE, **UNREVIEWED, "_id": event["_id"],
                                                    "raw_text": event["raw_text"], "source_url": event["source_url"]},
                                                   {"$set": {**decision, "schema_version": "6"}})
                    if not result.matched_count:
                        print("Already reviewed or changed, skipped")
                        continue
                seen.add(record["event_id"])
                history.append(record)
            if count >= args.limit:
                break


if __name__ == "__main__":
    main()
