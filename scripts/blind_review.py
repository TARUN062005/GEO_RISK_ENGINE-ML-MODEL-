"""Isolated local double review. Never writes a training corpus."""
from datetime import datetime, timezone
import json
import random
import re

from ml.train.corpus import LABELS, rows
from ml.train.labeling import ROOT, digest

MODES = ("road", "sea", "air")
EFFECTS = ("closure", "delay", "restriction", "damage", "other", "none", "unknown")
STATUS = ("active", "planned", "resolved", "cancelled", "unknown")
RELEVANCE = ("yes", "no", "unknown")
FIELDS = ("labels", "relevance", "modes", "effect", "status")
QUEUE = "blind-600.jsonl"


def export(folder=ROOT):
    source = folder / "events.jsonl"
    report = json.loads((folder/"report.json").read_text())
    if digest(source) != report["snapshot"]:
        raise ValueError("Frozen split changed")
    pool = [dict(item=r["group"], headline=r["raw_text"]) for r in rows(source)
            if r["split"] == "train"]
    if len(pool) != len({r["item"] for r in pool}):
        raise ValueError("Duplicate event groups")
    sample = random.Random(854078).sample(pool, 600)
    path = folder / QUEUE
    with path.open("x", encoding="utf8") as out:
        for item in sample:
            out.write(json.dumps(item, ensure_ascii=False)+"\n")
    with (folder/"blind.sha256").open("x") as f:
        f.write(digest(path))
    print(path, len(sample), digest(path))


def choices(text, allowed):
    values = text.split(",")
    if not values or len(set(values)) != len(values) or not set(values) <= set(allowed):
        raise ValueError("Invalid or repeated choice")
    return sorted(values)


def parse(answer):
    topics, relevance, modes, effect, status = answer.strip().lower().split()
    labels = choices(topics, (*LABELS, "unknown"))
    modes = choices(modes, (*MODES, "unknown", "none"))
    for values, exclusive in [(labels, {"safe", "unknown"}), (modes, {"none", "unknown"})]:
        if len(values) > 1 and exclusive.intersection(values):
            raise ValueError("Exclusive choices must stand alone")
    if relevance not in RELEVANCE or effect not in EFFECTS or status not in STATUS:
        raise ValueError("Invalid relevance, effect or status")
    if labels == ["safe"] and relevance != "no":
        raise ValueError("Safe requires no freight relevance")
    if relevance == "no" and (modes != ["none"] or effect != "none"):
        raise ValueError("Irrelevant requires none for modes and effect")
    if relevance == "yes" and modes == ["none"]:
        raise ValueError("Use unknown for uncertain mode")
    return dict(labels=labels, relevance=relevance, modes=modes, effect=effect, status=status)


def agreement(a, b):
    paired = sorted(a.keys() & b.keys())
    result = dict(A=len(a), B=len(b), paired=len(paired))
    if not paired:
        return result
    result["exact"] = {k: sum(a[i][k] == b[i][k] for i in paired)/len(paired) for k in FIELDS}
    result["needs_resolution"] = [i for i in paired if any(
        a[i][k] != b[i][k] or a[i][k] in ("unknown", ["unknown"]) for k in FIELDS)]
    return result


def run(folder, slot, reviewer, limit, report=False):
    path = folder / QUEUE
    token = digest(path)
    if token != (folder/"blind.sha256").read_text():
        raise ValueError("Audit queue changed")
    queue = {r["item"]: r["headline"] for r in rows(path)}
    if len(queue) != 600:
        raise ValueError("Expected 600 unique items")
    files = {s: folder/f"review-{s}.jsonl" for s in ("A", "B")}
    owners, history = {}, {"A": {}, "B": {}}
    for s, file in files.items():
        if not file.exists():
            continue
        for r in rows(file):
            uid = r["item"]
            if (uid not in queue or r["queue"] != token or uid in history[s]
                    or r["slot"] != s or owners.setdefault(s, r["reviewer"]) != r["reviewer"]):
                raise ValueError("Invalid review history")
            history[s][uid] = r
    if len(set(owners.values())) != len(owners):
        raise ValueError("Two distinct reviewers required")
    if report:
        print(json.dumps(agreement(history["A"], history["B"]), indent=2))
        return
    reviewer = (reviewer or "").strip().casefold()
    if not reviewer or limit < 1 or owners.setdefault(slot, reviewer) != reviewer or len(
            set(owners.values())) != len(owners):
        raise ValueError("Use two distinct stable reviewer IDs, one per slot, and a positive limit")
    print("labels relevance modes effect status   (comma lists, Enter skips, q quits)")
    print("Labels", *LABELS, "unknown")
    print("Relevance", *RELEVANCE, "Modes", *MODES, "none unknown")
    print("Effect", *EFFECTS, "Status", *STATUS)
    for uid, headline in queue.items():
        if uid in history[slot]:
            continue
        print(re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", headline))
        while True:
            answer = input("> ").strip()
            if answer.lower() == "q":
                return
            if not answer:
                break
            try:
                decision = parse(answer)
            except ValueError as exc:
                print(exc)
                continue
            decision.update(item=uid, reviewer=reviewer, slot=slot, queue=token,
                            at=datetime.now(timezone.utc).isoformat())
            with files[slot].open("a", encoding="utf8") as out:
                out.write(json.dumps(decision)+"\n")
            break
        limit -= 1
        if limit == 0:
            return
