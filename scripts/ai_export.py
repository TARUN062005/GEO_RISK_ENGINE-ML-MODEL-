"""Validate the blind batches and build isolated, hash-bound experimental inputs."""
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile, ZIP_DEFLATED

from ml.artifacts_io import EXPERIMENTAL_AI
from ml.train.corpus import LABELS, rows
from ml.train.labeling import ROOT, digest
from scripts.ai_audit import OUT
from scripts.ai_sample import draw
from scripts.blind_review import QUEUE, parse

DEST = Path("data/candidate-ai")


def title_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    main = re.split(r"\s+[|\u2013\u2014-]\s+", text)[0]
    return " ".join(re.findall(r"\w+", main if len(main.split()) >= 5 else text))


def checked_batches(name, path):
    token = digest(path)
    items = list(rows(path))
    folder = OUT/name
    files = sorted(folder.glob("*.jsonl"))
    if [p.stem for p in files] != [f"{i:05}" for i in range(0, len(items), 50)]:
        raise ValueError(f"Incomplete batch series for {name}")
    for i, file in enumerate(files):
        for item, r in zip(items[i*50:i*50+50], rows(file), strict=True):
            if (r["item"] != item["item"] or r["queue"] != token or r["review_source"] != "ai"
                    or r["status"] != "ai_reviewed" or r["model"] != "GPT-6"
                    or not isinstance(r["uncertain"], bool)):
                raise ValueError(f"Invalid provenance in {file}")
            date.fromisoformat(r["date"])
            parse(" ".join([",".join(r["labels"]), r["relevance"], ",".join(r["modes"]),
                            r["effect"], r["incident_status"]]))
            yield item, r


def export():
    audit = list(checked_batches("audit", ROOT/QUEUE))
    seen = {item["item"] for item, _ in audit}
    if len(seen) != 600:
        raise ValueError("Invalid audit")
    keys = {title_key(item["headline"]) for item, _ in audit}
    samples = iter(rows(ROOT/"sampling.jsonl"))
    splits = defaultdict(list)
    removed, sizes = Counter(), Counter()
    uncertain = sum(r["uncertain"] for _, r in audit)
    for name, batch in draw():
        for (expected, meta), (item, r) in zip(batch, checked_batches(name, ROOT/(name+".jsonl")), strict=True):
            if expected != item or next(samples, None) != meta or item["item"] in seen:
                raise ValueError("Split, weight or identity mismatch")
            seen.add(item["item"])
            sizes[name] += 1
            uncertain += r["uncertain"]
            key = title_key(item["headline"])
            if not key or key in keys:
                removed[name] += 1
                continue
            keys.add(key)
            splits[meta["split"]].append(dict(**item, weight=meta["combined_weight"],
                labels=r["labels"], relevance=r["relevance"], review_source="ai", status="ai_reviewed",
                date=r["date"], model=r["model"], uncertain=r["uncertain"]))
    if next(samples, None) is not None:
        raise ValueError("Unexpected extra weights")
    print("Total", len(seen), "uncertain", uncertain, sizes, "title exclusions", removed)
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = dict(status=EXPERIMENTAL_AI, production_eligible=False, classes=LABELS,
                    sampling_hash=digest(ROOT/"sampling.jsonl"), files={})
    for split, data in splits.items():
        path = DEST/f"{split}.jsonl"
        path.write_bytes("".join(json.dumps(r)+"\n" for r in data).encode())
        manifest["files"][path.name] = digest(path)
        print(split, len(data), Counter(k for r in data for k in r["labels"]),
              Counter(r["relevance"] for r in data))
    card = DEST/"experimental-ai.json"
    card.write_bytes(json.dumps(manifest, indent=2).encode())
    print("Manifest", digest(card))
    with ZipFile(DEST/"experimental-ai.zip", "w", ZIP_DEFLATED) as z:
        for name in [card.name, *manifest["files"]]:
            z.write(DEST/name, name)


if __name__ == "__main__":
    export()
