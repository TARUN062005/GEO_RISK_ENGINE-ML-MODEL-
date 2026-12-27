"""Offline only. Run python -m scripts.build_holdout_hashes when authorized.

Output is private. Unsalted matching hashes can be guessed from public titles.
"""
import json
import os
import tempfile
from pathlib import Path

from scripts.validate_candidates import DATA, FIELDS, keys, title

SOURCE = DATA / "candidate-ai/test.jsonl"
ARCHIVE = DATA / "review_queue/frozen-v1/events.jsonl"
OUTPUT = DATA / "candidate-ai-staging/holdout-hashes.json"


def build(source, archive, output):
    # Only retain matching keys. Never serialize labels or raw rows.
    pending = {}
    with source.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            item = row["item"].strip()
            if not item or item in pending or not title(row["headline"]):
                raise ValueError
            pending[item] = dict(item=item, headline=row["headline"],
                                 canonical_url=row.get("canonical_url") or row.get("source_url"),
                                 event_group=row.get("event_group") or row.get("group"))
    if not pending:
        raise ValueError
    missing = {i for i, r in pending.items() if not r["canonical_url"] or not r["event_group"]}
    if missing:
        with archive.open(encoding="utf-8-sig") as stream:
            for line in stream:
                meta = json.loads(line)
                item = meta.get("event_id")
                if item not in missing:
                    continue
                r = pending[item]
                if title(meta["raw_text"]) != title(r["headline"]):
                    raise ValueError
                r["canonical_url"] = r["canonical_url"] or meta["source_url"]
                r["event_group"] = r["event_group"] or meta["group"]
                missing.remove(item)
                if not missing:
                    break
    if missing:
        raise ValueError
    index = {field: [] for field in FIELDS}
    for row in pending.values():
        if not row["event_group"].strip():
            raise ValueError
        for field, value in keys(row).items():
            index[field].append(value)
    # Independent ordering prevents cross-field linkage by row number.
    for values in index.values():
        values.sort()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, mode="w") as tmp:
        path = Path(tmp.name)
        try:
            json.dump(dict(count=len(pending), **index), tmp)
            tmp.close()
            os.replace(path, output)
        finally:
            tmp.close()
            path.unlink(missing_ok=True)


def main():
    try:
        build(SOURCE, ARCHIVE, OUTPUT)
    except Exception:
        raise SystemExit("Holdout indexing failed. Do not use an earlier index.") from None
    print("Private hash index written.")


if __name__ == "__main__":
    main()
