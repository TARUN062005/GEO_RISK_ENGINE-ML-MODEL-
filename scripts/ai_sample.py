"""Random group samples plus a separate training-only top-up."""
from collections import Counter, defaultdict
import json
import random

from ml.train.corpus import rows
from ml.train.labeling import ROOT, digest
from scripts.blind_review import QUEUE

SIZES = dict(train=3000, dev=600, calibration=600, test=2000)
SEED = 854079


def draw():
    if digest(ROOT/"events.jsonl") != json.loads((ROOT/"report.json").read_text())["snapshot"]:
        raise ValueError("Snapshot changed")
    if digest(ROOT/QUEUE) != (ROOT/"blind.sha256").read_text():
        raise ValueError("Audit changed")
    seen = {r["item"] for r in rows(ROOT/QUEUE)}
    pools = defaultdict(list)
    for r in rows(ROOT/"events.jsonl"):
        if r["group"] in seen:
            continue
        seen.add(r["group"])
        rare = bool(set(r["suggested_labels"]) & {"piracy", "airspace", "shipping", "cyber", "sanctions"})
        pools[r["split"]].append((r["group"], r["raw_text"], rare))
    rng = random.Random(SEED)
    for split, n in SIZES.items():
        pool = pools[split]
        if len(pool) < n:
            raise ValueError("Insufficient groups")
        rng.shuffle(pool)
        extra = [r for r in pool[n:] if r[2]][:200] if split == "train" else []
        totals = Counter(x[2] for x in pool)
        selected = Counter(x[2] for x in pool[:n]+extra)
        for name, subset in [(split, pool[:n]), ("topup", extra)]:
            if not subset:
                continue
            batch = []
            for uid, title, rare in subset:
                # Conditional on stratum counts, sampling is uniform within each stratum.
                meta = dict(item=uid, split=split, queue=name, seed=SEED,
                            stratum=("rare" if rare else "ordinary") if extra else "all",
                            base_weight=len(pool)/n if name != "topup" else None,
                            combined_weight=totals[rare]/selected[rare] if extra else len(pool)/n)
                batch.append((dict(item=uid, headline=title), meta))
            yield name, batch


def sample():
    with (ROOT/"sampling.jsonl").open("x") as manifest:
        for name, batch in draw():
            with (ROOT/(name+".jsonl")).open("x", encoding="utf8") as out:
                for item, meta in batch:
                    out.write(json.dumps(item)+"\n")
                    manifest.write(json.dumps(meta)+"\n")


if __name__ == "__main__":
    sample()
