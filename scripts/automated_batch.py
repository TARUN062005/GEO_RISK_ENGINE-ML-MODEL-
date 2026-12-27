"""Recreate the GDELT training inputs without distributing article text."""
from datetime import datetime, timezone, timedelta
from itertools import groupby
import argparse
import json
from scripts.collect_review_batch import collect
from scripts.gdelt_weak_labels import QUEUE
from scripts.prepare_candidates import candidates
from ml.artifacts_io import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recent", action="store_true")
    args = parser.parse_args()
    card = json.loads((ROOT/"model_card.json").read_text(encoding="utf8"))
    sources = card["expanded_review"]["archives"]
    expected = {s["url"]: s["sha256"] for s in sources}
    times = sorted({url.split("/")[-1].split(".")[0] for url in expected})
    batches = [list(group) for _,group in groupby(times,key=lambda t:t[:8])]
    inputs = []
    for batch in [batches[-1], *batches[:-1]]:
        path = QUEUE/(batch[-1]+".jsonl")
        collect(datetime.strptime(batch[-1], "%Y%m%d%H%M%S"),len(batch),path)
        manifest = json.loads(path.with_suffix(".sources.json").read_text(encoding="utf8"))
        if len(manifest)!=2*len(batch) or any(expected.get(s["url"])!=s["sha256"] for s in manifest):
            raise ValueError("GDELT archive missing or changed")
        inputs.append(path)
    if args.recent:
        end = datetime.now(timezone.utc)-timedelta(hours=3)
        path = QUEUE/"latest.jsonl"
        collect(end.replace(minute=0,second=0,microsecond=0),4,path)
        inputs.append(path)
    with (QUEUE/"global.jsonl").open("x", encoding="utf8") as output:
        for row in candidates(inputs):
            output.write(json.dumps(row, ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
