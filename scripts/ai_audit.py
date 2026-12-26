"""Record explicit blind judgments. No text classification or human review exports."""
import argparse
from datetime import date
import json
from ml.train.labeling import ROOT, digest
from ml.train.corpus import rows
from scripts.blind_review import QUEUE, parse

OUT = ROOT / "ai"
LABELS = dict(zip("cmtpndshyaf", "conflict military terrorism protest sanctions diplomacy shipping piracy cyber airspace disaster".split()))
MODES = dict(r="road", s="sea", a="air", u="unknown")
EFFECTS = dict(c="closure", d="delay", r="restriction", x="damage", o="other", n="none", u="unknown")
STATES = dict(a="active", p="planned", r="resolved", c="cancelled", u="unknown")


def decode(code):
    if code == "-":
        return parse("safe no none none unknown")
    if code == "?":
        return parse("unknown unknown unknown unknown unknown")
    labels, *details = code.split(":")
    names = ",".join(LABELS[k] for k in labels) if labels != "?" else "unknown"
    if not details:
        return parse(f"{names} unknown unknown unknown unknown")
    detail, = details
    if detail.startswith("0"):
        return parse(f"{names} no none none {STATES[detail[1]]}")
    modes = ",".join(MODES[k] for k in detail[:-2])
    return parse(f"{names} yes {modes} {EFFECTS[detail[-2]]} {STATES[detail[-1]]}")


def run(queue, codes):
    path = ROOT / (QUEUE if queue == "audit" else queue+".jsonl")
    token = digest(path)
    if queue == "audit" and token != (ROOT/"blind.sha256").read_text():
        raise ValueError("Queue changed")
    data = list(rows(path))
    folder = OUT / queue
    folder.mkdir(exist_ok=True, parents=True)
    start = 0
    for file in sorted(folder.glob("*.jsonl")):
        for record in rows(file):
            if record["item"] != data[start]["item"] or record["queue"] != token:
                raise ValueError("Batch no longer matches queue")
            start += 1
    if codes:
        batch = data[start:start+50]
        if not batch or len(batch) != len(codes.split()):
            raise ValueError(f"Expected {len(batch)}, received {len(codes.split())}")
        result = []
        for item, code in zip(batch, codes.split()):
            decision = decode(code)
            state = decision.pop("status")
            uncertain = ("unknown" in decision["labels"] or decision["relevance"] == "unknown"
                         or (decision["relevance"] == "yes" and ("unknown" in decision["modes"]
                             or decision["effect"] == "unknown" or state == "unknown")))
            result.append(dict(item=item["item"], queue=token, review_source="ai",
                               model="GPT-6", date=date.today().isoformat(), status="ai_reviewed",
                               incident_status=state, uncertain=uncertain, **decision))
        target = folder/f"{start:05}.jsonl"
        with target.open("x", encoding="utf8") as f:
            f.writelines(json.dumps(r)+"\n" for r in result)
        start += len(batch)
    print(queue, start)
    for j, row in enumerate(data[start:start+50]):
        print(j+1, " ".join(row["headline"].split()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default="audit", choices=("audit", "train", "topup", "dev", "calibration", "test",
                                  "rare", "marine", "security", "targeted"))
    parser.add_argument("codes", nargs="?", default="")
    args = parser.parse_args()
    run(args.queue, args.codes)
