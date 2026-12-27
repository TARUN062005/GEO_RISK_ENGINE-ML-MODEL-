"""Two blind phrasings, same independent NLI checkpoint. No certification."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path("data/candidate-ai-staging")
MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
REV = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
# The second pass never sees the first prediction or retrieval metadata.
DEFINITIONS = {
    "conflict": ("There is armed fighting or an attack in a war.", "Combatants exchanged fire or attacked a target."),
    "military": ("There is a troop deployment or military exercise.", "Armed forces are mobilizing or drilling."),
    "protest": ("A public protest or strike is happening.", "Demonstrators or striking workers are taking action."),
    "sanctions": ("Economic sanctions have changed.", "An authority imposed or lifted trade or financial penalties."),
    "diplomacy": ("Governments are negotiating or making an agreement.", "Countries held talks or signed a pact."),
    "disaster": ("A natural disaster has occurred.", "A destructive weather or geological event happened."),
    "shipping": ("Maritime traffic is disrupted.", "A waterway or port is blocked or vessel movements are restricted."),
    "airspace": ("Civil flights are prohibited or restricted.", "An authority warns aircraft to avoid hazardous airspace."),
    "piracy": ("Pirates attacked or boarded a vessel.", "Armed robbers seized or attempted to board a ship."),
    "cyber": ("There was a cyberattack or active exploitation.", "Hackers compromised or targeted computer systems."),
    "terrorism": ("A terrorist attack occurred.", "Terrorists carried out an attack."),
    "safe": ("This is routine activity without incident.", "Normal operations continue without disruption."),
}


def blind_pass(texts, index, model, tok):
    names = list(DEFINITIONS)
    prompts = [DEFINITIONS[k][index] for k in names]
    result = []
    for start in range(0, len(texts), 4):
        batch = texts[start:start+4]
        inputs = tok([t for t in batch for _ in names], prompts*len(batch),
                     padding=True, truncation=True, max_length=128, return_tensors="pt")
        scores = model(**inputs).logits.softmax(-1)[:,1].reshape(-1, len(names))
        for row in scores:
            labels = [k for k,p in zip(names,row) if float(p) >= .8]
            result.append(labels if "safe" not in labels or len(labels)==1 else [])
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    path = max(ROOT.glob("portfolio-intake-??????????????.jsonl"))
    data = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    kwargs = dict(revision=REV, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, **kwargs).eval()
    assert model.config.id2label[1].lower() == "entailment"
    tok = AutoTokenizer.from_pretrained(MODEL, **kwargs)
    texts = [row["headline"] for row in data]
    totals = Counter()
    with path.with_suffix(".votes.jsonl").open("x", encoding="utf8") as out:
        for start in range(0, len(data), 48):
            batch = texts[start:start+48]
            a, b = [blind_pass(batch, i, model, tok) for i in range(2)]
            for row, x, y in zip(data[start:start+48], a, b, strict=True):
                labels = x if x == y and x else ["unknown"]
                totals.update(labels)
                print(json.dumps(dict(item=row["item"], source=row["canonical_url"],
                    review_source="ai", model=MODEL, revision=REV, votes=[x,y],
                    labels=labels, date=datetime.now(timezone.utc).isoformat(),
                    split="quarantine", eligible_for_evaluation=False)), file=out)
            out.flush()
            print(start+len(batch), dict(totals), flush=True)


if __name__ == "__main__":
    main()
