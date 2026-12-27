"""Build a local training supplement from explicit blind decisions. No test access."""
from collections import Counter
import json
from pathlib import Path

from scripts.ai_export import checked_batches, ROOT, digest, rows, title_key, QUEUE

HASHES = {
    "rare": "9a505caea0ea7ab05060b2e47418dd31d87ecdb8f0aacdd90e3acb1939e9ba5e",
    "marine": "d4b1c80b4546c0980732f0fd243c68e3ac35ee1ba6df00899baf2d4f54393f45",
    "targeted": "23f68363081f926741dc2b5816a019cc4ad0bd35cfb782fde80e4e0450e0f1d6",
    "security": "94d183bb0b5b0dec341e18df4cdb67d749074516faa900437ffcebc220b0b31a",
}
# One-based positions, pinned above. Omit suspected repeat stories, historical
# commentary, ambiguous seizures and follow-ups. Include negative examples.
INCLUDE = {
    "marine": {3, 5, 7, 11, 12, 14, 18, 19, 23, 31, 33, 34, 40, 44, 45, 46, 47,
               53, 55, 56, 58, 62, 63, 66, 69, 70, 75, 78, 86, 97, 98, 100,
               104, 109, 113, 119, 123, 124, 132, 141, 144, 147, 167, 174, 176,
               181, 182, 184, 185, 190, 193, 199},
    "targeted": {2, 3, 4, 5, 6, 8, 14, 16, 24, 26, 27, 28, 30, 35, 37, 38,
                 41, 42, 44, 47, 48, 51, 52, 59, 60, 62, 63, 65, 66, 67, 68,
                 69, 71, 72, 76, 79, 82, 84, 88},
    "security": {3, 9, 18, 31, 69, 77, 83, 93},
    "rare": {4, 126},
}
KADUNA = "gdelt-2a85e0c3516e169ef63c1994c803ad5086e629db0ee3ed27907a57b37f93c969"
OUTPUT = Path("data/candidate-ai-supplement")


def revise(record):
    if record["item"] != KADUNA:
        return record
    if record["labels"] != ["unknown"] or record["review_source"] != "ai":
        raise ValueError("Unexpected original judgment")
    return dict(record, labels=["terrorism"], uncertain=True, previous_labels=record["labels"],
                revision_reason="Headline explicitly attributes abductions to terrorists",
                revision_model="GPT-6", revision_date="2026-12-26")


def build():
    original = Path("data/candidate-ai/train.jsonl")
    if digest(original) != "f38d0b631b47a91e8c330c7dc150ceb4e82dd6a1b0a34c64bc0d751c72eba58f":
        raise ValueError("Training baseline changed")
    data = [revise(r) for r in rows(original)]
    blocked = {title_key(r["headline"]) for q in (QUEUE, "train.jsonl", "topup.jsonl",
               "dev.jsonl", "calibration.jsonl") for r in rows(ROOT/q)}
    total = 0
    for name, expected in HASHES.items():
        path = ROOT/(name+".jsonl")
        if digest(path) != expected:
            raise ValueError("Changed review order")
        for index, (item, review) in enumerate(checked_batches(name, path), 1):
            total += 1
            if index not in INCLUDE[name]:
                continue
            key = title_key(item["headline"])
            if item["split"] != "train" or key in blocked or "unknown" in review["labels"]:
                raise ValueError((name, index))
            blocked.add(key)
            # Unit optimization weight only. Inclusion probabilities are unknown.
            data.append({**item, **review, "sampling": "purposive", "design_weight": None,
                         "weight": 1, "pool": name, "queue_position": index})
    if len({r["item"] for r in data}) != len(data):
        raise ValueError("Repeated event")
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT/"supplemented-train.jsonl"
    path.write_bytes("".join(json.dumps(r)+"\n" for r in data).encode())
    print(total, len(data), Counter(k for r in data for k in r["labels"]), digest(path))


if __name__ == "__main__":
    build()
