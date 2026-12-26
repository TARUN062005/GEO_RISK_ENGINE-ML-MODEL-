"""Offline transformer experiment. Neither weak labels nor weights enter production."""
import hashlib
import json
from collections import Counter
import csv
from urllib.request import urlopen

import numpy as np
from sklearn.linear_model import LogisticRegression

from ml.train.automated import QUEUE, OUT
from ml.train.corpus import LABELS, rows
from ml.train.text_trainer import evaluate, gate
from scripts.prepare_candidates import candidates

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
NLI = "cross-encoder/nli-MiniLM2-L6-H768"
NLI_REV = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
TOPICS = {
    "conflict": "Armed conflict, war, military strikes and combat.",
    "protest": "Protest, demonstration, riots, labor strike or blockade.",
    "sanctions": "Economic sanctions, trade embargo or export restrictions.",
    "disaster": "Natural disaster, earthquake, flood, wildfire or severe storm.",
    "terrorism": "Terrorist attacks, terrorism and extremist bombings.",
    "safe": "Entertainment, sports, lifestyle and routine non-risk news.",
    "military": "Military exercises, defense equipment, troops and deployments.",
    "shipping": "Maritime shipping, freight vessels, ports and cargo disruptions.",
    "piracy": "Pirates attacked, boarded or hijacked a ship at sea.",
    "cyber": "Cyberattack, hacking, ransomware or data breach.",
    "airspace": "Flights were disrupted or airspace or an airport was closed.",
    "diplomacy": "International diplomacy, negotiations, peace talks and treaties.",
}
RARE = {"airspace", "piracy"}


def unique(records, seen=None):
    titles, urls = seen if seen is not None else (set(), set())
    for r in records:
        title = " ".join(r["raw_text"].casefold().split())
        url = r["source_url"].split("#")[0].split("?")[0]
        if not title or not url or title in titles or url in urls:
            continue
        titles.add(title)
        urls.add(url)
        yield r


def vectors(texts, pairs=None):
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
    from huggingface_hub import snapshot_download

    check = pairs is not None
    name, revision = (NLI, NLI_REV) if check else (ENCODER, REV)
    key = hashlib.sha256(json.dumps([revision, texts, pairs]).encode()).hexdigest()
    cache = OUT / f"{key}.npy"
    if cache.exists():
        return np.load(cache, allow_pickle=False)
    torch.set_num_threads(4)
    path = snapshot_download(name, revision=revision, allow_patterns=[
        "model.safetensors", "config.json", "tokenizer*.json", "special_tokens_map.json",
        "vocab.*", "merges.txt"], **({} if check else {"local_dir": "data/candidate-encoder"}))
    tokenizer = AutoTokenizer.from_pretrained(path)
    cls = AutoModelForSequenceClassification if check else AutoModel
    net = cls.from_pretrained(path, use_safetensors=True).eval()
    output = []
    with torch.inference_mode():
        for i in range(0, len(texts), 48):
            batch = tokenizer(texts[i:i+48], text_pair=pairs[i:i+48] if check else None,
                              padding=True, truncation=True, max_length=96, return_tensors="pt")
            result = net(**batch)
            if check:
                values = result.logits.softmax(-1)[:, net.config.label2id["entailment"]]
            else:
                mask = batch["attention_mask"].unsqueeze(-1)
                values = torch.nn.functional.normalize((result.last_hidden_state * mask).sum(1))
            output.append(values.numpy())
            if i % 2400 == 0:
                print(name, i, len(texts), flush=True)
    array = np.concatenate(output)
    np.save(cache, array)
    return array


def training():
    paths = [QUEUE.parent / f"new{stamp}.jsonl" for stamp in (
        "20260514150000", "20260819140000", "20261021100000", "20261226000000")]
    paths.extend(QUEUE.parent / f"extra{stamp}.jsonl" for stamp in (
        "20260404120000", "20260217150000", "20261111140000"))
    seen = set(), set()
    data = list(unique(rows(QUEUE), seen))
    initial = len(data)
    data.extend(unique(candidates(paths[:-2]), seen))
    split = len(data)
    data.extend(unique(candidates(paths[-2:]), seen))
    return data, initial, seen, paths, split


def verify_rare(data):
    checks = [(i, k) for i, r in enumerate(data) for k in r["suggested_labels"] if k in RARE]
    if not checks:
        return {}
    values = vectors([data[i]["raw_text"] for i, _ in checks], [TOPICS[k] for _, k in checks])
    return dict(zip(checks, values))

def choose(labels, scores, checks, index):
    # Prefer independent entailment. Unconfirmed rare-only suggestions retain low weight.
    confirmed = [k for k in labels if checks.get((index, k), 0) >= .5]
    if confirmed:
        return max(confirmed, key=lambda k: checks[index, k]), 1.
    ordinary = [k for k in labels if k not in RARE]
    label = max(ordinary or labels, key=scores.get)
    return label, .2 if not ordinary else 1.


PIRACY_URL = (
    "https://raw.githubusercontent.com/newzealandpaul/Maritime-Pirate-Attacks/"
    "83c7f525b5eaa12bd1f070ec17aadb5455940ca4/data/csv/pirate_attacks.csv"
)
PIRACY_SHA = "d8011a5bd9d56984ed0f3f71d11d27935cb3dff344449ee88ab5ee1a4f7382bd"


def piracy_reports(seen):
    path = OUT / "pirate_attacks.csv"
    if not path.exists():
        with urlopen(PIRACY_URL, timeout=60) as response:
            path.write_bytes(response.read(10_000_000))
    if hashlib.sha256(path.read_bytes()).hexdigest() != PIRACY_SHA:
        raise ValueError("Unexpected maritime dataset")
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row["attack_type"] != "Hijacked" and not (
                row["attack_type"] in {"Boarded", "Boarding"}
                and "pirate" in row["attack_description"].casefold()
            ):
                continue
            text = " ".join(row["attack_description"].split()[:45])
            if len(text) >= 30 and text.casefold() not in seen:
                seen.add(text.casefold())
                yield text


def benchmark():
    OUT.mkdir(parents=True, exist_ok=True)
    data, initial, seen, paths, split = training()
    checks = verify_rare(data)
    first = vectors(list(TOPICS.values()) + [r["raw_text"] for r in data[:split]])
    x = np.concatenate([first[len(TOPICS):], vectors([r["raw_text"] for r in data[split:]])])
    similarity = x @ first[:len(TOPICS)].T
    targets, weights = zip(*(choose(r["suggested_labels"], dict(zip(TOPICS, score)), checks, i)
                             for i, (r, score) in enumerate(zip(data, similarity))))
    freq = Counter(k for r in data[:initial] for k in r["suggested_labels"])
    weak = [min(r["suggested_labels"], key=freq.__getitem__) for r in data]
    models = {}
    for name, labels, w in [("unchanged", weak, None), ("semantic", targets, weights)]:
        clf = LogisticRegression(C=10, class_weight="balanced", max_iter=500)
        clf.fit(x, labels, sample_weight=w)
        models[name] = (clf, labels)
    reports = list(piracy_reports(seen[0]))
    augmented = [*targets, *(["piracy"] * len(reports))]
    maritime = LogisticRegression(C=10, class_weight="balanced", max_iter=500)
    maritime.fit(np.vstack([x, vectors(reports)]), augmented,
                 sample_weight=[*weights, *([.5] * len(reports))])
    models["maritime"] = (maritime, augmented)
    # Hold out all July headlines until candidate selection rules are fixed.
    holdout = QUEUE.parent / "blind-july.jsonl"
    test = list(unique(candidates([holdout]), seen))
    truth = [min(r["suggested_labels"], key=freq.__getitem__) for r in test]
    if set(truth) != set(LABELS):
        raise ValueError("Incomplete held-out category coverage")
    texts = [r["raw_text"] for r in test]
    features = vectors(texts)
    report = dict(maritime_reports=len(reports), maritime_sha=PIRACY_SHA, encoder=ENCODER, revision=REV, verifier=NLI, verifier_revision=NLI_REV,
                  target="machine suggestions only", training=len(data), test=len(test),
                  inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [QUEUE, *paths, holdout]},
                  original=Counter(weak[:initial]), expanded=Counter(weak),
                  semantic=Counter(targets), test_counts=Counter(truth),
                  confirmed=Counter(k for (_, k), v in checks.items() if v >= .5),
                  changed=sum(a != b for a, b in zip(weak, targets)), results={})
    from ml.train.text_trainer import estimator
    base = estimator().fit([r["raw_text"] for r in data], weak)
    models["tfidf"] = (base, weak)
    for name, (clf, labels) in models.items():
        metrics = evaluate(clf, labels, texts if name == "tfidf" else features, truth)
        try:
            gate(metrics)
            metrics["passed"] = True
        except ValueError:
            metrics["passed"] = False
        report["results"][name] = metrics
        print(name, metrics["macro_f1"], metrics["brier"], metrics["passed"])
    (OUT / "semantic.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    benchmark()
