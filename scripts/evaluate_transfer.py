"""Compare two text-only candidates on unseen GDELT batches, without promoting either."""
import argparse
from collections import Counter
import hashlib
import json
import pickle
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from ml.train.automated import OUT, QUEUE, prepare
from ml.train.corpus import LABELS, rows
from ml.train.text_trainer import evaluate, gate
from scripts.prepare_candidates import candidates


def challenger():
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("subword", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                    sublinear_tf=True)),
    ], transformer_weights={"word": 1, "subword": 1.4})
    return CalibratedClassifierCV(make_pipeline(features, LinearSVC(C=1.5, class_weight="balanced")),
                                  cv=5, method="sigmoid", ensemble=False)


def normalize(text):
    return " ".join(text.casefold().split())


def unseen(records, original, frequencies):
    known = {normalize(r["text"]) for r in original}
    urls = {r["url"] for r in original}
    for r in records:
        title = normalize(r["raw_text"])
        if title in known or r["source_url"] in urls:
            continue
        known.add(title)
        urls.add(r["source_url"])
        # Freeze tie-breaking using the original pool, never the test distribution.
        yield r["raw_text"], min(r["suggested_labels"], key=frequencies.__getitem__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--reserve", type=Path, help="Separate final batch for an expanded fit")
    args = parser.parse_args()
    if args.reserve and args.reserve.resolve() in {f.resolve() for f in args.files}:
        parser.error("Reserve must be separate from the training batches")
    card = json.loads((OUT/"model_card.json").read_text())
    path = OUT/"text_classifier_v1.pkl"
    for file in (QUEUE, path):
        if hashlib.sha256(file.read_bytes()).hexdigest() != card["hashes"][file.name]:
            raise ValueError("Local experiment no longer matches its manifest")
    baseline = pickle.loads(path.read_bytes())
    original = list(rows(QUEUE))
    freq = Counter(k for r in original for k in r["suggested_labels"])
    data = list(prepare(original))
    train, test = train_test_split(data, stratify=[r["target"] for r in data],
                                    random_state=42, test_size=.2)
    labels = [r["target"] for r in train]
    model = challenger().fit([r["text"] for r in train], labels)
    records = list(candidates(args.files))
    fresh = list(unseen(records, data, freq))
    if not fresh:
        parser.error("No unseen headlines")
    x, y = zip(*fresh)
    if set(y) != set(LABELS):
        raise ValueError("Missing categories in transfer sample")
    result = {"target": "machine suggestions only", "counts": Counter(y),
              "batches": [p.name for p in args.files]}
    for name, fitted in [("original", baseline), ("linear_svc", model)]:
        result[name] = {}
        for split, texts, truth in [
            ("historical", [r["text"] for r in test], [r["target"] for r in test]),
            ("unseen", x, y)
        ]:
            metrics = evaluate(fitted, labels, texts, truth)
            try:
                gate(metrics)
                metrics["passed"] = True
            except ValueError:
                metrics["passed"] = False
            result[name][split] = metrics
            print(name, split, len(texts), metrics["macro_f1"], metrics["brier"], metrics["passed"])
    if args.reserve:
        extended = data + [{"text": text, "url": "", "target": label} for text,label in fresh]
        # Rebuild the exclusion list with the new source URLs as well as normalized titles.
        excluded = data + [{"text": r["raw_text"], "url": r["source_url"]} for r in records]
        final = list(unseen(candidates([args.reserve]), excluded, freq))
        if not final:
            parser.error("No unseen reserve headlines")
        final_x, final_y = zip(*final)
        if set(final_y) != set(LABELS):
            raise ValueError("Incomplete reserve coverage")
        expanded_y = [r["target"] for r in extended]
        larger = challenger().fit([r["text"] for r in extended], expanded_y)
        result["reserve"] = {"name":args.reserve.name, "counts":Counter(final_y), "training":len(extended)}
        for name, fitted, training in [("original", baseline, labels), ("linear_svc", model, labels),
                                       ("expanded", larger, expanded_y)]:
            metrics = evaluate(fitted, training, final_x, final_y)
            result["reserve"][name] = metrics
            print(name, "reserve", len(final_y), metrics["macro_f1"], metrics["brier"])
    (OUT/"transfer.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
