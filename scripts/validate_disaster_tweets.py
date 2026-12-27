"""Offline diagnostic only. Never writes the production model or headline corpus."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("data/external_datasets")
REVISION = "896f918ab4d22b0ad24f8e2d01b84acf0742c050"
DIGEST = "61111c6dc31eaffa34d1e1fa62e2395325c9bc3b38bba1941a5f1ed9b3fa60df"
URL = f"https://huggingface.co/datasets/venetis/disaster_tweets/resolve/{REVISION}/train.csv"


def import_tweets(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected file. Check the dataset revision and SHA-256.")
    ROOT.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(set)
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as src, (
        ROOT / "crisisnlp_disaster.jsonl"
    ).open("w", encoding="utf-8") as dest:
        for row in csv.DictReader(src):
            text, target = row["text"], int(row["target"])
            counts[target] += 1
            sample = dict(id=row["id"], text=text, target=target, domain="tweet",
                          review_source="external-crisisnlp", dataset_url=URL,
                          usage="diagnostic_only", production_eligible=False)
            dest.write(json.dumps(sample, ensure_ascii=False) + "\n")
            normalized = re.sub(r"https?://\S+|@\w+", " ", text.casefold())
            key = " ".join(re.findall(r"\w+", normalized))
            if key:
                groups[key].add(target)
    # One copy per normalized text, excluding ambiguous duplicates before splitting.
    pairs = [(k, next(iter(v))) for k, v in groups.items() if len(v) == 1]
    return pairs, counts


def benchmark(pairs):
    import joblib
    import numpy as np
    import sklearn
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import FeatureUnion, make_pipeline

    x, y = zip(*pairs)
    train, test, a, b = train_test_split(x, y, stratify=y, random_state=42, test_size=.2)
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    model = CalibratedClassifierCV(make_pipeline(features, LogisticRegression(max_iter=500)),
                                   method="isotonic", cv=5, ensemble=False)
    model.fit(train, a)
    artifact = ROOT / "tweet_diagnostic.joblib"
    joblib.dump(model, artifact, compress=3)
    restored = joblib.load(artifact)
    scores = restored.predict_proba(test)[:, 1]
    np.testing.assert_allclose(scores, model.predict_proba(test)[:, 1])
    metrics = classification_report(b, restored.predict(test), output_dict=True)
    return dict(domain="tweets only", task="binary disaster detection", sklearn=sklearn.__version__,
                training_rows=len(a), holdout_rows=len(b), random_state=42,
                macro_f1=metrics["macro avg"]["f1-score"], report=metrics,
                brier=brier_score_loss(b, scores), baseline_brier=brier_score_loss(b, [np.mean(a)]*len(b)),
                artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    pairs, counts = import_tweets(args.csv)
    report = dict(source=URL, sha256=DIGEST, raw_counts=counts, **benchmark(pairs))
    (ROOT / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if report["brier"] >= report["baseline_brier"]:
        raise SystemExit("Diagnostic failed to beat prevalence baseline.")
    print({k: v for k, v in report.items() if k != "report"})
