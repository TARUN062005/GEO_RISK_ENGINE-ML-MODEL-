from zipfile import ZipFile
from datetime import datetime, timezone
import json
import sys

import pytest

from ml.train.corpus import checked, require_corpus, rows
from scripts import review
from scripts.gdelt_weak_labels import build
from scripts.validate_disaster_tweets import import_tweets


def archive(path, fields):
    with ZipFile(path, "w") as f:
        f.writestr(path.stem, "\t".join(fields)+"\n")
    return path


def candidate(tmp_path):
    link = "https://example.invalid/story"
    event = [""]*61
    event[28], event[30], event[60] = "14", "-8.1", link+"#part"
    gkg = [""]*27
    gkg[4], gkg[7], gkg[15] = link, "PROTEST;MILITARY;", "-3,0"
    gkg[26] = "<PAGE_TITLE>A &amp; B</PAGE_TITLE>"
    return archive(tmp_path/"event.zip", event), archive(tmp_path/"gkg.zip", gkg)


def test_url_join_preserves_disagreements_and_never_approves(tmp_path):
    ev, gkg = candidate(tmp_path)
    row, = build(ev, gkg)
    assert row["raw_text"] == "A & B"
    assert row["suggested_labels"] == ["military", "protest"]
    assert row["suggested_intensity"] == 1
    assert row["review_source"] == "gdelt-weak"
    assert "reviewed_intensity" not in row and "reviewed_label" not in row
    assert list(build(ev)) == []
    doc = {"url": row["source_url"], "title": "Test DOC"}
    joined, = build(ev, gkg, [doc])
    assert joined["raw_text"] == "Test DOC"
    assert list(build(ev, None, [dict(doc, url=doc["url"]+"?p=2")])) == []


def test_review_cli_requires_explicit_decision_and_resumes(tmp_path, monkeypatch):
    row, = build(*candidate(tmp_path))
    queue = tmp_path/"pending.jsonl"
    queue.write_text(json.dumps(row), encoding="utf8")
    monkeypatch.setattr(review, "HISTORY", tmp_path/"history.jsonl")
    monkeypatch.setattr(sys, "argv", ["review", "--queue", str(queue), "--reviewer", "test"])
    attempts = iter(["not-valid", "shipping 0"])
    monkeypatch.setattr("builtins.input", lambda _: next(attempts))
    review.main()
    review.main()
    output = tmp_path/"export.jsonl"
    monkeypatch.setattr(sys, "argv", ["review", "--export", str(output)])
    review.main()
    reviewed, = checked(rows(output))
    assert reviewed["reviewed_label"] == "shipping" and reviewed["reviewed_intensity"] == 0
    assert reviewed["suggestion_source"] == "gdelt-weak"
    with pytest.raises(ValueError, match="Duplicate"):
        list(checked([reviewed, reviewed]))
    with pytest.raises(ValueError, match="Training blocked"):
        require_corpus([reviewed])
    for patch in (dict(domain="tweet"), dict(review_source="gdelt-weak"), dict(seeded=True),
                  dict(reviewed_by=""), dict(reviewed_intensity=True), dict(reviewed_label="unclassified")):
        with pytest.raises(ValueError):
            list(checked([{**reviewed, **patch}]))


def test_tweet_import_rejects_modified_csv(tmp_path):
    path = tmp_path/"tweets.csv"
    path.write_text("text,target\nexample,1\n", encoding="utf8")
    with pytest.raises(ValueError, match="Unexpected file"):
        import_tweets(path)


def test_batch_and_single_failures_never_report_safe(monkeypatch):
    from ml.inference import pipeline
    def fail(*args):
        raise RuntimeError("classifier failed")
    monkeypatch.setattr(pipeline, "classify_batch", fail)
    monkeypatch.setattr(pipeline, "classify_event", fail)
    for result in [pipeline.run_ml_inference("x", "failure"),
                   *pipeline.run_ml_inference_batch([("a", "failure"), ("b", "failure")])]:
        assert result.label == "unclassified" and result.classification_method == "error"
        assert result.model_version is None and result.artifact_hash is None


def test_unreviewed_samples_are_not_accepted_as_human():
    row = review.snapshot(dict(_id="article", source="rss", raw_text="text",
                               source_url="https://example.invalid/test", reviewed_label="safe",
                               reviewed_intensity=0, reviewed_at=datetime.now(timezone.utc)))
    with pytest.raises(ValueError):
        list(checked([row]))


def test_uninformative_intensity_model_cannot_overwrite_artifact(tmp_path):
    import numpy as np
    from ml.train.intensity_trainer import train
    artifact = tmp_path / "candidate.pkl"
    artifact.write_bytes(b"previous")
    with pytest.raises(ValueError, match="baseline"):
        train(np.zeros((20, 6)), np.array([0, 1] * 10), artifact)
    assert artifact.read_bytes() == b"previous"
