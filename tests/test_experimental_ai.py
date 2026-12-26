import json
from unittest.mock import Mock

import pytest

from ml import artifacts_io
from ml.train.corpus import require_corpus
from scripts import ai_audit, ai_export


@pytest.mark.parametrize("nested", [True, False])
def test_experiment_blocked_before_reading_model(tmp_path, monkeypatch, nested):
    path = tmp_path/artifacts_io.TEXT.name
    meta = {"status": "experimental-ai"} if nested else {}
    card = {"status": "qualified" if nested else "experimental-ai", "artifacts": {path.name: meta}}
    (tmp_path/"model_card.json").write_text(json.dumps(card))
    read = Mock()
    monkeypatch.setattr(type(path), "read_bytes", read)
    assert artifacts_io.load(path) == (None, {}, {})
    read.assert_not_called()


def test_ai_batch_and_unknowns(tmp_path, monkeypatch):
    monkeypatch.setattr(ai_audit, "ROOT", tmp_path)
    monkeypatch.setattr(ai_audit, "OUT", tmp_path/"ai")
    monkeypatch.setattr(ai_export, "OUT", tmp_path/"ai")
    path = tmp_path/"train.jsonl"
    path.write_text("".join(json.dumps({"item": i, "headline": "data"})+"\n" for i in range(51)))
    ai_audit.run("train", "af:arda ? - " + "- "*47)
    with pytest.raises(ValueError, match="Incomplete"):
        list(ai_export.checked_batches("train", path))
    ai_audit.run("train", "d")
    records = [r for _, r in ai_export.checked_batches("train", path)]
    assert len(records) == 51
    assert records[0]["modes"] == ["air", "road"]
    assert records[0]["labels"] == ["airspace", "disaster"]
    assert records[1]["uncertain"] and records[1]["labels"] == ["unknown"]
    assert records[2]["relevance"] == "no" and records[-1]["labels"] == ["diplomacy"]
    with pytest.raises(ValueError):
        require_corpus(records)
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError, match="provenance"):
        list(ai_export.checked_batches("train", path))


def test_title_key():
    assert ai_export.title_key("Port closes for two days | News") == ai_export.title_key(
        "PORT closes for two days – Daily")
    assert ai_export.title_key("Port closes") != ai_export.title_key("Port reopens")
