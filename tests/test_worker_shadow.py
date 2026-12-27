import json

import pytest

from ingestion.realtime_worker import _audit_inserts
from scripts import worker_shadow as observer


class ReadOnly:
    def __init__(self, label):
        self.label = label

    async def find(self, query, fields):
        assert query == {"_id": {"$in": ["id"]}}
        assert "raw_text" not in fields
        yield {"_id":"id","ml":{"label":self.label, "classification_method":"heuristic"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("request_mode,label,sample", [
    ("off", "shipping", False), ("active", "shipping", False),
    ("shadow", "shipping", True), ("shadow", "military", False)])
async def test_readback_is_private(tmp_path, monkeypatch, capsys, request_mode, label, sample):
    monkeypatch.setenv("SHADOW_DIR", str(tmp_path))
    monkeypatch.setenv("SHADOW_REQUEST", request_mode)
    doc = {"raw_text": "fixture text", "ml":{"label":"shipping","classification_method":"heuristic"}}
    await _audit_inserts(ReadOnly(label), ["id"], {"id":doc})
    output = capsys.readouterr().out
    assert "fixture" not in output
    assert "unchanged=" + str(int(label == "shipping")) in output
    path = tmp_path / "samples"
    assert path.exists() == sample
    if sample:
        assert json.loads(path.read_text()) == ["fixture text","shipping"]


def test_missing_secret(monkeypatch, tmp_path):
    monkeypatch.setenv("SHADOW_BUNDLE_READ", "")
    with pytest.raises(ValueError):
        observer.download(tmp_path)


def test_reject_corrupt_before_extract(tmp_path, monkeypatch):
    bad = tmp_path / "corrupt.zip"
    bad.write_bytes(b"incorrect")
    monkeypatch.setattr(observer, "SIZE", bad.stat().st_size)
    with pytest.raises(ValueError, match="Archive mismatch"):
        observer.unpack(bad, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()
