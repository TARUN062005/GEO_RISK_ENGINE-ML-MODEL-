import json
from datetime import datetime, timezone

import pytest

from scripts import build_holdout_hashes as builder
from scripts import fetch_rare_feeds as feeds
from scripts import validate_candidates as validator


def test_private_index(tmp_path, capsys):
    source, archive, output = [tmp_path/name for name in ("sample", "archive", "index.json")]
    item = {"headline":"Example fixture title", "item":"fixture-id"}
    source.write_text(json.dumps(item))
    archive.write_text(json.dumps(dict(raw_text=item["headline"], event_id=item["item"],
                                      source_url="https://example.org/story", group="fixture-group")))
    builder.build(source, archive, output)
    assert capsys.readouterr() == ("", "")
    idx = validator.read_index(output)
    for field, value in validator.keys(dict(item, canonical_url="http://example.org/story?utm_source=x",
                                            event_group="fixture-group")).items():
        assert value in idx[field]
    assert "fixture" not in output.read_text()
    assert "example.org" not in output.read_text()


def test_missing_metadata(tmp_path):
    source = tmp_path/"sample"
    source.write_text(json.dumps(dict(headline="fixture",item="fixture")))
    archive = tmp_path/"archive"
    archive.write_text("")
    with pytest.raises(ValueError):
        builder.build(source, archive, tmp_path/"index.json")
    assert not (tmp_path/"index.json").exists()


def test_feed_formats_and_dates():
    now = datetime(2026,12,26,tzinfo=timezone.utc)
    bodies = [b'<rss><item><title>Fixture</title><link>https://example.org/a</link>'
              b'<pubDate>Tue, 01 Sep 2026 10:00:00 +0200</pubDate></item></rss>',
              b'{"items":[{"title":"Fixture","url":"https://example.org/a",'
              b'"date_published":"2026-09-01T08:00:00Z"}]}']
    for body in bodies:
        r = feeds.candidate("fixture","cyber",next(feeds.entries(body)),now)
        assert r["published_utc"] == "2026-09-01T08:00:00+00:00"
        assert r["canonical_url"] == "https://example.org/a"
        assert r["proposed_split"] is None and not r["eligible_for_evaluation"]
        assert r.keys() == validator.TEMPLATE.keys()
    with pytest.raises(ValueError):
        feeds.candidate("fixture","cyber",("Fixture","https://example.org/a",None,None),now)
