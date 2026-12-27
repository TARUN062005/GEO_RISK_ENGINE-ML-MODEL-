import json
from datetime import datetime, timezone
from urllib.error import HTTPError

import pytest

from scripts import collect_independent_eval as c
from scripts import independent_adapters as a


def test_easa_rss():
    body = b"""<rss><channel><item><title>Airspace of example</title>
    <link>https://example.org/notice</link><pubDate>Mon, 01 Jun 2026 12:00:00 GMT</pubDate>
    </item></channel></rss>"""
    category, record = next(a.easa(body))
    assert category == "airspace"
    assert record[1] == "https://example.org/notice"


@pytest.mark.parametrize("kind, expected", [
    ("Hijack", "piracy"), ("Attempted Boarding", "piracy"),
    ("Transit suspended", "shipping"), ("Suspicious Activity", None),
])
def test_ukmto(kind, expected):
    item = dict(incidentIssuer="UKMTO", incidentTypeName=kind,
                otherDetails="UKMTO WARNING 001-26\nDetails", sitecoreId="abc",
                pdf="https://www.ukmto.org/incident.pdf",
                utcDateCreated="2026-06-01T00:00:00Z")
    category, record = next(a.ukmto(json.dumps([item])))
    assert category == expected
    assert record == ("UKMTO WARNING 001-26", item["pdf"], item["utcDateCreated"], "abc")


def test_recaap_day_only():
    body = b"""<a href="/resources/ck/files/alerts/a.pdf">
    <p class="report-title">Sea Robbery (19 March 2026)</p></a>"""
    category, record = next(a.recaap(body))
    assert category == "piracy"
    row = c.make_lead("recaap", "ReCAAP ISC", category, record,
                      datetime(2026, 4, 1, tzinfo=timezone.utc))
    assert row["publication_date"] == "2026-03-19"
    assert row["published_utc"] is None
    assert a.issue_day("Sea Robbery 01-2026") is None


@pytest.mark.parametrize("failure", [403, "TimeoutError", "ValueError"])
def test_bad_source_does_not_block_next_feed(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(c, "BASE", tmp_path)
    monkeypatch.setattr(c.feeds, "RSS", {})
    monkeypatch.setattr(c, "ADAPTERS", {k: a.ADAPTERS[k] for k in ("recaap", "ukmto")})
    monkeypatch.setattr(c, "references", lambda: (c.Screening(c.v.empty_index()), {}, {}))

    def fetch(key, url, cached):
        now = datetime(2026, 4, 1, tzinfo=timezone.utc)
        if key == "recaap":
            if failure == 403:
                raise HTTPError(url, 403, "blocked", {}, None)
            if failure == "TimeoutError":
                raise TimeoutError
            return b"<html>broken</html>", now
        return json.dumps([dict(incidentIssuer="UKMTO", incidentTypeName="Hijack",
                                otherDetails="Hijacking reported.", sitecoreId="123",
                                pdf="https://www.ukmto.org/report.pdf",
                                utcDateCreated="2026-03-01T12:34:00Z")]), now

    monkeypatch.setattr(c.feeds, "fetch", fetch)
    monkeypatch.setattr("sys.argv", ["collector", "--exclude-training", "--deduplicate-events"])
    c.main()
    report = json.loads((tmp_path / "independent-export.json").read_text())
    assert report["sources"]["recaap"]["failed"] == failure
    row = json.loads((tmp_path / "independent-candidates.jsonl").read_text())
    assert row["review_source"] == row["status"] == "unreviewed"
    assert row["suggested_category"] == "piracy"
    assert not row["labels"] and row["target_category"] is None
    assert not row["production_eligible"] and not row["eligible_for_evaluation"]
