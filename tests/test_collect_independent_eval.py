from collections import Counter
from datetime import datetime, timezone

import pytest

from scripts import collect_independent_eval as c


def fixture(i):
    return dict(item=str(i), canonical_url=f"https://example.org/{i}",
                event_group=f"group-{i}", source_event_id=f"source-{i}",
                headline=["Port closure disrupts freight traffic after severe storm",
                          "Security advisory about software exploitation"][i])


@pytest.mark.parametrize("field", c.v.FIELDS)
def test_holdout_single_hash_blocks(field):
    index = c.v.empty_index()
    index[field].add(c.v.keys(fixture(0))[field])
    screen = c.Screening(index)
    assert screen.check(fixture(0)) == "holdout"
    assert screen.check(fixture(1)) is None


@pytest.mark.parametrize("change", [
    {"item": "0"}, {"canonical_url": "https://www.example.org/0/?utm_source=abc"},
    {"event_group": "group-0"}, {"source_event_id": "source-0"},
    {"headline": "Port closure disrupts freight traffic after severe storm | Wire"},
    {"headline": "After severe storm port closure disrupts freight traffic"},
    {"headline": "Port closure disrupts freight traffic after severe storms"},
])
def test_syndication_and_event_exclusion(change):
    screen = c.Screening(c.v.empty_index())
    screen.check(fixture(0), reference=True)
    assert screen.check(dict(fixture(1), **change)) in {
        "duplicate", "near_duplicate", "same_event"}


def test_dry_run_counts_leads_once_without_credit(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "BASE", tmp_path)
    monkeypatch.setattr(c, "ADAPTERS", {})
    counts = {"dev": Counter(shipping=1), "calibration": Counter(cyber=2, terrorism=1)}
    monkeypatch.setattr(c, "references", lambda: (c.Screening(c.v.empty_index()), {}, counts))
    monkeypatch.setattr(c.feeds, "RSS", {"news": ("NCSC", "cyber", "", "")})
    monkeypatch.setattr(c.feeds, "fetch", lambda *_: (b"", datetime.now(timezone.utc)))
    record = ("Ransomware incident", "https://example.org/1", "2025-12-01T12:00:00Z", "1")
    monkeypatch.setattr(c.feeds, "entries", lambda _: [record, record])
    monkeypatch.setattr("sys.argv", ["collector", "--exclude-training",
                                     "--deduplicate-events", "--dry-run"])
    c.main()
    report = c.json.loads((tmp_path / "independent-coverage.json").read_text())
    assert report["total_remaining"] == 196
    assert report["unreviewed"] == {"cyber": 1}
    assert report["sources"]["news"]["duplicate"] == 1
    assert not (tmp_path / "independent-candidates.jsonl").exists()
