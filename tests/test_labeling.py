import pytest
from ml.train.labeling import annotate, representatives, partition, SOURCES
from ml.train.corpus import LABELS, checked


def event(i, text, **kwargs):
    return dict(event_id=str(i), source_url=f"https://example.org/{i}", raw_text=text,
                status="pending", review_source="gdelt-weak", themes=[], cameo_roots=[], **kwargs)


def test_abstention_and_provenance():
    r = event(1, "Warm weekend in Portugal")
    result = annotate(r)
    assert not result["suggested_labels"] and set(result["unknown_labels"]) == set(LABELS)
    assert set(result["votes"]) == set(SOURCES)
    r.update(raw_text="Flights cancelled after protests", themes=["OTHER", "MILITARY"], cameo_roots=["14"])
    result = annotate(r)
    assert set(result["suggested_labels"]) == {"protest", "military", "airspace"}
    assert result["votes"]["cameo"]["protest"] == ["14"]
    assert result["votes"]["gkg"]["military"] == ["MILITARY"]
    assert result["votes"]["keyword"]["airspace"]
    assert "OTHER" in result["themes"]
    with pytest.raises(ValueError):
        list(checked([result]))


def test_transitive_duplicates_and_time():
    a, b = event(1, "A headline"), event(2, "A HEADLINE!", gdelt_event_ids=["4"])
    c = event(3, "Updated", gdelt_event_ids=["4"])
    d = event(4, "More")
    d["source_url"] = c["source_url"]+"?utm_medium=x"
    assert representatives([a, b, c, d, event(5, "Other")]) == [0, 0, 0, 0, 4]
    assert [partition(t) for t in ["20260831", "20260901", "20261101", "20261220"]] == [
        "train", "dev", "calibration", "test"]
