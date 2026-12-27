import json

import pytest

from scripts import validate_candidates as v


def candidate(**kwargs):
    row = dict(v.TEMPLATE, item="one", event_group="a", headline="A vessel boarded",
               publisher="Example", canonical_url="https://example.org/story",
               proposed_split="dev", target_category="piracy",
               published_utc="2026-09-02T12:00:00Z", first_observed_utc="2026-09-02T12:30:00Z")
    return dict(row, **kwargs)


def test_missing_index_never_clears():
    r = v.audit([json.dumps(candidate())], v.empty_index(), 0)
    assert not r["ok"] and r["holdout"] == "unverified"
    assert r["provisional"]["piracy"]["remaining"] == 39
    assert sum(x["quota"] for x in r["provisional"].values()) == 167


def test_hash_only_overlap(tmp_path):
    path = tmp_path/"hashes.json"
    doc = {k:[h] for k,h in v.keys(candidate()).items()}
    path.write_text(json.dumps(dict(doc,count=1)))
    r = v.audit([json.dumps(candidate())],v.empty_index(),0,v.read_index(path))
    assert r["overlapping_rows"] == 1 and not r["ok"]
    assert "vessel" not in json.dumps(r)
    path.write_text("{}")
    with pytest.raises(ValueError):
        v.read_index(path)


def test_duplicate_variants():
    row = candidate(item="two",event_group="b",headline="A VESSEL boarded!",
                    canonical_url="http://www.example.org/story/?utm_source=test#fragment")
    rows = list(map(json.dumps,[candidate(),row]))
    r = v.audit(rows,v.empty_index(),0)
    assert r["issues"] == [[2,"duplicate headline"],[2,"duplicate url"]]
    known = {k:{h} for k,h in v.keys(candidate()).items()}
    assert len(v.audit(rows[1:],known,0)["issues"]) == 2


@pytest.mark.parametrize("change", [dict(headline=None),dict(proposed_split="calibration"),
                                    dict(eligible_for_evaluation=True),dict(sampling="random"),
                                    dict(target_category="other"),dict(extra=True)])
def test_invalid(change):
    with pytest.raises(ValueError):
        v.validate(candidate(**change))


def test_separate_military_and_missing_url():
    lines = [json.dumps(candidate(target_category="military"))]
    r = v.audit(lines,v.empty_index(),1,v.empty_index())
    assert r["military"] == 1 and not r["ok"]
    assert sum(x["remaining"] for x in r["provisional"].values()) == 167
