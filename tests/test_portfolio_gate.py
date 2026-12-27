from copy import deepcopy

import pytest

from ml.train.portfolio_gate import LABELS, corpus_blockers, quality_blockers


def report():
    return dict(split_hash="same", brier=.1, prevalence_brier=.2,
                classes={k:dict(f1=.8, recall=.8, support=50) for k in LABELS})


def test_every_category_required():
    base = report()
    candidate = deepcopy(base)
    assert quality_blockers(candidate, base, base, final=True) == []
    candidate["classes"]["shipping"].update(recall=.39, support=49)
    assert set(quality_blockers(candidate, base, base, final=True)) == {
        "recall shipping", "support shipping"}
    del candidate["classes"]["shipping"]
    with pytest.raises(ValueError):
        quality_blockers(candidate, base, base, final=True)


def test_different_exam_and_nan_are_rejected():
    base = report()
    for update in (dict(split_hash="other"), dict(brier=float("nan"))):
        with pytest.raises(ValueError):
            quality_blockers(dict(base, **update), base, base, final=False)


def test_no_approval_by_ai_votes_only():
    issues = corpus_blockers([dict(labels=["cyber"], review_source="ai", item="fixture")])
    assert "missing AI provenance" in issues
    assert "cyber needs 50" in issues
