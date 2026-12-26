import pytest

from scripts.rare_review import KADUNA, revise
from ml.train.corpus import require_corpus


def test_revision_is_specific_and_never_production_eligible():
    original = dict(item=KADUNA, labels=["unknown"], review_source="ai",
                    status="ai_reviewed", relevance="unknown")
    updated = revise(original)
    assert original["labels"] == updated["previous_labels"] == ["unknown"]
    assert updated["labels"] == ["terrorism"]
    assert updated["uncertain"] and updated["relevance"] == "unknown"
    with pytest.raises(ValueError):
        require_corpus([updated])
    with pytest.raises(ValueError):
        revise(updated)
    other = dict(original, item="unrelated")
    assert revise(other) == other
