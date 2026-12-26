import pytest

from ml.train.semantic import TOPICS, choose, unique
from ml.train.corpus import LABELS


def test_split_isolation():
    def record(text, url):
        return {"raw_text": text, "source_url": url}

    seen = set(), set()
    list(unique([record("News item", "a?tracking=1")], seen))
    other = record("Different story", "b")
    assert list(unique([record(" NEWS   ITEM ", "c"), record("Updated", "a#heading"),
                        other, other], seen)) == [other]


def test_topics_cover_contract():
    assert set(TOPICS) == set(LABELS)


@pytest.mark.parametrize("label", ["airspace", "piracy"])
def test_independent_evidence_and_downweighting(label):
    scores = {label: .9, "shipping": .4}
    assert choose([label, "shipping"], scores, {(2, label): .8}, 2) == (label, 1)
    assert choose([label, "shipping"], scores, {(2, label): .1}, 2) == ("shipping", 1)
    assert choose([label], scores, {}, 2) == (label, .2)


def test_disambiguation_uses_semantic_similarity():
    assert choose(["military", "conflict"], {"military": .1, "conflict": .7},
                  {}, 0) == ("conflict", 1)


def test_maritime_supplement_is_deduplicated_and_hash_checked(tmp_path, monkeypatch):
    import hashlib
    from ml.train import semantic

    monkeypatch.setattr(semantic, "OUT", tmp_path)
    path = tmp_path / "pirate_attacks.csv"
    description = "Pirates captured the vessel at sea during an attack"
    path.write_text("attack_type,attack_description\n"
                    f"Hijacked,{description}\nBoarded,{description}\n"
                    "Boarded,The ship was inspected by the port authority\n",
                    encoding="utf8")
    monkeypatch.setattr(semantic, "PIRACY_SHA", hashlib.sha256(path.read_bytes()).hexdigest())
    assert list(semantic.piracy_reports(set())) == [description]
    assert not list(semantic.piracy_reports({description.casefold()}))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unexpected maritime dataset"):
        list(semantic.piracy_reports(set()))
