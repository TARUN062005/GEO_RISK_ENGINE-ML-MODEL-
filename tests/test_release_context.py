from ml.inference.context_rules import tighten


def test_keyword_context():
    assert not tighten("Navy Pier redevelopment", {"military", "shipping"})
    assert tighten("Vessel grounded", {"shipping"}) == {"shipping"}
    assert tighten("Military deployment", {"military"}) == {"military"}
    assert not tighten("Threat to civil aircraft from warships", {"military"})
    assert tighten("Boarding", {"piracy"}) == {"piracy"}
