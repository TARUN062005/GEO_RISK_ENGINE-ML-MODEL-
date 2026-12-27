import pytest
from ml.classifier_heuristic import _heuristic_classify, _KEYWORD_RULES
from ml.scoring import IntensityInput, extract_intensity_features, _rule_based_score, _LABEL_BASE_SEVERITY
from core.risk.features import EventFeatures, compute_composite_risk
from core.risk.model import compute, _LABEL_MULTIPLIERS
from ml.train.corpus import LABELS


@pytest.mark.parametrize("text,label", [
    *((word, "unclassified") for word in ("warm", "warning", "warehouse", "Portugal", "portfolio")),
    ("war", "conflict"), ("ports", "shipping"), ("airport closed, flights cancelled", "airspace"),
    ("casualties", "conflict"), ("sanctioned", "sanctions"), ("pirates", "piracy"),
    ("terrorists", "terrorism"), ("protesters", "protest"),
])
def test_boundaries(text, label):
    assert _heuristic_classify(text).label == label


def test_policy_coverage():
    labels = set(LABELS) | {k for k, _ in _KEYWORD_RULES} | {"unclassified", "safe"}
    assert labels <= _LABEL_BASE_SEVERITY.keys() & _LABEL_MULTIPLIERS.keys()
    assert _LABEL_BASE_SEVERITY["sanctions"] == _LABEL_BASE_SEVERITY["sanction"]


def fixture(label):
    features = extract_intensity_features(IntensityInput(label, .8, 2, 100, 1))
    score, _ = _rule_based_score(features)
    event = EventFeatures("fixture", score, 1, 1, label, .8, compute_composite_risk(score, 1, 1))
    return compute([event]).final_score


def test_fixture():
    scores = {k: fixture(k) for k in ("sanction", "sanctions", "port_closure", "airspace",
                                      "military", "conflict", "unclassified")}
    print(scores)
    assert scores["sanctions"] == scores["sanction"]
