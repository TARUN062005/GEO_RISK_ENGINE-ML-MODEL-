from ml.classifier import classify_event, affected_modes
from storage.repository import incident_keys


def test_operational_phrases_and_modes():
    assert classify_event("Port closed due to mechanical failure").label == "port_closure"
    assert classify_event("Rail line closed after bridge collapse").label == "infrastructure"
    assert classify_event("Border blockade continues").label == "border_disruption"
    assert affected_modes("piracy") == ["sea"]
    assert affected_modes("airspace") == ["air"]


def test_tracking_parameters_do_not_split_incidents():
    a = {"_id": "a", "source_url": "https://example.org/news/one-story?utm_source=x&id=1"}
    b = {"_id": "b", "source_url": "https://example.org/news/one-story?id=1"}
    assert incident_keys(a) & incident_keys(b)
    b["source_url"] += "2"
    assert incident_keys(a).isdisjoint(incident_keys(b))
