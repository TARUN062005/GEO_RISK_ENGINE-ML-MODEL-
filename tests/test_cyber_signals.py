"""Headline-only regression cases for approved advisory signals."""
import pytest

from ml.classifier_heuristic import _heuristic_classify


@pytest.mark.parametrize("headline, expected", [
    pytest.param('Active exploitation of vulnerability affecting Microsoft .NET Framework ASP.NET', "cyber", id="1-56"),
    pytest.param('China-linked malicious actors called out by UK and international partners for targeting sensitive data globally', "cyber", id="2-1"),
    pytest.param('Incident affecting ASOS customers', "unclassified", id="2-2"),
    pytest.param('Exploitation of vulnerabilities affecting Citrix NetScaler ADC and Citrix NetScaler Gateway', "cyber", id="2-3"),
    pytest.param('UK and allies expose spyware used by Iranian state actors to target dissidents, activists and journalists', "cyber", id="2-4"),
    pytest.param('UK and partners expose Russian state-supported actors for new \u2018zero-click\u2019 phishing campaign targeting Western organisations', "cyber", id="2-5"),
    pytest.param('Alert: NCSC issues advice following global targeting of Fortinet firewalls and VPN gateways', "cyber", id="2-6"),
])
def test_advisory_headline(headline, expected):
    assert _heuristic_classify(headline).label == expected


@pytest.mark.parametrize("headline", [
    "Active exploitation of migrant workers reported",
    "New firewall and VPN gateways available",
    "Government survey studies vulnerability to drought",
    "Retailers targeting sensitive data for deletion",
])
def test_context_alone_is_not_cyber(headline):
    assert _heuristic_classify(headline).scores["cyber"] == 0


@pytest.mark.parametrize("headline", [
    "State-linked hackers steal confidential data",
    "Attackers targeting VPN gateways",
    "Firewall targeted by hackers",
    "Vulnerability exploitation confirmed",
])
def test_cyber_signal_variants(headline):
    assert _heuristic_classify(headline).label == "cyber"
