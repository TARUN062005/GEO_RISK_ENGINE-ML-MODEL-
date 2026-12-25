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


def test_rss_parallel_fetch_keeps_partial_results_and_deduplicates(monkeypatch):
    import asyncio
    from ingestion.sources import rss_feeds as rss
    from ingestion import feed_health
    from unittest.mock import Mock

    feeds = [{"url": str(i), "name": str(i)} for i in range(7)]
    monkeypatch.setattr(rss, "RSS_FEEDS", feeds)
    monkeypatch.setattr(feed_health, "should_fetch_feed", lambda *_: True)
    monkeypatch.setattr(feed_health, "get_feed_health", lambda *_: Mock(consecutive_failures=1))
    active = peak = 0

    async def get(self, url):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        if url == "0":
            raise TimeoutError()
        return Mock(text=url)

    monkeypatch.setattr(rss.httpx.AsyncClient, "get", get)
    monkeypatch.setattr(rss, "_parse_rss_xml", lambda text, feed: [
        dict(title="shared", description="", publisher="example", link="https://example.org/shared"),
        dict(title=text, description="", publisher="example", link="https://example.org/"+text)])
    monkeypatch.setattr(rss, "provider_time", lambda _: None)
    results = asyncio.run(rss.fetch_rss_events())
    assert peak == 4
    assert len(results) == 7
