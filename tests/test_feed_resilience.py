import asyncio
from unittest.mock import AsyncMock, Mock, patch


def test_failed_source_does_not_block_other_feeds():
    from ingestion import realtime_worker as worker
    qm = Mock()
    qm.can_fetch.return_value = True
    event = {"event_id": "item", "source": "rss", "source_url": "https://example.org/a"}
    with patch("ingestion.quota_manager.get_quota_manager", return_value=qm), \
            patch.object(worker, "fetch_gdelt_events", AsyncMock(side_effect=TimeoutError)), \
            patch.object(worker, "fetch_rss_events", AsyncMock(return_value=[event])), \
            patch.object(worker, "fetch_news_api_events", AsyncMock(return_value=[dict(event, event_id="other")])):
        assert asyncio.run(worker._fetch_all_sources()) == [event]
    qm.record_request.assert_called_once_with("rss")
