import asyncio
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock
import pytest


def test_public_feed_explicitly_excludes_seeds(monkeypatch):
    from app import main
    client = MagicMock()
    monkeypatch.setitem(main._app_state, 'mongo_client', client)
    collection = client.__getitem__.return_value.__getitem__.return_value
    asyncio.run(main.recent_incidents())
    query = collection.find.call_args.args[0]
    assert query['seeded'] == {'$ne': True}
    assert 'seed' in query['source']['$nin']
    assert query['ml.classification_method'] == {'$ne': 'seed'}


@pytest.mark.parametrize('mode,uri,db', [
    ('production', 'mongodb://localhost', 'geo_risk_test'),
    ('test', 'mongodb://example.org', 'geo_risk_test'),
    ('development', 'mongodb://localhost', 'geo_risk'),
])
def test_seed_isolation(monkeypatch, mode, uri, db):
    from scripts import seed_db
    monkeypatch.setenv('ALLOW_SYNTHETIC_EVENTS', '1')
    monkeypatch.setenv('APP_ENV', mode)
    client = MagicMock()
    monkeypatch.setattr(seed_db, 'AsyncIOMotorClient', client)
    with pytest.raises(RuntimeError):
        asyncio.run(seed_db.seed(uri, db, 1))
    client.assert_not_called()


def test_worker_freshness():
    from scripts.check_worker import healthy
    now = datetime.now(timezone.utc)
    row = {'interval': 180, 'completed': now}
    assert healthy(row, now)
    assert not healthy(row, now + timedelta(hours=1))
    assert not healthy(None, now)
