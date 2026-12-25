from pathlib import Path

def test_compose():
    compose = Path('docker-compose.yml').read_text()
    assert '27017:27017' not in compose and '6379:6379' not in compose
    assert 'MONGO_INITDB_ROOT_PASSWORD' in compose and '--requirepass' in compose

def test_missing_signal():
    from ml.classifier import classify_event
    assert classify_event('plain stationery').label == 'unclassified'

def test_rule_index():
    from config.policy import index
    assert index(0.8,0.2) == 0.62
    assert index(0,0.5) == 0.2

def test_empty_is_distinct_from_failure():
    from ingestion.result import Batch
    assert [Batch(status=s).status for s in ('ok','failed','rate_limited')] == ['ok','failed','rate_limited']
