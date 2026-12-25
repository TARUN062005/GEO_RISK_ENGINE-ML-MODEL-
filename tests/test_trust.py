from pathlib import Path

def test_compose():
    compose = Path('docker-compose.yml').read_text()
    assert '27017:27017' not in compose and '6379:6379' not in compose
    assert 'MONGO_INITDB_ROOT_PASSWORD' in compose and '--requirepass' in compose
