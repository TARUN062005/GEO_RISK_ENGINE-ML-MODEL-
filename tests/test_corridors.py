from datetime import datetime, timezone
from types import SimpleNamespace
import pytest
from fastapi import HTTPException
from core.geo.route import GeocodedLocation
from core.routing import road
from core.orchestrator import analyze_single_mode_v5
from ingestion.provider_time import provider_time
from storage.repository import _sample_route_waypoints


class Events:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def find(self, query, limit=None):
        self.queries.append(query)
        assert limit is None

        async def stream():
            for doc in self.docs:
                yield doc.copy()
        return stream()


@pytest.mark.asyncio
async def test_geometry_and_no_evidence():
    db = Events([])
    result = await analyze_single_mode_v5("One", "Two", "road", db, geometry=[(40,10),(41,10)])
    mode = result["modes"]["road"]
    assert mode["geometry_method"] == "supplied"
    assert mode["status"] == "INSUFFICIENT_DATA"
    assert mode["safety_score"] is None
    assert db.queries[0]["$or"][0]["location"]["$geoWithin"]["$centerSphere"][0] == [40,10]
    assert db.queries[0]["source"]["$ne"] == "seed"
    with pytest.raises(ValueError):
        await analyze_single_mode_v5("One", "Two", "road", db, geometry=[(40,91),(41,10)])


@pytest.mark.asyncio
async def test_evidence_keeps_real_source_and_no_duplicate():
    now = datetime.now(timezone.utc)
    event = dict(_id="incident", source="rss", raw_text="Conflict near corridor",
                 published_at=now, ingested_at=now, location={"type":"Point","coordinates":[40.5,10]},
                 ml=dict(label="conflict", label_confidence=0.9, label_scores={},
                         classification_method="heuristic", location_names=[], ner_method="regex",
                         intensity_score=0.7, intensity_method="rule_based", intensity_explanation={}))
    result = await analyze_single_mode_v5("One", "Two", "road", Events([event, event]),
                                          geometry=[(40,10),(41,10)])
    mode = result["modes"]["road"]
    assert mode["alerts"] == 1
    assert mode["events"][0]["event_id"] == "incident"
    assert mode["events"][0]["intensity_method"] == "rule_based"
    assert 0 < mode["risk_score"] <= 1


@pytest.mark.asyncio
async def test_legacy_uses_lifespan_database():
    from app.routes.analyze import get_mongo_collection
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    with pytest.raises(HTTPException) as err:
        await get_mongo_collection(request)
    assert err.value.status_code == 503
    request.app.state.events = Events([])
    assert await get_mongo_collection(request) is request.app.state.events


def test_road_method(monkeypatch):
    a = GeocodedLocation("A", 10, 40, "A")
    b = GeocodedLocation("B", 10, 40.01, "B")
    monkeypatch.setattr(road, "OSMNX_MAX_DISTANCE_KM", 10)
    monkeypatch.setattr(road, "_try_osmnx", lambda *_: [(10,40),(10,40.01)])
    assert road.generate_road_route(a,b).method == "osmnx"
    monkeypatch.setattr(road, "_try_osmnx", lambda *_: None)
    assert road.generate_road_route(a,b).method == "estimated"


def test_sparse_dateline_and_timestamp():
    pts = _sample_route_waypoints([(0,179),(0,-179)], 50)
    assert len(pts) > 2 and all(abs(p[1]) >= 179 for p in pts)
    assert provider_time("20260501T160000Z") == provider_time("Fri, 01 May 2026 16:00:00 GMT")
    assert provider_time("invalid") is None


def test_confidence_reduces_risk():
    from core.risk.features import build_event_features
    now = datetime.now(timezone.utc)
    def score(confidence):
        return build_event_features(event_id="a", intensity_score=.8, event_label="conflict",
                                    classifier_confidence=confidence, event_time=now,
                                    reference_time=now, distance_km=0).composite_risk
    assert score(0) == 0 < score(.4) < score(.9)


def test_inference_fallback(monkeypatch, tmp_path):
    from ml import scoring
    monkeypatch.setattr(scoring, "MODEL_PATH", tmp_path / "missing.pkl")
    sample = scoring.IntensityInput(event_label="conflict", classifier_confidence=.7,
                                    ner_entity_count=1, text_length=100, keyword_hits=2)
    assert scoring.extract_intensity_features(sample).shape == (6,)
    assert scoring.score_intensity(sample).method == "rule_based"


@pytest.mark.asyncio
async def test_quota_denial():
    from ingestion.quota_manager import reserve, shared_budget
    class Budget:
        async def update_one(self, query, update, **kwargs):
            return SimpleNamespace(modified_count=0)
    with shared_budget({"provider_budgets": Budget()}):
        assert not await reserve("newsapi")

@pytest.mark.asyncio
async def test_batch_count():
    from storage.repository import get_events_near_route
    db = Events([])
    await get_events_near_route([(0,0),(0,90)],db)
    assert len(db.queries) <= 9
