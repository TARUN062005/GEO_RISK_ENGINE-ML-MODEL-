from datetime import datetime, timezone
from weakref import WeakValueDictionary

import pytest

from core.orchestrator import analyze_single_mode_v5
from storage.repository import get_events_near_route


class Document(dict):
    pass


class Dense:
    def __init__(self, values):
        self.values = values
        self.live = WeakValueDictionary()
        self.peak = 0

    def find(self, query):
        async def stream():
            now = datetime.now(timezone.utc)
            for key, label, score in self.values:
                doc = Document(
                    _id=str(key), source="rss", raw_text="Incident " + str(key),
                    published_at=now, ingested_at=now,
                    location={"type": "Point", "coordinates": [40, 10]},
                    ml=dict(label=label, label_confidence=.9, label_scores={},
                            classification_method="heuristic", location_names=[], ner_method="regex",
                            intensity_score=score, intensity_method="rule_based", intensity_explanation={}),
                )
                self.live[id(doc)] = doc
                self.peak = max(self.peak, len(self.live))
                yield doc
        return stream()


async def road(db):
    result = await analyze_single_mode_v5("One", "Two", "road", db, geometry=[(40, 10), (40.01, 10)])
    return result["modes"]["road"]


@pytest.mark.asyncio
async def test_stream_retains_late_highest_scores():
    db = Dense([(i, "conflict", i / 3000) for i in range(3000)])
    result = await get_events_near_route([(10, 40)], db, max_results=4)
    assert db.peak <= 5
    assert [e.event_id for e in result[0]] == ["2999", "2998", "2997", "2996"]
    assert len(result[1]) == 4


@pytest.mark.asyncio
async def test_road_survives_dense_sea_and_air():
    db = Dense([(i, "piracy" if i % 2 else "airspace", .95) for i in range(500)]
               + [("road", "border_disruption", .55)])
    mode = await road(db)
    assert [e["event_id"] for e in mode["events"]] == ["road"]
    assert mode["truncated"] is False


@pytest.mark.asyncio
async def test_reports_real_overflow():
    db = Dense([(i, "conflict", .8) for i in range(201)])
    mode = await road(db)
    assert mode["alerts"] == 200
    assert mode["truncated"] is True


@pytest.mark.asyncio
async def test_exact_cap_with_duplicates_and_overlapping_batches():
    db = Dense([("a", "conflict", .4), ("b", "conflict", .5), ("a", "conflict", .9)])
    events, distances, truncated = await get_events_near_route(
        [(10, 40), (10, 55)], db, max_results=2)
    assert [(e.event_id, e.ml.intensity_score) for e in events] == [("a", .9), ("b", .5)]
    assert set(distances) == {"a", "b"}
    assert not truncated


@pytest.mark.asyncio
async def test_ranked_cursor_stops_after_overflow_and_ties():
    class Ranked(Dense):
        read = 0
        closed = False

        def find(self, query):
            self.stream = super().find(query)
            return self

        def sort(self, key, direction):
            assert (key, direction) == ("ml.intensity_score", -1)
            self.values.sort(key=lambda item: -item[2])
            return self

        def batch_size(self, size):
            assert size == 3

        def allow_disk_use(self, enabled):
            assert enabled

        async def __aiter__(self):
            async for doc in self.stream:
                self.read += 1
                yield doc

        async def close(self):
            self.closed = True
            await self.stream.aclose()

    db = Ranked([(i, "conflict", .1) for i in range(5000)] +
                [("sea", "shipping", .95), ("d", "conflict", .8), ("c", "conflict", .8),
                 ("b", "conflict", .8), ("a", "conflict", .8)])
    events, _, truncated = await get_events_near_route([(10, 40)], db, max_results=2, mode="road")
    assert [e.event_id for e in events] == ["a", "b"]
    assert db.read == 6 and db.closed and truncated


@pytest.mark.asyncio
@pytest.mark.parametrize("code,partial,retry", [(292, False, True), (72, False, True),
                                                 (50, False, False), (292, True, False)])
async def test_sort_retry(code, partial, retry):
    from pymongo.errors import OperationFailure

    class Cursor:
        closed = False
        ranked = False

        def batch_size(self, n):
            self.size = n

        def max_time_ms(self, ms):
            self.timeout = ms

        def sort(self, key, direction):
            self.ranked = True

        def allow_disk_use(self, enabled):
            assert enabled

        async def __aiter__(self):
            if self.ranked and not partial:
                raise OperationFailure("allowDiskUse", code)
            async for doc in Dense([(1, "conflict", .1), (2, "conflict", .9)]).find({}):
                yield doc
                if self.ranked:
                    raise OperationFailure("partial", code)

        async def close(self):
            self.closed = True

    class Collection:
        cursors = []

        def find(self, query):
            self.cursors.append(Cursor())
            return self.cursors[-1]

    db = Collection()
    call = get_events_near_route([(10, 40)], db, max_results=1, max_time_ms=750)
    if retry:
        events, _, truncated = await call
        assert truncated and events[0].event_id == "2"
    else:
        with pytest.raises(OperationFailure):
            await call
    assert len(db.cursors) == 1 + retry
    assert all(c.closed and c.timeout == 750 and c.size == 2 for c in db.cursors)


@pytest.mark.asyncio
async def test_v5_contract():
    from app.routes.analyze import ModeResult, SingleModeV5Response, MultiModeV5Response
    from pydantic import ValidationError
    assert ModeResult.model_json_schema()["properties"]["truncated"]["type"] == "boolean"
    with pytest.raises(ValidationError):
        ModeResult(status="LOW", truncated="false")

    class Failure:
        def find(self, query):
            raise RuntimeError("unavailable")

    for db in (Dense([(1, "conflict", .8)]), Failure()):
        result = await analyze_single_mode_v5("One", "Two", "road", db, geometry=[(40, 10), (40.01, 10)])
        for schema in (SingleModeV5Response, MultiModeV5Response):
            mode = schema.model_validate(result).modes["road"]
            assert mode.truncated is False
            if isinstance(db, Failure):
                assert mode.status == "ERROR" and mode.degraded and mode.risk_score is None


def test_smoke_environment():
    from scripts.smoke_queries import target
    env = dict(APP_ENV="test", MONGO_URI="mongodb://127.0.0.1:27017",
               MONGO_DB="smoke_geo", MONGO_COLLECTION="smoke_events")
    assert target(env)[1:] == ("smoke_geo", "smoke_events")
    for key in env:
        with pytest.raises(ValueError):
            target({**env, key: "production"})
