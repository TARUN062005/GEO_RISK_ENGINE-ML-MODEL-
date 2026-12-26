"""Run python -m scripts.smoke_queries on an isolated loopback MongoDB only.

Set APP_ENV=test, MONGO_URI=mongodb://127.0.0.1:<port>, MONGO_DB=smoke_geo
and MONGO_COLLECTION=smoke_events explicitly. Only the newly created collection
is removed. Existing collections, remote hosts and URI options are rejected.
"""
import asyncio
from datetime import datetime, timezone
import os
import re

from motor.motor_asyncio import AsyncIOMotorClient
from storage.repository import get_events_near_route


def target(env):
    uri, db, name = (env.get(k, "") for k in ("MONGO_URI", "MONGO_DB", "MONGO_COLLECTION"))
    if (env.get("APP_ENV") != "test" or
            not re.fullmatch(r"mongodb://127[.]0[.]0[.]1:[0-9]{1,5}/?", uri) or
            not all(re.fullmatch(r"smoke_[A-Za-z0-9_]{1,48}", s) for s in (db, name))):
        raise ValueError("Explicit local smoke configuration required")
    return uri, db, name


def event(i):
    now = datetime.now(timezone.utc)
    return dict(_id=str(i), canonical_event_id=str(i), schema_version="5",
                source="manual", raw_text=f"Fixture {i}", published_at=now, ingested_at=now,
                location={"type": "Point", "coordinates": [0, 0]},
                ml=dict(label="border_disruption", label_confidence=.9, label_scores={},
                        classification_method="heuristic", location_names=[], ner_method="regex",
                        intensity_score=i / 250, intensity_method="rule_based", intensity_explanation={}))


async def main():
    uri, db, name = target(os.environ)
    client = AsyncIOMotorClient(uri, directConnection=True, tz_aware=True, serverSelectionTimeoutMS=3000)
    try:
        collection = await client[db].create_collection(name)
        try:
            await collection.create_index([("location", "2dsphere")])

            async def check(count, overflow):
                events, distances, truncated = await get_events_near_route(
                    [(0, 0), (0, .01)], collection, mode="road")
                ids = [e.event_id for e in events]
                expected = [str(i) for i in range(count - 1, max(-1, count - 201), -1)]
                if ids != expected or set(ids) != distances.keys() or truncated != overflow:
                    raise AssertionError((count, len(ids), truncated))

            await check(0, False)
            await collection.insert_many([event(i) for i in range(200)])
            await check(200, False)
            await collection.insert_one(dict(event(199), _id="syndicated", ml=event(1)["ml"]))
            await check(200, False)
            await collection.insert_one(event(200))
            await check(201, True)
            await asyncio.gather(*(check(201, True) for _ in range(4)))
            print("PASS: 0, 200, duplicate, 201, four concurrent reads")
        finally:
            await collection.drop()
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
