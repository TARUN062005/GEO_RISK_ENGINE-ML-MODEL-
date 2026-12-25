"""
storage/repository.py
---------------------
MongoDB Repository — Geo-Aware Queries (Log3)

Provides the geo query layer used by the API.
Uses MongoDB 2dsphere index — NO full collection scan.

Key function:
  get_events_near_route(route_points, radius_km, collection)
    → list[EnrichedEvent]

Design:
  - Route is sampled into waypoints (every ~25 km arc)
  - Each waypoint issues a $geoWithin / $nearSphere query
  - Results deduplicated by event_id
  - Only events with schema_version >= "2" returned (Log2+ schema)
"""

from __future__ import annotations

import logging
import math
from typing import Any

from storage.schema import EnrichedEvent, from_mongo_doc

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_RADIUS_KM: float = 50.0      # Buffer around route
WAYPOINT_SPACING_KM: float = 100.0   # Sample route every N km (Phase 3: increased from 25)


# ---------------------------------------------------------------------------
# Haversine distance helper (no external dep)
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two (lat, lon) points in km."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    a = min(1.0, max(0.0, a))
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ---------------------------------------------------------------------------
# Route sampling
# ---------------------------------------------------------------------------

def _sample_route_waypoints(
    route: list[tuple[float, float]],
    spacing_km: float = WAYPOINT_SPACING_KM,
) -> list[tuple[float, float]]:
    """
    Downsample a dense route to evenly-spaced waypoints.
    Ensures we query at most one point per `spacing_km`.
    Always includes first and last point.
    """
    if not route or spacing_km <= 0:
        raise ValueError("Route and positive spacing required")
    waypoints = [route[0]]
    remaining = spacing_km
    for a, b in zip(route, route[1:]):
        length = _haversine_km(*a, *b)
        delta = (b[1] - a[1] + 180) % 360 - 180
        while remaining < length:
            f = remaining / length
            waypoints.append((a[0] + f * (b[0] - a[0]), (a[1] + f * delta + 180) % 360 - 180))
            remaining += spacing_km
        remaining -= length
    if waypoints[-1] != route[-1]:
        waypoints.append(route[-1])
    return waypoints


# ---------------------------------------------------------------------------
# Distance from a point to the nearest waypoint on route
# ---------------------------------------------------------------------------

def _min_distance_to_route(
    event_lat: float,
    event_lon: float,
    route: list[tuple[float, float]],
) -> float:
    """Return distance (km) from event to the nearest route waypoint."""
    return min(
        _haversine_km(event_lat, event_lon, wlat, wlon)
        for wlat, wlon in route
    )


# ---------------------------------------------------------------------------
# Main geo query
# ---------------------------------------------------------------------------

def incident_keys(doc):
    """Match syndicated URLs and normalized headlines within a UTC day and locality."""
    from urllib.parse import urlsplit
    import re
    keys = {("id", str(doc.get("canonical_event_id") or doc.get("_id")))}
    raw = doc.get("source_url") or ""
    try:
        url = urlsplit(raw)
        if url.hostname and len(url.path) > 8:
            keys.add(("url", url.hostname, url.path.rstrip("/"), tuple(sorted(
                x for x in url.query.split("&") if x and not x.startswith(("utm_", "fbclid=", "gclid="))))))
    except ValueError:
        pass
    headline = " ".join(re.findall(r"\w+", (doc.get("raw_text") or "").casefold())[:16])
    coords = (doc.get("location") or {}).get("coordinates", [])
    if len(headline) >= 40 and len(coords) == 2 and all(isinstance(x, (int,float)) for x in coords):
        keys.add(("story", headline, str(doc.get("published_at"))[:10], *(round(x, 1) for x in coords)))
    return keys


async def get_events_near_route(
    route: list[tuple[float, float]],
    collection,                          # motor AsyncIOMotorCollection
    radius_km: float = DEFAULT_RADIUS_KM,
    max_results: int = 200,
    min_label_confidence: float = 0.50,  # Log3: confidence threshold
) -> tuple[list[EnrichedEvent], dict[str, float]]:
    """
    Query MongoDB for all enriched events within `radius_km` of any
    route waypoint. Uses the 2dsphere index — no collection scan.

    Args:
        route:               List of (lat, lon) tuples defining the route.
        collection:          Motor async MongoDB collection.
        radius_km:           Search radius around each waypoint.
        max_results:         Cap total results to prevent overload.
        min_label_confidence: Discard events below this confidence (Log3).

    Returns:
        Tuple of:
          - list[EnrichedEvent]: deduplicated events near route
          - dict[str, float]:   {event_id → distance_km from route}
    """
    from datetime import datetime, timezone, timedelta
    from config.settings import MAX_EVENT_AGE_HOURS
    now = datetime.now(timezone.utc)
    length = sum(_haversine_km(*a, *b) for a, b in zip(route, route[1:]))
    spacing = max(length / 100, min(radius_km, WAYPOINT_SPACING_KM))
    waypoints = _sample_route_waypoints(route, spacing)
    dense = _sample_route_waypoints(route, max(1, length / 5000))
    logger.info("Route sampled: %d waypoints (spacing=%.0f km)", len(waypoints), WAYPOINT_SPACING_KM)

    radius_meters = (radius_km + spacing / 2) * 1000.0
    seen_ids = set()
    raw_docs: list[dict[str, Any]] = []

    import asyncio
    semaphore = asyncio.Semaphore(3)

    async def fetch_batch(batch):
        async with semaphore:
            query = {
                "$or": [{"location": {"$geoWithin": {"$centerSphere": [
                    [lon, lat], radius_meters / 6371000.0
                ]}}} for lat, lon in batch],
                "published_at": {"$gte": now - timedelta(hours=MAX_EVENT_AGE_HOURS), "$lte": now},
                "source": {"$ne": "seed"},
                "seeded": {"$ne": True},
                "ml.classification_method": {"$ne": "seed"},
                "ml.label": {"$nin": ["safe", "unknown", "unclassified"]},
                "ml.label_confidence": {"$gte": min_label_confidence},
                "schema_version": {"$gte": "2"},
            }
            async for doc in collection.find(query):
                if doc["_id"] not in seen_ids:
                    seen_ids.add(doc["_id"])
                    raw_docs.append(doc)

    await asyncio.gather(*(fetch_batch(waypoints[i:i+12]) for i in range(0,len(waypoints),12)))
    seen_ids.clear()
    raw_docs.sort(key=lambda doc: float((doc.get("ml") or {}).get("intensity_score") or 0)
                  if isinstance((doc.get("ml") or {}).get("intensity_score"), (int,float)) else 0, reverse=True)
    logger.info("Geo query returned %d unique events.", len(raw_docs))

    # Deserialize + compute per-event distances
    events: list[EnrichedEvent] = []
    distances: dict[str, float] = {}

    for doc in raw_docs:
        try:
            ev = from_mongo_doc(doc)
            # Distance from event to nearest point on route
            ev_lon, ev_lat = ev.location.coordinates
            dist = _min_distance_to_route(ev_lat, ev_lon, dense)
            if dist > radius_km:
                continue
            keys = incident_keys(doc)
            if not seen_ids.isdisjoint(keys):
                continue
            seen_ids.update(keys)
            events.append(ev)
            distances[ev.event_id] = round(dist, 3)
        except Exception as exc:
            logger.warning("Failed to deserialize event %s: %s", doc.get("_id"), exc)

    events.sort(key=lambda e: (-e.ml.intensity_score, distances[e.event_id]))
    if len(events)>max_results:
        logger.warning("Incident results truncated from %d to %d",len(events),max_results)
    return events[:max_results], distances
