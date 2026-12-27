"""
storage/repository.py
---------------------
MongoDB Repository — Geo-Aware Queries (Log3)

Provides the geo query layer used by the API.
Geographic queries target the MongoDB location 2dsphere index.

Key function:
  get_events_near_route(route_points, radius_km, collection)
    → events, distances, truncated

Design:
  - Route is sampled into waypoints (adaptive spacing)
  - Batches of waypoints use $geoWithin queries
  - Results deduplicated by event_id
  - Only events with schema_version >= "2" returned (Log2+ schema)
"""

from __future__ import annotations

import logging
import math
from bisect import insort
from pymongo.errors import OperationFailure
from ml.classifier import affected_modes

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
    mode: str | None = None,
    max_time_ms: int | None = 5000,
) -> tuple[list[EnrichedEvent], dict[str, float], bool]:
    """
    Query MongoDB for all enriched events within `radius_km` of any
    route waypoint. Uses the 2dsphere index — no collection scan.

    Args:
        route:               List of (lat, lon) tuples defining the route.
        collection:          Motor async MongoDB collection.
        radius_km:           Search radius around each waypoint.
        max_results:         Cap total results to prevent overload.
        min_label_confidence: Discard events below this confidence (Log3).

        mode:                Optional transport filter applied before ranking.

        max_time_ms: Positive MongoDB server budget per query attempt (default
            5000 ms, None uses the driver default). Not a route-wide deadline.

    Retry a rejected disk-sort option or sort memory failure once without
    sorting, only before the first document. Stream the entire retry through
    the same bounded selection. Propagate timeouts and partial cursor errors.

    Returns:
        Tuple of:
          - list[EnrichedEvent]: deduplicated events near route
          - dict[str, float]:   {event_id → distance_km from route}
          - bool: a distinct eligible incident exceeded the result cap
    """
    from datetime import datetime, timezone, timedelta
    from config.settings import MAX_EVENT_AGE_HOURS
    if max_time_ms is not None and (type(max_time_ms) is not int or max_time_ms <= 0):
        raise ValueError("max_time_ms must be a positive integer or None")
    now = datetime.now(timezone.utc)
    length = sum(_haversine_km(*a, *b) for a, b in zip(route, route[1:]))
    spacing = max(length / 100, min(radius_km, WAYPOINT_SPACING_KM))
    waypoints = _sample_route_waypoints(route, spacing)
    dense = _sample_route_waypoints(route, max(1, length / 5000))
    logger.info("Route sampled: %d waypoints (spacing=%.0f km)", len(waypoints), WAYPOINT_SPACING_KM)

    radius_meters = (radius_km + spacing / 2) * 1000.0
    if max_results < 0:
        raise ValueError("max_results cannot be negative")

    # Keep only the best K ranks and their deduplication keys across all cursors.
    # No awaits while updating the shared selection.
    ranks = []
    selected = {}
    owners = {}
    truncated = False

    def discard(rank):
        ranks.remove(rank)
        _, keys = selected.pop(rank)
        for key in keys:
            del owners[key]

    def consider(doc):
        nonlocal truncated
        annotation = doc.get("ml") or {}
        label = annotation.get("label")
        if (doc.get("source") == "seed" or doc.get("seeded") or
                annotation.get("classification_method") == "seed" or
                label in {"safe", "unknown", "unclassified"} or
                (mode is not None and not any(mode in affected_modes(k)
                                          for k in (annotation.get('labels') or [label])))):
            return
        ev = from_mongo_doc(doc)
        score = ev.ml.intensity_score
        if not math.isfinite(score):
            return
        # Once overflow is proven, weaker candidates cannot improve the selection.
        if truncated and (not max_results or (len(ranks) == max_results and -score > ranks[-1][0])):
            return
        lon, lat = ev.location.coordinates
        distance = _min_distance_to_route(lat, lon, dense)
        if distance > radius_km:
            return
        rank = (-score, distance, str(ev.event_id))
        keys = incident_keys(doc) | {("event", ev.event_id)}
        duplicates = {owners[key] for key in keys if key in owners}
        if duplicates and min(duplicates) <= rank:
            return
        for previous in duplicates:
            discard(previous)
        if len(ranks) == max_results:
            truncated = True
            if not ranks or rank >= ranks[-1]:
                return
            discard(ranks[-1])
        insort(ranks, rank)
        selected[rank] = (ev, keys)
        for key in keys:
            owners[key] = rank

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
            for ranked in (True, False):
                cursor = collection.find(query)
                ordered = ranked and hasattr(cursor, "sort")
                started = False
                try:
                    if hasattr(cursor, "batch_size"):
                        cursor.batch_size(min(64, max_results + 1))
                    if max_time_ms is not None and hasattr(cursor, "max_time_ms"):
                        cursor.max_time_ms(max_time_ms)
                    if ordered:
                        cursor.sort("ml.intensity_score", -1)
                        cursor.allow_disk_use(True)
                    async for doc in cursor:
                        started = True
                        if ordered and truncated and len(ranks) == max_results:
                            score = (doc.get("ml") or {}).get("intensity_score")
                            if not ranks or (isinstance(score, (int, float)) and score < -ranks[-1][0]):
                                break
                        try:
                            consider(doc)
                        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                            logger.warning("Invalid event %s: %s", doc.get("_id"), exc)
                    return
                except OperationFailure as exc:
                    unsupported = exc.code in {2, 9, 72, 303, 40415} and "allowdiskuse" in str(exc).lower()
                    if not ordered or started or not (unsupported or exc.code in {16819, 292}):
                        raise
                    logger.warning("Mongo sort rejected (%s), retrying unsorted", exc.code)
                finally:
                    if hasattr(cursor, "close"):
                        await cursor.close()

    await asyncio.gather(*(fetch_batch(waypoints[i:i+12]) for i in range(0, len(waypoints), 12)))
    events = [selected[rank][0] for rank in ranks]
    distances = {ev.event_id: round(rank[1], 3) for ev, rank in zip(events, ranks)}
    return events, distances, truncated
