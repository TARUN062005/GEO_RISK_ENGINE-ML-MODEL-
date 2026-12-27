"""
ingestion/realtime_worker.py
----------------------------
Real-Time Continuous Ingestion Worker (Log5, hardened Log15, optimized Log16)

Replaces batch-only ingestion with a continuous hybrid system:
  - Fetches from GDELT, RSS feeds, and News APIs
  - Runs every 2-5 minutes (configurable)
  - Deduplicates by URL hash across all sources
  - Verifies source credibility before storage
  - Tags events with geo zone matches
  - Stores enriched events with full provenance

Log15: Production hardening.
  - Quota-aware scheduling (per-source intervals + daily limits)
  - Source-specific fetch intervals (RSS: 3min, GDELT: 15min, APIs: 30min)
  - Structured quota/health logging
  - Feed health monitoring
  - Graceful skip when quotas exhausted

Log16: Render Free Tier optimization.
  - Memory monitoring with gc.collect() after each cycle
  - Memory guard (aggressive cleanup if >400MB)
  - Generator-based processing for reduced peak memory
  - All transformer models removed — pure heuristic ML
  - Target: <350MB runtime on 512MB Render Free Tier

Does NOT replace ingestion/worker.py — extends it.
The existing ingest_batch() remains available for manual/cron use.

Usage:
    python -m ingestion.realtime_worker
    python -m ingestion.realtime_worker --interval 120 --once
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import logging
import os
import signal
import sys
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional

# Ensure project root is on sys.path so this works as both:
#   python ingestion/realtime_worker.py        (script)
#   python -m ingestion.realtime_worker        (module)
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from ingestion.gdelt import fetch_latest_events as fetch_gdelt_events, RawEvent
from ingestion.sources.rss_feeds import fetch_rss_events
from ingestion.sources.newsapi import fetch_news_api_events
from ingestion.verification import verify_source, batch_verify
from ingestion.normalize import resolve_coordinates
from ingestion.relevance_filter import is_geopolitically_relevant, is_ml_relevant
from ingestion.clustering import cluster_incidents
from ml.inference.pipeline import run_ml_inference, run_ml_inference_batch
from storage.schema import EnrichedEvent, GeoPoint, MLAnnotation, to_mongo_doc
from core.geo.zones import match_event_to_zones
from core import metrics
from ml.inference import portfolio, shadow

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Log16: Memory monitoring utilities
# ---------------------------------------------------------------------------

_MEMORY_WARNING_MB = 400  # Trigger aggressive cleanup above this
_MEMORY_LIMIT_MB = 480    # Hard warning threshold


def _get_memory_mb() -> float:
    """Get current process RSS memory in MB."""
    try:
        import resource
        # Linux: getrusage returns KB on some systems, bytes on others
        rusage = resource.getrusage(resource.RUSAGE_SELF)
        return rusage.ru_maxrss / 1024  # Convert KB to MB
    except ImportError:
        pass
    try:
        # Fallback: read /proc/self/status on Linux
        with open('/proc/self/status', 'r') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024  # KB to MB
    except (FileNotFoundError, ValueError, IndexError):
        pass
    return 0.0


def _memory_cleanup(force: bool = False) -> float:
    """
    Log16: Run garbage collection and return current memory usage.
    If force=True or memory > warning threshold, run aggressive cleanup.
    """
    mem_before = _get_memory_mb()

    if force or mem_before > _MEMORY_WARNING_MB:
        # Aggressive: collect all generations
        gc.collect(2)
        gc.collect(1)
        gc.collect(0)
    else:
        # Light: just generation 0
        gc.collect(0)

    mem_after = _get_memory_mb()

    if mem_before > 0:
        freed = mem_before - mem_after
        if freed > 1:
            logger.info(
                "Memory cleanup: %.1fMB → %.1fMB (freed %.1fMB)",
                mem_before, mem_after, freed,
            )

    if mem_after > _MEMORY_LIMIT_MB:
        logger.warning(
            "⚠️  Memory usage HIGH: %.1fMB / 512MB limit!",
            mem_after,
        )

    return mem_after

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

try:
    from config.settings import (
        INGEST_INTERVAL_SECONDS,
        MONGO_COLLECTION as SETTINGS_MONGO_COLLECTION,
        MONGO_DB as SETTINGS_MONGO_DB,
        MONGO_URI as SETTINGS_MONGO_URI,
    )
except Exception:
    INGEST_INTERVAL_SECONDS = 180
    SETTINGS_MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    SETTINGS_MONGO_DB = os.environ.get("MONGO_DB", "geo_risk")
    SETTINGS_MONGO_COLLECTION = os.environ.get("MONGO_COLLECTION", "geo_events")

DEFAULT_INTERVAL_SECONDS = INGEST_INTERVAL_SECONDS
MONGO_URI = SETTINGS_MONGO_URI
MONGO_DB = SETTINGS_MONGO_DB
MONGO_COLLECTION = SETTINGS_MONGO_COLLECTION

_shutdown_event = asyncio.Event()


from ingestion.validation import _is_valid_raw_event


# ---------------------------------------------------------------------------
# MongoDB Hardened Operations
# ---------------------------------------------------------------------------
async def test_mongodb_connection(client, max_retries: int = 5, base_delay: float = 2.0) -> bool:
    """
    Perform startup database connectivity test with exponential backoff.
    Fails fast (raises exception) if connection fails.
    """
    from config.settings import get_mongo_host, MONGO_URI
    host = get_mongo_host(MONGO_URI)
    logger.info("Initializing startup MongoDB connectivity test to host: %s", host)

    for attempt in range(1, max_retries + 1):
        try:
            metrics.inc("mongo_reconnect_attempts")
            # Ping the admin database to verify connection
            await client.admin.command("ping")
            metrics.inc("mongo_reconnect_successes")
            logger.info("✓ MongoDB connectivity test succeeded! Connected to %s", host)
            return True
        except Exception as exc:
            metrics.inc("error_db_connection")
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "⚠️ MongoDB connectivity test attempt %d/%d failed: %s. Retrying in %.1fs...",
                attempt, max_retries, exc, delay
            )
            if attempt == max_retries:
                logger.error("❌ MongoDB connection could not be established after %d attempts. Failing fast.", max_retries)
                raise
            await asyncio.sleep(delay)
    return False


async def safe_mongo_write(collection, doc: dict, max_retries: int = 3, base_delay: float = 1.0) -> bool:
    """
    Safely write a document to MongoDB, with retries and exponential backoff
    to handle transient connection issues non-blockingly.
    """
    for attempt in range(1, max_retries + 1):
        try:
            await collection.update_one(
                {"_id": doc["_id"]},
                {"$setOnInsert": doc},
                upsert=True,
            )
            return True
        except Exception as exc:
            metrics.inc("error_db_write")
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "MongoDB write failed (attempt %d/%d) for event %s: %s. Retrying in %.1fs...",
                attempt, max_retries, doc.get("_id"), exc, delay
            )
            if attempt == max_retries:
                logger.error("❌ MongoDB write permanently failed for event %s", doc.get("_id"))
                raise
            await asyncio.sleep(delay)
    return False


# ---------------------------------------------------------------------------
# Multi-Source Fetch — Log15: Quota-Aware
# ---------------------------------------------------------------------------

async def _fetch_all_sources(max_per_source: int = 50, failures=None, outcomes=None) -> list[dict]:
    """
    Fetch events from all configured sources in parallel.

    Log15: Quota-aware fetching.
      - Each source checks its own quota before fetching
      - Sources are skipped gracefully when exhausted
      - Per-source intervals prevent over-fetching
      - Structured logging of quota state
    """
    from ingestion.quota_manager import get_quota_manager

    qm = get_quota_manager()
    results: list[dict] = []
    seen_hashes: set[str] = set()

    # Log15: Log quota state at start of cycle
    logger.info("Quota state: %s", qm.status_summary())

    async def bounded(name, request):
        try:
            batch = await asyncio.wait_for(request, timeout=35)
            status = getattr(batch, "status", "ok")
            if outcomes is not None:
                outcomes[name] = status
            if failures is not None and status in {"failed", "partial"}:
                failures.append(name)
            return batch
        except Exception as exc:
            if outcomes is not None:
                outcomes[name] = "failed"
            if failures is not None:
                failures.append(name)
            logger.warning("[%s] unavailable (%s)", name, type(exc).__name__)
            return []

    async def rss():
        if not qm.can_fetch("rss"):
            qm.log_skip("rss")
            from ingestion.result import Batch
            return Batch(status="rate_limited")
        qm.record_request("rss")
        return await fetch_rss_events(max_per_feed=max(1, max_per_source // 5))

    # Independent deadlines keep provider backoff from blocking other feeds.
    gdelt, feeds, news = await asyncio.gather(
        bounded("GDELT", fetch_gdelt_events(max_events=max_per_source)),
        bounded("RSS", rss()),
        bounded("NewsAPI/GNews", fetch_news_api_events(max_total=max_per_source)),
    )
    normalized = [{
        "event_id": raw.event_id, "text": raw.text, "source": "gdelt",
        "source_url": raw.source_url, "publisher": raw.publisher,
        "image_url": raw.image_url, "published_at": raw.published_at,
        "lat": raw.lat, "lon": raw.lon, "country_code": raw.country_code,
    } for raw in gdelt]
    for event in [*normalized, *feeds, *news]:
        identity = event.get("source_url") or event.get("event_id")
        if not identity:
            continue
        url_hash = hashlib.sha256(identity.encode()).hexdigest()[:16]
        if url_hash in seen_hashes:
            metrics.inc("dedup_cache_hits")
            continue
        seen_hashes.add(url_hash)
        metrics.inc("dedup_cache_misses")
        results.append(event)

    # Log9: Per-source breakdown
    source_counts = {}
    for r in results:
        src = r.get("source", "unknown")
        source_counts[src] = source_counts.get(src, 0) + 1

    logger.info(
        "Multi-source fetch: %d total events %s | Quotas: %s",
        len(results), source_counts, qm.status_summary(),
    )
    return results


# ---------------------------------------------------------------------------
# Enrichment Pipeline (extends _enrich_event from worker.py)
# ---------------------------------------------------------------------------

def _enrich_event_realtime(ev_dict: dict) -> Optional[EnrichedEvent]:
    """
    Synchronous enrichment with verification + zone tagging.
    Runs in thread pool via asyncio.to_thread().

    Steps:
      1. Verify source credibility
      2. Run ML inference (classify + NER + intensity)
      3. Resolve coordinates
      4. Match to geo zones
      5. Build EnrichedEvent with full metadata
    """
    event_id = ev_dict.get("event_id", str(uuid.uuid4()))
    text = ev_dict.get("text", "")

    if not text or len(text) < 20:
        return None

    # Step 0 (Log8): Pre-ML relevance filter — reject celebrity/sports/entertainment
    if not is_geopolitically_relevant(text):
        logger.debug("[%s] Rejected: not geopolitically relevant.", event_id)
        return None

    # Step 1: Source verification
    verification = verify_source(
        source_url=ev_dict.get("source_url", ""),
        publisher=ev_dict.get("publisher", ""),
        image_url=ev_dict.get("image_url"),
        published_at=ev_dict.get("published_at"),
    )

    # Step 2: ML inference
    ml_annotation = run_ml_inference(event_id=event_id, text=text,
                                     source_url=ev_dict.get("source_url"), publisher=ev_dict.get("publisher"))

    # Step 2b (Log8): Post-ML relevance check — reject high-confidence "safe" articles
    if ml_annotation.label == "safe" or not is_ml_relevant(ml_annotation.label, ml_annotation.label_confidence):
        logger.debug("[%s] Rejected: ML classified as safe (conf=%.2f).", event_id, ml_annotation.label_confidence)
        return None

    # Step 3: Resolve coordinates (Log7: pass raw_text for semantic geo tagging)
    coords = resolve_coordinates(
        location_names=ml_annotation.location_names,
        feed_lat=ev_dict.get("lat"),
        feed_lon=ev_dict.get("lon"),
        raw_text=text,
    )
    if coords is None:
        logger.debug("No coordinates for event %s — skipping.", event_id)
        return None

    lon, lat = coords

    # Step 4: Match to geo zones
    matched_zones = match_event_to_zones(lat, lon)

    # Step 5: Build EnrichedEvent
    return EnrichedEvent(
        event_id=event_id,
        source=ev_dict.get("source", "unknown"),
        raw_text=text,
        published_at=ev_dict.get("published_at", datetime.now(timezone.utc)),
        location=GeoPoint(coordinates=[lon, lat]),
        country_code=ev_dict.get("country_code"),
        ml=ml_annotation,
        ingested_at=datetime.now(timezone.utc),
        schema_version="6",
        # Log5 extensions stored in the ML annotation + mongo doc
    )


# ---------------------------------------------------------------------------
# Single Ingestion Cycle
# ---------------------------------------------------------------------------

async def _audit_inserts(collection, inserted, documents):
    """Verify only newly inserted annotations. Never export identifiers or full documents."""
    import json
    from pathlib import Path
    expected = {key: documents[key]["ml"] for key in inserted}
    matches = 0
    if expected:
        cursor = collection.find({"_id": {"$in": list(expected)}},
                                 {"ml.label": 1, "ml.classification_method": 1})
        async for stored in cursor:
            actual = stored.get("ml", {})
            prior = expected[stored["_id"]]
            matches += (prior["classification_method"] == actual.get("classification_method") == "heuristic"
                        and actual.get("label") == prior["label"])
    print(f"Readback inserted={len(expected)} unchanged={matches}")
    if os.getenv("SHADOW_REQUEST") == "shadow" and matches == len(expected):
        with (Path(os.environ["SHADOW_DIR"])/"samples").open("x", encoding="utf8") as output:
            for doc in list(documents.values())[:100]:
                print(json.dumps([doc["raw_text"], doc["ml"]["label"]]), file=output)


async def ingest_cycle(mongo_collection) -> dict:
    """
    Run one full ingestion cycle across all sources.

    Log11: Batch processing pipeline:
      1. Fetch all sources (quota-aware — Log15)
      2. Verify sources
      3. Pre-filter (cheap regex) — reject irrelevant before ML
      4. Batch ML inference (one forward pass)
      5. Post-filter (reject safe)
      6. Geocode + zone tag
      7. Upsert to MongoDB

    Returns stats dict.
    """
    import time as _time
    t0 = _time.time()
    stats = {"fetched": 0, "enriched": 0, "written": 0, "skipped": 0, "errors": 0}

    # ── Step 1: Fetch from all sources ─────────────────────────────────
    from ingestion.quota_manager import shared_budget
    with shared_budget(mongo_collection.database):
        failures = []
        stats["sources"] = {}
        raw_events = await _fetch_all_sources(failures=failures, outcomes=stats["sources"])
        stats["errors"] += len(failures)
        stats["source_errors"] = len(failures)
    raw_events = [ev for ev in raw_events if _is_valid_raw_event(ev)]
    stats["fetched"] = len(raw_events)
    for ev in raw_events:
        src = ev.get("source", "unknown")
        stats[f"source_{src}"] = stats.get(f"source_{src}", 0) + 1

    # ── Step 2: Verify all sources ─────────────────────────────────────
    verified_events = batch_verify(raw_events)

    # ── Step 3: Pre-filter (cheap regex, no ML) ────────────────────────
    relevant_events = []
    for ev in verified_events:
        text = ev.get("text", "")
        if not text or len(text) < 20:
            stats["skipped"] += 1
            continue
        if not is_geopolitically_relevant(text):
            stats["skipped"] += 1
            continue
        relevant_events.append(ev)

    logger.info(
        "Pre-filter: %d → %d relevant (rejected %d)",
        len(verified_events), len(relevant_events), stats["skipped"],
    )

    if not relevant_events:
        logger.info("No relevant events to process.")
        return stats

    # ── Step 4: Batch ML inference (one transformer forward pass) ──────
    ml_items = [
        (ev.get("event_id", str(uuid.uuid4())), ev.get("text", ""))
        for ev in relevant_events
    ]
    t_ml = _time.time()
    sources = [(ev.get("source_url"), ev.get("publisher")) for ev in relevant_events]
    ml_results = await asyncio.to_thread(run_ml_inference_batch, ml_items, sources)
    from collections import Counter
    stats["prediction_counts"] = dict(Counter(r.label for r in ml_results))
    stats["method_counts"] = dict(Counter(r.classification_method for r in ml_results))
    ml_elapsed = _time.time() - t_ml
    metrics.inc("ml_batch_calls")
    metrics.inc("ml_events_classified", len(ml_items))
    metrics.record_timing("ml_batch_seconds", ml_elapsed)

    # ── Step 5-6: Post-filter + geocode → build docs ──────────────────
    enriched_docs: list[dict] = []

    for ev_dict, ml_annotation in zip(relevant_events, ml_results):
        try:
            event_id = ev_dict.get("event_id", str(uuid.uuid4()))
            text = ev_dict.get("text", "")

            # Post-ML relevance check
            if ml_annotation.label == "safe" or not is_ml_relevant(ml_annotation.label, ml_annotation.label_confidence):
                stats["skipped"] += 1
                continue

            # Geocode
            coords = await asyncio.to_thread(resolve_coordinates,
                location_names=ml_annotation.location_names,
                feed_lat=ev_dict.get("lat"),
                feed_lon=ev_dict.get("lon"),
                raw_text=text,
            )
            if coords is None:
                stats["skipped"] += 1
                continue

            lon, lat = coords

            # Build EnrichedEvent
            enriched = EnrichedEvent(
                event_id=event_id,
                source=ev_dict.get("source", "unknown"),
                raw_text=text,
                published_at=ev_dict.get("published_at", datetime.now(timezone.utc)),
                location=GeoPoint(coordinates=[lon, lat]),
                country_code=ev_dict.get("country_code"),
                ml=ml_annotation,
                ingested_at=datetime.now(timezone.utc),
                schema_version="6",
            )

            stats["enriched"] += 1

            # Build mongo document
            doc = to_mongo_doc(enriched)
            doc["verification"] = ev_dict.get("verification", {})
            doc["source_url"] = ev_dict.get("source_url", "")
            doc["publisher"] = ev_dict.get("publisher", "")
            doc["image_url"] = ev_dict.get("image_url")

            # Zone tags
            if enriched.location and enriched.location.coordinates:
                lon, lat = enriched.location.coordinates
                doc["zones"] = match_event_to_zones(lat, lon)

            enriched_docs.append(doc)

        except Exception as exc:
            logger.warning("Failed to process event %s: %s", ev_dict.get("event_id"), exc)
            stats["errors"] += 1

    # ── Step 7: Log12 — Canonical incident clustering ─────────────────
    pre_cluster = len(enriched_docs)
    if pre_cluster > 1:
        enriched_docs = cluster_incidents(enriched_docs)
    post_cluster = len(enriched_docs)
    stats["clustered_from"] = pre_cluster
    stats["clustered_to"] = post_cluster
    metrics.log_clustering_stats(pre_cluster, post_cluster)

    # ── Step 8: Write to MongoDB ──────────────────────────────────────
    from pymongo import UpdateOne
    inserted = []
    unique = {doc["_id"]: doc for doc in enriched_docs}
    docs = list(unique.values())
    for offset in range(0, len(docs), 100):
        batch = docs[offset:offset + 100]
        try:
            result = await mongo_collection.bulk_write([
                UpdateOne({"_id": doc["_id"]}, {"$setOnInsert": doc}, upsert=True)
                for doc in batch
            ], ordered=False)
            stats["written"] += result.upserted_count
            if os.getenv("SHADOW_DIR"):
                inserted.extend(result.upserted_ids.values())
            stats["skipped"] += len(batch) - result.upserted_count
        except Exception:
            logger.warning("Batch failed; retrying idempotent upserts")
            for doc in batch:
                try:
                    await safe_mongo_write(mongo_collection, doc)
                    stats["written"] += 1
                except Exception:
                    stats["errors"] += 1

    if os.getenv("SHADOW_DIR"):
        try:
            await asyncio.wait_for(_audit_inserts(mongo_collection, inserted, unique), timeout=5)
        except Exception:
            print("Readback unavailable, ingestion preserved")
    elapsed = _time.time() - t0
    metrics.record_timing("ingestion_cycle_seconds", elapsed)
    metrics.log_cycle_stats(stats)

    # Log15: Log quota state after cycle
    try:
        from ingestion.quota_manager import get_quota_manager
        qm = get_quota_manager()
        quota_summary = qm.status_summary()
    except Exception:
        quota_summary = "unavailable"

    logger.info(
        "Ingestion cycle complete: fetched=%d enriched=%d clustered=%d→%d "
        "written=%d skipped=%d errors=%d (%.1fs) | Quotas: %s",
        stats["fetched"], stats["enriched"], pre_cluster, post_cluster,
        stats["written"], stats["skipped"], stats["errors"], elapsed,
        quota_summary,
    )
    return stats


# ---------------------------------------------------------------------------
# Continuous Worker Loop
# ---------------------------------------------------------------------------

async def run_continuous(
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
    run_once: bool = False,
) -> None:
    """
    Run the ingestion worker continuously.

    Args:
        interval_seconds: Seconds between fetch cycles (default 180 = 3 min)
        run_once:         If True, run one cycle and exit (for testing)
    """
    import time
    start_time = time.time()

    from motor.motor_asyncio import AsyncIOMotorClient
    from config.settings import redact_secret, validate_environment
    from ml.ner import validate_spacy_model

    from ml.artifacts_io import status
    logger.info("ML runtime: %s", status())
    # Centralized Startup Validation
    logger.info("=== Centralized Startup Validation Starting ===")
    
    # 1. Environment Validation (includes MongoDB URI check)
    validate_environment()
    logger.info("✓ Environment validation passed.")

    # 2. spaCy Model Availability Validation
    if not validate_spacy_model():
        metrics.inc("error_spacy_load")
        raise RuntimeError(
            "CRITICAL startup failure: spaCy model 'en_core_web_sm' is unavailable. "
            "Please ensure it is installed correctly via requirements.txt."
        )
    logger.info("✓ spaCy model availability validated.")

    # Initialize client
    client = AsyncIOMotorClient(MONGO_URI)
    collection = client[MONGO_DB][MONGO_COLLECTION]

    # 3. MongoDB Connectivity Test (with exponential backoff)
    await test_mongodb_connection(client)

    # Ensure indexes exist
    await _ensure_indexes(collection)

    # Initialize quota manager at startup
    from ingestion.quota_manager import get_quota_manager
    qm = get_quota_manager()

    logger.info("=== Centralized Startup Validation Complete — Worker Running Successfully ===")
    logger.info(
        "Real-time ingestion worker started (interval=%ds, mongo=%s/%s) | Quotas: %s",
        interval_seconds, redact_secret(MONGO_URI), MONGO_DB,
        qm.status_summary(),
    )

    cycle_count = 0
    while not _shutdown_event.is_set():
        cycle_count += 1
        mem_mb = _get_memory_mb()
        
        # Worker heartbeat log
        logger.info("=== [HEARTBEAT] Ingestion cycle #%d starting === (Memory: %.1fMB)", cycle_count, mem_mb)

        try:
            stats = await ingest_cycle(collection)

            # Log16: Memory monitoring after each cycle
            mem_after = _memory_cleanup()
            stats["memory_mb"] = round(mem_after, 1)

            logger.info(
                "Cycle #%d stats: %s",
                cycle_count, stats,
            )
        except Exception as exc:
            logger.exception("Cycle #%d failed: %s", cycle_count, exc)
            # Force cleanup after errors to prevent leak accumulation
            _memory_cleanup(force=True)
            stats = {"fetched": 0, "enriched": 0, "written": 0, "skipped": 0, "errors": 1}

        if run_once:
            await asyncio.to_thread(shadow.drain)
        try:
            await asyncio.wait_for(collection.database.worker_status.update_one(
                {"_id": collection.name},
                {"$set": {"completed": datetime.now(timezone.utc), "interval": interval_seconds,
                          "sources": stats.get("sources", {}),
                          "ml": {**status(), "portfolio": portfolio.status(), "prediction_counts": stats.get("prediction_counts", {}),
                                 "method_counts": stats.get("method_counts", {})},
                          **{"lastSuccess."+name: datetime.now(timezone.utc)
                             for name, state in stats.get("sources", {}).items() if state=="ok"},
                          **({"lastWrite": datetime.now(timezone.utc)} if stats.get("written") else {}),
                          **{k: stats.get(k, 0) for k in ("fetched", "written", "errors")}}},
                upsert=True), timeout=4)
        except Exception:
            logger.warning("Worker heartbeat unavailable")

        if run_once:
            duration_seconds = time.time() - start_time
            # Print standard cycle complete summary required for GitHub Actions and logging
            print("\nCycle complete:")
            print(f"source_errors={stats.get('source_errors', 0)}")
            print(f"fetched={stats.get('fetched', 0)}")
            print(f"enriched={stats.get('enriched', 0)}")
            print(f"clustered={stats.get('clustered_to', 0)}")
            print(f"written={stats.get('written', 0)}")
            print(f"errors={stats.get('errors', 0)}")
            print(f"duration={duration_seconds:.2f}s")
            sys.stdout.flush()
            break

        # Wait for next cycle (interruptible)
        try:
            await asyncio.wait_for(
                _shutdown_event.wait(),
                timeout=interval_seconds,
            )
        except asyncio.TimeoutError:
            pass  # Normal — timeout means it's time for next cycle

    client.close()
    logger.info("Real-time ingestion worker stopped after %d cycles.", cycle_count)


async def _ensure_indexes(collection) -> None:
    """Create required indexes if they don't exist."""
    try:
        await collection.create_index([("location", "2dsphere")])

        # Log10: TTL index on ingested_at — auto-expire events after 72h
        await collection.create_index([("published_at", 1)])
        from config.settings import TTL_EXPIRY_SECONDS
        await collection.create_index(
            [("ingested_at", 1)], expireAfterSeconds=TTL_EXPIRY_SECONDS, name="ttl_ingested_72h"
        )
        await collection.create_index([("ml.label", 1), ("ml.intensity_score", -1)])
        await collection.create_index([("source", 1)])
        await collection.create_index([("canonical_event_id", 1)])
        await collection.create_index([("corroboration_count", -1)])
        await collection.create_index([("verification.credibility_score", -1)])
        await collection.create_index([("zones", 1)])

        # Log10: source_url for dedup (not unique — some events share URLs)
        await collection.create_index(
            [("source_url", 1)],
            name="idx_source_url",
        )
        logger.info("MongoDB indexes ensured (Log10: TTL + dedup).")
    except Exception as exc:
        raise RuntimeError("Required indexes unavailable") from exc


# ---------------------------------------------------------------------------
# Signal Handlers + Entry Point
# ---------------------------------------------------------------------------

def _handle_shutdown(sig, frame):
    logger.info("Shutdown signal received (%s). Stopping gracefully...", sig)
    _shutdown_event.set()


if __name__ == "__main__":
    import argparse
    from core.logging_config import configure_logging

    configure_logging()

    parser = argparse.ArgumentParser(description="Geo Risk Engine — Real-Time Ingestion Worker")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_SECONDS,
                        help=f"Seconds between fetch cycles (default: {DEFAULT_INTERVAL_SECONDS})")
    parser.add_argument("--once", action="store_true",
                        help="Run one cycle and exit (for testing)")
    parser.add_argument("--uri", default=MONGO_URI,
                        help="MongoDB URI")
    args = parser.parse_args()

    # Override globals from args
    MONGO_URI = args.uri

    # Register signal handlers
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    asyncio.run(run_continuous(
        interval_seconds=args.interval,
        run_once=args.once,
    ))
    sys.exit(0)
