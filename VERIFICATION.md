# Evidence and operational requirements

The API lifespan owns the MongoDB client shared with legacy endpoints. The API and worker must use matching MONGO_URI, MONGO_DB and MONGO_COLLECTION. Readiness requires connectivity and compatible indexes. Event expiration uses ingested_at, default 72 hours. An incompatible pre-existing index requires separate operator review. Startup does not drop indexes.

The real-time worker reserves paid API and GDELT calls through the provider_budgets collection in the configured database. Standalone provider diagnostics are outside that budget. Synthetic events are excluded by the repository. GDELT timestamps represent first sighting. Missing timestamps are rejected.

The legacy single-mode v5 geometry field accepts 2 to 5000 GeoJSON coordinate pairs. Supplied geometry bypasses endpoint geocoding. Independent road generation uses OSMNX_MAX_DISTANCE_KM (default 15, maximum 50). Estimated corridors are explicitly marked. Empty event evidence produces no safety score. Scores are heuristic indices and have no demonstrated probability calibration.

The optional trainer uses six features and requires independent binary reviewed_intensity labels. It checks cross-validated ROC AUC and Brier score before saving. No model or measured accuracy is shipped. Use only trusted model artifacts.

Run python -m pytest tests in an isolated environment. Tests cover local contracts and fixture-based behavior. They do not certify deployed providers, database indexes or publication freshness.
