# Geo Risk Engine API

Base URL locally:

```text
http://localhost:8000
```

## Endpoints

### `GET /health`

Liveness check. Returns `ok` when the API process is running.

### `GET /ready`

Readiness check. Verifies MongoDB connectivity and startup index setup.

### `GET /metrics`

Returns lightweight JSON metrics:

- ingestion counters
- source counts
- ML batch counts
- cache hit/miss counts
- clustering reduction
- API latency

### `POST /analyze`

Production route-analysis endpoint.

Request:

```json
{
  "origin": "Mumbai, India",
  "destination": "Dubai, UAE",
  "radius_km": 50,
  "min_confidence": 0.5
}
```

Response includes:

- AIR / SEA / ROAD risk
- zones crossed
- evidence
- source URLs
- timestamps
- corroboration count
- credibility
- canonical incident grouping

Legacy routes are available under `/api/legacy/*`.

## Security Behavior

- Request bodies are size-limited by `MAX_REQUEST_BYTES`.
- Analysis calls are timeout-protected by `API_TIMEOUT_SECONDS`.
- Internal exceptions return safe error messages without stack traces.
- Every response includes `x-request-id`.

## RouteGuardian integration contract

POST /api/legacy/analyze/v5/single accepts origin, destination and one mode (road, sea or air).
Optional geometry contains 2 through 5000 pairs in GeoJSON longitude, latitude order.
Read modes[mode].geometry_method before attributing evidence to the supplied path.
The rule index risk_score and safety_score use 0 to 1, or null for INSUFFICIENT_DATA.
RouteGuardian converts those values to 0 to 100 once. The multi-mode endpoint
/api/legacy/analyze/v5 evaluates candidates separately. Do not substitute /api/v1/analyze
without testing geometry and response parity.
