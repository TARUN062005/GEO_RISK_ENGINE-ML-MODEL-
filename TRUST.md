# Trust review

Baseline at 7cb627c on clean main. 42 Python tests passed. Provider freshness, MongoDB and Docker networking require integration checks.

Commands run across both repositories: npm --prefix server test, npm --prefix client run lint, npm --prefix client run build, .venv/Scripts/python -m pytest -q.

## Verification on fix/trust

| Phase | Finding and outcome |
|---|---|
| 0 | 42 Python tests passed before changes. Local code graph generated and excluded. |
| 1 | Compose no longer publishes MongoDB or Redis. Supply URI-safe MONGO_USER, MONGO_PASSWORD and REDIS_PASSWORD separately. Existing database volumes require provisioning and authentication review. Docker startup unverified. No history rewrite. Broad history scan generated noisy candidates. Focused common key-pattern scan found no matches in Geo. |
| 2 to 4 | Application assessment, shipment persistence and leases live in RouteGuardian. No Geo migration. |
| 5 | Fixed no-match classifier and extracted unchanged rule weights. ml/artifacts/intensity_lr.pkl absent. No training. Batch results distinguish empty, failed and limited requests. Partial coverage of individual RSS feeds and combined NewsAPI/GNews. Worker stores fetch success timestamps, not a separate per-source committed-write timestamp. Seed exclusion tests pass. |
| 6 | Long empty fixture from (0,0) to (0,90) reduced from 101 find calls to 9. Up to 12 spherical predicates per batch with three concurrent cursors. Deduplication and intensity ordering precede final cap. Existing event and no-evidence fixtures pass. Live Mongo query plans, dense-route memory use and severity distributions unverified. The worker already reserved shared Mongo quotas for some providers. Full cross-provider cooldown coverage remains open. |
| 6 dependencies | Reference Windows Python 3.11 lock and tested version constraints added. Clean Docker resolution unverified. pip-audit flagged anyio, certifi, dnspython, filelock, fsspec, geopy, idna, pydantic-settings, pymongo, starlette, transformers and urllib3. CPU torch was not auditable by the configured index. No broad upgrades applied. |
| 7 | Worker status is passed to the RouteGuardian feed. Live degradation and recovery across every provider unverified. |
| 8 | Extracted validation and common v5 bands. API.md describes the legacy geometry contract. No endpoint migration. |
| 9 | 48 tests passed, pip check passed. Local MCP health and readiness passed. Vijayawada to Hanuman Junction returned INSUFFICIENT_DATA against isolated data. |

Commands from Geo root

- .venv/Scripts/python -m pytest -q
- .venv/Scripts/python -m pip check
- python -m pip_audit -r constraints.txt --no-deps --disable-pip --progress-spinner off
- git log --all -p and detect-secrets scan_line over added lines under 4096 bytes. Results are heuristic only.
- git show --stat for the per-phase file inventory. RouteGuardian TRUST.md records integration boundaries.
