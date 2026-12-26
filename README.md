# Geopolitical Route Risk Engine

RouteGuardian uses this Python service to find reported disruptions near a proposed freight route. An ingestion worker enriches news once. The API reads stored evidence and computes a route assessment without running a text model on every request.

**Release status** — Experimental classifiers have not passed the production gate. The worker defaults to keyword classification and rule-based intensity. The route index is a separate policy calculation. It is not a probability of loss.

## Architecture

```text
GDELT DOC · RSS · NewsAPI · GNews
                │
                ▼
Ingestion worker → validation, credibility and relevance checks
                → classification, location extraction, intensity
                → geocoding and incident grouping
                │
                ▼
MongoDB  geo_events + worker_status
                │
                ▼
FastAPI → corridor matching → event and zone scoring → RouteGuardian / Routy
```

| Component | Responsibility |
| --- | --- |
| [Worker](ingestion/realtime_worker.py) | Scheduled ingestion, enrichment, deduplication and cycle telemetry |
| [Inference](ml/inference/pipeline.py) | Text classification, spaCy location extraction with regex fallback and intensity scoring |
| [Storage](storage/schema.py) | Event schema, review fields and per-event model provenance |
| [Orchestrator](core/orchestrator.py) | Match events to geometry, aggregate evidence and calculate the versioned index |
| [API](app/main.py) | Analysis, recent incidents, worker status, health and metrics |

A missing or incompatible artifact triggers a logged fallback. Failed inference returns an unclassified event. No reports can also mean stale or missing coverage. Inspect evidence and worker freshness before interpreting a score.

## Transformer evaluation

The [offline comparison](docs/semantic.md) used 18,880 training headlines and 2,674 separate July headlines across 12 classes. All four candidates failed the release gate. Scores measure agreement with machine suggestions.

| Candidate | Macro-F1 | Brier (lower is better) |
| --- | ---: | ---: |
| Calibrated TF-IDF | 54.27% | 0.6576 |
| Frozen MiniLM | 38.48% | 0.7527 |
| MiniLM with semantic relabeling | 41.06% | 0.7550 |
| Semantic MiniLM plus 122 maritime reports | 40.22% | 0.7559 |

Expansion increased weak piracy labels from 62 to 140 and airspace from 91 to 150. Semantic disambiguation changed 2,659 assignments and retained 52 piracy and 115 airspace targets. The independent verifier supported 92 airspace suggestions and zero piracy suggestions. The test set contains only 13 piracy and 14 airspace targets. Treat rare-class recall as preliminary. See [per-class results](docs/semantic-results.json).

## Earlier model evaluation

The automated experiment uses GDELT Events and GKG metadata, news page titles and keyword signals. The target is the least frequent suggested category for each headline. The intensity target uses Goldstein and tone thresholds. These are machine-generated proxies. GDELT metadata can describe article details absent from a headline.

| Text classifier | Original holdout, 1,500 | Separate batches, 4,239 |
| --- | ---: | ---: |
| Calibrated logistic regression | 56.21% | 49.16% |
| Calibrated linear SVM | 59.46% | 50.98% |

Values are macro-F1 against suggested labels across 12 classes. Both models trained on the same 5,996 headlines. The second evaluation excludes matching normalized headlines and URLs. It does not rule out syndicated paraphrases. Class coverage varies considerably, including only 15 airspace and 26 piracy examples in the separate batches. The SVM improved F1 but its multiclass Brier score worsened from 0.6842 to 0.7022 on those batches. Lower Brier is better.

The experimental intensity estimator achieved ROC-AUC 0.607 and Brier 0.1266 against a 0.1289 prevalence baseline on the original holdout. Its advantage is small. A separate disaster-tweet benchmark tests the pipeline only.

On a fourth batch of 1,367 held-out headlines, the original model scored 50.93%, the SVM 48.43% and an SVM retrained on 11,735 headlines 51.22%. The expanded fit includes the earlier evaluation sets, so only the fourth batch is independent for that fit. [Aggregate results](docs/transfer-results.json) include per-class metrics.

**Promotion criteria** — At least 0.70 macro-F1, 0.40 recall in every class, Brier below prevalence and no regression against an existing qualified release. Production training additionally checks reviewed-corpus provenance. An automated workflow passing means the evaluation ran successfully. It cannot authorize deployment.

## Local development

Use Python 3.11 and a reachable MongoDB instance. From the repository root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt pytest
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Set MONGO_URI, MONGO_DB and MONGO_COLLECTION in the local environment. NEWSAPI_KEY and GNEWS_KEY enable their respective providers. Keep credentials out of source control. The API does not populate the database by itself. To ingest a single cycle into your configured database, run this separately:

```powershell
python -m ingestion.realtime_worker --once --interval 3600
```

Check [health](http://127.0.0.1:8000/health), [readiness](http://127.0.0.1:8000/ready), [worker status](http://127.0.0.1:8000/worker-status) and [API documentation](http://127.0.0.1:8000/docs). The worker reports model versions and prediction counts through the worker_ml field of /metrics. A mode-level model_version may identify the scoring policy. Check individual events for classifier provenance.

## Reproduce the experiments

Use a clean workspace. These commands download public archives and write local datasets. The batch builder refuses to overwrite an existing queue.

```powershell
python -m scripts.automated_batch
python -m ml.train.automated
foreach ($stamp in '20260514150000','20260819140000','20261226000000','20261021100000') {
  python -m scripts.collect_review_batch $stamp --count 5 --out "data/review_queue/new$stamp.jsonl"
}
$inputs = (Get-ChildItem data/review_queue/new*.jsonl | Where-Object Name -notlike 'new202610*').FullName
python -m scripts.evaluate_transfer $inputs --reserve data/review_queue/new20261021100000.jsonl
```

Inspect local metrics in data/candidate-automated/model_card.json and transfer.json. Only use trusted locally generated model files. The production loader checks the release manifest, artifact hashes, library version and classes. Experimental artifacts stay outside the release directory.

## Operations and data sources

- [Deployment](DEPLOYMENT.md) and [API reference](API.md)
- [Review protocol](docs/REVIEW_PROTOCOL.md), [model card](ml/artifacts/model_card.json) and [architecture log](MODEL_ARCHITECTURE.md)
- [Automated evaluation](.github/workflows/ml_automated.yml) and [ingestion schedule](.github/workflows/geo_worker.yml)
- [GDELT Project](https://www.gdeltproject.org/), [Events codebook](https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf) and [GKG codebook](https://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.1.pdf)

Raw headlines and review files stay local. Publisher rights and source availability vary. Treat the service as decision support and verify material disruptions with the relevant operator.
