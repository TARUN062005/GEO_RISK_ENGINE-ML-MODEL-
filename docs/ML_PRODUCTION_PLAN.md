# Mode B ? production readiness

- [x] Branch ml/production from b250d75. Python baseline via python -m pytest -q passed 219 tests.
- [x] Replay both development scores and audit splits.
- [x] Train CPU comparator.
- [ ] Qualify serving. Blocked on release evidence.
- [ ] Freeze an independent event/time-separated exam. Open once only after candidate lock.
- [ ] Pass CI, off deployment, 24h shadow, activation, rollback drill and another 24h observation.

## Frozen contract before experiments

AI-generated labels, not human-verified. No human certification. Require 1,500 reviewed records and 50 per class, plus 50 new final positives per class. Score 12 one-vs-rest F1s equally, including zero for absent classes. Require macro F1 >= .70, every recall >= .40 and mean per-class squared probability error strictly below constant calibration prevalence on identical labelled rows. Unknown labels masked. Risk union suppresses safe. Score internal safe predictions offline only. Abstentions count as misses on positives. Never assert safe externally. No macro or per-class F1 regression against keywords or frozen contextual hybrid on the same exam. Fit thresholds only on calibration. Require zero affirmative safety errors, 7/7 cyber and zero military errors on rare controls. No intensity training.

Worker budget under 300s including setup, cold model load and full batch, peak RSS under 2 GiB, p95 under 300ms per item. Keep model out of API. Private storage proposal is owner-controlled local backup plus private versioned remote object storage with pinned digest before CI inference.

## Evidence

Context directory absent. Render Geo 77342fc and RouteGaurdian 4bb178f live, separate worker suspended update_failed. Hourly geo_worker.yml invokes realtime_worker --once. Default shadow ONNX a159ffd9 differs from locked 5b827bf0. Do not substitute it.

## Replay and backup

989 files copied and SHA-256 checked outside Git in ../private-ml-backup-b250d75. Protected exam excluded. Both /health endpoints returned HTTP 200. RouteGuardian /api/health returned 404. Scheduled Actions worker succeeded at a05a431. Both lock inputs and rules verified before edits.
python -m scripts.release_eval reproduced 65.4767% and 88 Shipping FP. Extending disruption filtering to model hits yields 67.3837%, 29 FP and 76/100. Linear hybrid 64.7268%. Development-informed rules are optimistic. Next verify fallback and split integrity.

## Worker and test evidence

python -m scripts.audit_release found no duplicate titles or Dice >.90 between splits, no observed event overlap and no protected title matches. Event IDs missing on 3248 train rows. Cannot certify event independence. The original score was 63.2017%. TF-IDF uses seed 42. python -m scripts.retrain_deberta verified 2647/662 internal fold without training.
python -m scripts.portfolio_parity on 5 dev headlines gave maximum logit delta 3.16e-6. python -m scripts.portfolio_bench measured 20.89s local cold, 9.4 microseconds cached, 100 rows in 22.82s, p50/p95 219.50/288.71ms, 1440.34 MiB peak. Remote artifact transfer and full worker budget unverified.
python -m scripts.portfolio_smoke <RouteGuardian server/services/geoCoverage.js> passed fixture classification through loopback MongoDB, v5 schema and actual JS reader. No production writes. pytest 225 passed before final changes. Next check clean checkout and Actions.

## Phase 6 ? NO-GO

|Blocker|Evidence|Root cause|Fix and pass condition|
|---|---|---|---|
|Development|67.38% < 70%, conflict and shipping below keyword F1|Low precision on ambiguous reports|Collect cross-source negatives and beat both frozen comparators without a class regression|
|Training support|3282 includes 247 unknowns|Purposive data too small|Add 166 positive label assignments across seven classes, at least 50 each|
|Temporal isolation|Training dates through Dec 26, 2026, exam controls include 1996|Archived supplements|New sealed exam after Dec 26 with 50 positives per class and complete event groups|
|Distribution|GOV.UK-heavy supplement excluded|Targeted source bias|Require separate representative calibration and source audit|
|Delivery|Local hash-verified copy only|No approved private remote artifact transfer|Owner-controlled private storage and transfer budget check before deployment|

Rejoining the frozen prefix recovered training event metadata except 99 groups. No observed GDELT ID overlap. Archive dates interleave across partitions. Original corpus gate on human labels remains intact. No new GPU run. No authorization to release an unqualified artifact. The default model remained off. No Render changes.
First Actions run 52127369436 passed checkout, Python 3.11 setup, dependency installation and pytest. No training, image build or deployment. Clean local clone passed 225 tests. Additional mode B checks caught keyword regressions. Next verify final CI and review quarantine counts.

## Closed qualification attempt ? 27 December 2026

Mode B uses AI-generated labels, not human-verified. No release or partial activation. The proposed GOV.UK fit was excluded. Existing human certification thresholds and VERIFIED_RECALL are unchanged. Never infer model quality from zero safe assertions.

|Class|3282 train|3309 comparison train|Cal|Dev|New exam admitted|
|---|---:|---:|---:|---:|---:|
|Conflict|109|109|8|11|0|
|Protest|27|27|1|3|0|
|Sanctions|30|30|1|3|0|
|Disaster|54|54|8|5|0|
|Terrorism|44|44|21|20|0|
|Safe|2572|2572|521|514|0|
|Military|29|29|2|8|0|
|Shipping|18|31|20|21|0|
|Piracy|53|65|20|20|0|
|Cyber|16|16|22|20|0|
|Airspace|20|22|20|20|0|
|Diplomacy|120|120|14|13|0|
|Masked unknown|247|247|43|41|0|

Development used 655 labelled rows including 100 rare controls. Calibration used 656. Five reserve rows remain excluded. Counts are multi-label. 3282 deficiencies total 166 label assignments, falling to 139 on the 3309 comparison pool. GDELT IDs and URL checks cover known fields only. Do not certify the 99 unresolved training groups.

python -m scripts.portfolio_intake collected 658 quarantined leads from six publishers. Five GOV.UK queries failed with network errors or timeouts. python -m scripts.portfolio_labels used two blind hypothesis sets on the same NLI model. 516 double abstentions and 121 disagreements remain unknown. 21 concordant rows contain 17 disaster, four diplomacy and one shipping assignment. No promotions. Only one lead postdates Dec 26 and it remained unknown. Rights and representativeness remain unresolved. Backed up intake and votes privately with SHA-256. No raw material in Git.

CPU review confirmed 7/7 cyber in-sample, 76/100 rare, 0 military false positives and 0 affirmative errors. Unloaded full hybrid ran 100 items in 21.79 s with 216.49/245.42 ms p50/p95 and 1441.44 MiB peak. Under concurrent labelling p95 reached 354.24 ms, over budget. Brier 0.01496 vs 0.03195 constant on development. Model probabilities only. Dev rule changes remain optimistic. No final exam opened.

Clean local clone 230 tests passed on eb5bb41. Actions 52128172609 passed. Fixture smoke exited 0. No Render activation or ML_MODE environment override observed. No deployment timeline started.
Next collect rights-cleared event groups, including protest non-events and routine port operations, in disjoint time windows. Retain a later sealed exam with 50 positives per label. Recheck development gates before any final exam. Only after every gate passes, verify off deployment, inspect 24 hourly shadow runs at T+24h, test active and rollback, then inspect another 24h after restoration. Roll back via ML_MODE=off and worker restart. Never modify historical records for a drill.
