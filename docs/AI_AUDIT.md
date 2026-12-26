# Experimental AI headline review

On 2026-12-26 GPT-6 annotated 7,000 headline-only records in 140 batches of 50. Each decision includes the item, queue hash, date, model, review_source=ai, status=ai_reviewed, relevance, categories, modes, effect, incident_status and uncertain flag. The annotation input omitted suggestions, sources and predictions. Publisher names embedded in titles can still be visible. The shorthand recorder decodes explicit choices and does no text classification. Of all decisions, 1,155 have uncertainty and 456 have both category and relevance unknown. No intensity judgments were made. Neither reviewer slot was used.

## Agreement with AI labels

The 600-item uniform audit used seed 854078 and sampling weight 32689/600 per item. It had 541 known category sets, 59 unknown and 105 records with at least one uncertain decision. Among the 541 known sets, 484 were safe. Compare each nonempty machine vote with the entire category set. Abstentions are unknown. Disjoint means no category in common.

| Source | Comparable | Exact-set disagreements | Disjoint | Abstained |
|---|---:|---:|---:|---:|
| CAMEO | 74 | 64 (86.49%) | 63 | 467 |
| GKG | 132 | 116 (87.88%) | 101 | 409 |
| Heuristic | 51 | 32 (62.75%) | 28 | 490 |
| Keyword | 5 | 1 (20.00%) | 1 | 536 |

The keyword denominator is too small to rank the sources. Machine suggestions can concern article context absent from the headline. A disagreement does not determine which side is correct.

An independent cross-encoder/nli-MiniLM2-L6-H768 model at revision b95119ce93d3e065de6214e38cd4a97b0f2f2c6d scored 12 hypotheses for each audit headline. Its top category appeared in the AI set for 273/541 (50.46%), including 241/484 safe and 32/57 non-safe. Always choosing safe would match 484/541 (89.46%). This is a forced-choice category check only. No independent assessment of freight relevance, mode, effect or incident status was obtained. No predictions were substituted for labels.

## Frozen comparison data

The [original time split](BLIND_AUDIT.md) is unchanged. After excluding all 600 audit groups, seed 854079 selected 3,000 training groups, 600 development, 600 calibration and 2,000 test. A separate uniform training top-up selected 200 additional groups from those with piracy, shipping, cyber, sanctions or airspace suggestions. This enriches suggestions only. The original random training draw contained 114 such groups. The combined design weights are population divided by selected count within each stratum, conditional on realized counts. The base weights and combined weights are in sampling.jsonl.

The exporter regenerated the sample and checked event IDs, title text, hashes, original weights, batch lengths and provenance. It kept the first normalized title key in audit, train, top-up, development, calibration, test order. It ignores case, punctuation and common spaced publisher separators after at least five words. This excluded 42, 10, 4, 1 and 42 records respectively after audit. Distinct events with similar titles can be lost and paraphrases can remain. The weights describe the original draws before these exclusions.

| Positive category or field | Train incl. top-up | Dev | Calibration | Test |
|---|---:|---:|---:|---:|
| Records | 3148 | 596 | 599 | 1958 |
| Conflict | 90 | 11 | 8 | 33 |
| Protest | 26 | 3 | 1 | 11 |
| Sanctions | 30 | 3 | 1 | 16 |
| Disaster | 54 | 5 | 8 | 85 |
| Terrorism | 0 | 0 | 1 | 1 |
| Safe | 2563 | 514 | 521 | 1625 |
| Military | 24 | 8 | 2 | 16 |
| Shipping | 13 | 1 | 0 | 1 |
| Piracy | 1 | 0 | 0 | 0 |
| Cyber | 9 | 0 | 2 | 7 |
| Airspace | 11 | 0 | 0 | 8 |
| Diplomacy | 119 | 13 | 14 | 49 |
| Unknown category | 248 | 41 | 43 | 120 |
| Freight relevance yes | 102 | 7 | 10 | 50 |
| Freight relevance unknown | 472 | 75 | 66 | 277 |

Counts are unweighted and multiple categories can apply. Known fields on partially uncertain items are retained. Missing categories and relevance are masked separately. Five categories lack examples in at least one required partition. Even some supported classes have only one positive calibration example. A full 12-class comparison is unavailable.

## Local files and run boundary

- data/review_queue/frozen-v1/ai/ contains the original decisions, coverage.json and second.json. Keep the ignored directory with the frozen snapshot and sampling.jsonl. The sampled queues and batch files are exclusive-create. Do not resample.
- python -m scripts.audit_agreement recalculates source comparisons. The optional --second runs the independent category check.
- python -m scripts.ai_export validates the records and builds data/candidate-ai/experimental-ai.zip. Only the four filtered splits and their experimental manifest are included. The manifest SHA-256 is b691d154fcf37e27716cebb80164c990c76531a213c81a9869e6d7e44a830003.
- [Kaggle notebook](../notebooks/experimental_ai.ipynb) contains the GPU comparison. No data was uploaded. Check reuse rights before sharing data. Keep the notebook and dataset private. The final test guard is local to one working directory. Preserve the lock, marker and results after execution.

Local PyTorch was CPU-only. The notebook input validation ran on real train, development and calibration splits. A synthetic TF-IDF smoke check exercised fitting, calibration and reporting. No candidate was trained on the reviewed data. No candidate test predictions, full model scores, shadow inference or release were produced. The test split was read for annotation, integrity checks and counts. The archives may overlap earlier experiments. Production corpus requirements, thresholds and model card remain unchanged.
