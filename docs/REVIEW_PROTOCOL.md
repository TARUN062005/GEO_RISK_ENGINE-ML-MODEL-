# Headline review protocol

The production classifier uses heuristics. Intensity uses rules while the trained artifact is absent. The separate tweet experiment measures binary disaster detection. It cannot qualify a headline model, even if its scores exceed the future headline thresholds.

## Current blind audit

Use the existing data/review_queue/frozen-v1/blind-600.jsonl and blind.sha256. The random seed was 854078. The queue is training-period only and is not a production corpus. Share only these two files with each reviewer in separate local copies of the same directory structure. Never show source votes, model scores, the other review history or the full event file. Do not use the legacy prompts below for this round.

Each person uses a distinct stable pseudonym and their assigned slot in an isolated workspace. Run from the Geo Engine root. Use one writer per slot.

```powershell
python -m scripts.review --blind A --reviewer analyst-01 --limit 25
python -m scripts.review --blind B --reviewer analyst-02 --limit 25
```

Read the headline alone. Enter five space-separated fields. Use comma-separated values within a list, without spaces. Enter skips without recording. Type q to quit. Rerun to resume. Use unknown for insufficient evidence and never infer a disruption from a place name alone.

1. Labels. Select every directly supported category from the twelve definitions below. Use safe alone for clearly irrelevant material, unknown alone if no category can be inferred. A geopolitical topic can have no freight relevance.
2. Freight relevance. yes for an indicated operational impact, no for clearly unrelated coverage, unknown when uncertain.
3. Modes. road, sea, air or any combination. Use none for irrelevant reports or unknown if unspecified.
4. Primary effect. closure, delay, restriction, damage, other, none or unknown. Use the most direct stated impact. Irrelevant reports require none.
5. Incident status. active, planned, resolved, cancelled or unknown. Do not assume that an old report is still active.

After independent review, the coordinator collects review-A.jsonl and review-B.jsonl in the same frozen folder without overwriting either. Run `python -m scripts.review --agreement`. It reports paired coverage and exact agreement per field, including set equality regardless of order. Inspect unresolved IDs, missing pairs and unknowns. Adjudicate disagreements independently before any training. Keep original decisions intact. A reviewer ID is self-declared and cannot prove reviewer independence. No automatic conversion to verified labels is allowed.

This 600-item audit alone cannot meet the 1,500-example production minimum. The existing gates still apply.

## Legacy single-label review (separate workflow)

Run from the Geo Engine root with its Python environment active.

```powershell
python -m scripts.review --queue data/review_queue/priority.jsonl --reviewer analyst-01 --limit 25
python -m scripts.review --export data/reviewed_corpus.jsonl
python -m ml.train.corpus data/reviewed_corpus.jsonl
```

Choose a stable reviewer identifier. Read the publisher, original report and context before accepting a suggestion. Enter a label followed by 0 or 1, press Enter to skip or type q to quit. Blank input never accepts a guess. Skip ambiguous, inaccessible, duplicate, non-news or untranslated material. Local decisions append to data/review_queue/human.jsonl. Use one reviewer per local history file. Exports create new files and never replace existing snapshots. Supply a fresh filename on subsequent exports.

Use --mongo instead of --queue for direct database review. It selects non-seed events including rare heuristic classes first, then cycles through classes. A decision writes only if the event and text still match and neither reviewed field exists. Export with --mongo --export PATH to include those decisions alongside local reviews before the database TTL expires. Keep raw text and reviewer identities private. Do not commit the local snapshot without rights clearance.

## Choose one primary label

Use the most specific supported event. Classify what happened, independently of the suggested score.

| Label | Include |
| --- | --- |
| conflict | Actual fighting, shelling or armed clashes |
| military | Deployments, exercises or force changes without reported fighting |
| terrorism | Attacks explicitly attributed to terrorism by credible reporting |
| protest | Demonstrations, strikes or civil blockades |
| sanctions | Trade restrictions, embargoes or sanctions enforcement |
| diplomacy | Negotiations, treaties or diplomatic disputes |
| shipping | Port, canal or maritime service interruptions without a more specific cause |
| piracy | Maritime hijacking or robbery |
| cyber | Network compromise, ransomware or digital service attack |
| airspace | Flight restrictions, closures or aviation corridor disruptions |
| disaster | Natural hazards and major accidental disasters |
| safe | Reviewed negative example with no relevant incident. Never use for missing evidence or failed inference |

Intensity 1 requires a documented major disruption, closure, sustained attack, severe damage or equivalent operational impact. Use 0 for a verified negative or clearly limited impact. Skip if uncertain. Safe is always 0. Never infer impact solely from tone.

Every suggested label requires a human decision. Independently re-review at least 15% of assisted decisions, stratified by class, source and severity. Resolve disagreements before exporting. Keep a separate quarterly audit of 50 predictions once there is a deployed model. Group syndicated reports and related incidents before any future train/test split.

## Rebuild the local datasets

```powershell
python -m scripts.collect_review_batch 20261225181500 --count 5 --out data/review_queue/rebuilt.jsonl
python -m scripts.gdelt_weak_labels --events EVENTS.zip --gkg GKG.zip --doc DOC.json --out data/review_queue/joined.jsonl
python -m scripts.validate_disaster_tweets "$env:TEMP/disaster_tweets.csv"
```

The first command downloads five consecutive UTC 15-minute batches from GDELT and creates a separate archive manifest. Change the timestamp to sample different periods. The second accepts either archive independently and can use --fetch-doc for the existing quota-aware client. It joins URLs without removing query parameters, prefers DOC text, and uses the optional PAGE_TITLE from GKG Extras otherwise. Events without text are skipped. Missing metadata is not a safe label. Minimum Goldstein at or below -7 or GKG tone at or below -8 suggests high intensity for review only. These are editorial thresholds, not measured impact. Use multiple time periods, providers and underrepresented classes before training.

The tweet command accepts only the pinned file hash in scripts/validate_disaster_tweets.py. The dataset mirror lists openrail. Original annotation ownership and redistribution terms remain unverified. The external-crisisnlp tag denotes the requested import channel, not verified authorship. The manual ML diagnostics workflow uploads only aggregate metrics. It cannot publish production models.

## Production gate

Require 1,500 distinct human-reviewed headlines, 50 per class across all 12 classes and at least five examples of both intensity targets. Aim for 100 per class. The corpus check rejects duplicate titles, canonical incidents, URLs, seeds, pending rows, tweets and incomplete provenance. A passing corpus check permits model development only. Future production promotion also requires a disjoint holdout with macro-F1 at least 0.70, minimum class recall 0.40 and Brier below prevalence baseline. The existing intensity trainer additionally requires five-fold ROC-AUC above 0.5 and Brier below class variance. No production classifier has been trained or promoted.


## Expanded queue and release checks

The priority queue is a review sample, not a training set. Its review_bucket is a sampling stratum. The global pool combines GDELT codes, themes and headline heuristics. Keyword hints for travel disruptions, piracy and likely unrelated material are weak suggestions. Piracy may refer to copyright, an airport mention may be incidental and even sports articles can describe real incidents. Confirm each article, change incorrect suggestions and skip unclear cases. Supplement rejected examples from global.jsonl. Do not treat a sampling quota as class prevalence.

For a new batch directory, use the same archived UTC windows in the model card and run the following from the project root.

```powershell
python -m scripts.prepare_candidates data/review_queue/batch.jsonl (Get-ChildItem data/review_queue/2026*.jsonl).FullName --out data/review_queue/global.jsonl
python -m scripts.review_sample
python -m scripts.weak_diagnostic
python -m scripts.review --reviewer analyst-01 --limit 25
python -m scripts.review --queue data/review_queue/global.jsonl --reviewer analyst-01 --limit 25
```

After independent review and export, run python -m ml.train.text_trainer. A qualified bundle contains a calibrated classifier, an intensity estimator trained on out-of-fold inputs and a versioned manifest. Both must pass before data/candidate appears. Keep an untouched independent evaluation set for deployment decisions because repeated random holdouts can overlap training rows from previous releases. No candidate is created on missing reviews, validation failure or an unchanged scheduled run.

For a quarterly audit run python -m scripts.audit_sample, independently annotate a copy with reviewed_by and reviewed_label, then run python -m scripts.audit_sample --record PATH. Only aggregate agreement is added to ml/artifacts/audit_history.jsonl. Never train on the audit sample.
