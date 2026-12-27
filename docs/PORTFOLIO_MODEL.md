# Mode B ? Hybrid DeBERTa-v3-small 3282

AI-generated labels, not human-verified. Some supplemental development controls were reviewed by the owner. This is a separate portfolio tier. It confers no human certification. Scores measure agreement on a mixed development set. Targeted sampling distorts prevalence. Rules designed after error inspection make performance optimistic.

## Inference and rollback

ML_MODE defaults to off and preserves the prior classifier. ML_MODE=shadow evaluates synchronously in the ingestion worker, logs differences without text and keeps original outputs. ML_MODE=active requires a reviewed digest in RELEASED, currently empty. Even a correctly hashed local model cannot activate today. Worker-only ML_BUNDLE must name the private model folder and ML_MANIFEST_SHA256 must match portfolio.json. The pinned manifest covers model, tokenizer files and decision parameters. Use a read-only directory. Invalid active configuration falls back to keywords. See worker_ml.portfolio on /metrics after the next heartbeat. SHADOW_ML_ENABLED is the separate legacy observer, off by default.

Set ML_MODE=off and restart the worker to roll back new classifications. Existing stored events keep their history. No retrospective rescore. A label of unclassified means abstention. The API exposes labels, scores, label_source, model_version, artifact_hash and classification_method on portfolio evidence while retaining the primary label. Scores are ML probabilities only. The primary keyword hit may have different confidence. Safe is never emitted by this model. Zero affirmative errors follows from abstention by design. Intensity remains outside this release, with rule fallback and no new intensity targets.

## Private reproduction

Use Python 3.12 and requirements-portfolio.txt in a separate worker environment alongside project requirements. No weights or raw headlines in Git. Private input paths are under data/candidate-ai-staging. Restore from the verified local backup. All commands run from the repository root.

1. Run python -m scripts.audit_release and python -m scripts.release_eval for inventory, cached replay, calibration-only logistic fitting and the linear baseline. Cached logits are ordered calibration, dev, cyber controls. Never silently reorder them.
2. python -m scripts.retrain_deberta checks the 3309 experimental training manifest and internal fold. Its optional --train is for a private GPU experiment only. It does not recreate the 3282 notebook checkpoint. See notebooks/experimental_ai.ipynb for the original training recipe. Future hypothesis is that independently sourced shipping hard negatives reduce maritime false positives. Require cleared data and a new exam before spending GPU time. Limit four runs.
3. python -m scripts.portfolio_parity verifies the original FP32 export. For new checkpoint directories pass --checkpoint PATH --export once. Recalibrate each new export separately. Never reuse the 3282 lock for another model.
4. python -m scripts.portfolio_bench creates a local shadow manifest for the locked checkpoint only. It benchmarks a 100-item batch. No remote distribution configured.
5. python -m scripts.portfolio_intake collects unapproved metadata locally. python -m scripts.portfolio_labels runs two phrasings of the category definitions in that script using a separate NLI model offline. Same checkpoint on both passes. Disagreements and weak signals remain unknown. Do not promote without rights clearance, temporal and event-level isolation and review of hard negatives. Reserve an entirely new exam after the latest training observation. No data from it may enter fitting or development.

## Development results

|Label|Precision %|Recall %|F1 %|
|---|---:|---:|---:|
|Conflict|55.6|90.9|69.0|
|Protest|21.4|100|35.3|
|Sanctions|66.7|66.7|66.7|
|Disaster|57.1|80|66.7|
|Terrorism|74.1|100|85.1|
|Safe, offline only|97.4|93.6|95.4|
|Military|83.3|62.5|71.4|
|Shipping|35.6|76.2|48.5|
|Piracy|51.9|70|59.6|
|Cyber|81.0|85|82.9|
|Airspace|71.4|50|58.8|
|Diplomacy|69.2|69.2|69.2|
