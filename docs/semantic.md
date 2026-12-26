# Transformer benchmark

The candidate replaces sparse text features with frozen, normalized [MiniLM sentence embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and a class-balanced logistic head. Only the head is fitted. The experiment is isolated from worker dependencies and cannot publish a release.

## Evaluation design

- The reference and first transformer use the least frequent suggested class, with frequencies frozen on the original pool. The semantic variant ranks ambiguous suggestions by similarity to class descriptions.
- A separate [NLI cross-encoder](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) scores piracy and airspace hypotheses. Entailment of at least 0.5 gives that category priority. Otherwise the classifier uses another suggestion when available and downweights rare-only cases to 0.2. These are machine judgments. A low score does not disprove an incident.
- The maritime variant adds first-45-word excerpts from historical hijackings and boardings explicitly mentioning pirates, weighted at 0.5. Source: [Benden, Feng, Howell & Dalla Riva (2021), Crime at Sea](https://github.com/newzealandpaul/Maritime-Pirate-Attacks), [published article](https://doi.org/10.5334/johd.39), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Report language differs from news headlines. No external reports enter the evaluation set.
- The July 8 batch was reserved before fitting. Matching normalized titles and URLs stripped of queries and fragments are excluded. Paraphrases may remain. This is a separate batch, not a prospective time split. Its reference categories are machine suggestions, so a semantic correction can count as an error. This batch is now spent for future model selection.
- The benchmark evaluates classification only. The independent production requirements for corpus provenance, intensity and regression checks still apply.

## Historical reproduction at commit 8540b78

Use the original and four transfer batches described in the [README](../README.md). Install the optional dependencies in an isolated environment. Only model files and public datasets are downloaded. Inference runs locally.

```powershell
python -m pip install -r requirements-semantic.txt
foreach ($stamp in '20260404120000','20260217150000','20261111140000') {
  python -m scripts.collect_review_batch $stamp --count 6 --out "data/review_queue/extra$stamp.jsonl"
}
python -m scripts.collect_review_batch 20260708160000 --count 6 --out data/review_queue/blind-july.jsonl
python -m ml.train.semantic
```

Compare input hashes and sample counts in `data/candidate-automated/semantic.json` with the [recorded benchmark](semantic-results.json). Missing archives or changed upstream inputs can produce different results. Keep the local embedding cache private.
