# Local audit at 8540b78

Local branch ml/blind-audit. No production data access, publication or deployment. Run commands from the Geo Engine root in the virtual environment.

## Phase 1

Baseline `python -m pytest -q --disable-warnings --tb=short` passed 64 tests. Before fixing the rules, `python -m pytest tests/test_policy.py -qs --tb=no` failed 8 and passed 7. Afterward all 15 passed and the full suite passed 79.

| Single event | Before | After |
| --- | ---: | ---: |
| sanction | 0.285767 | 0.285767 |
| sanctions | 0.218830 | 0.285767 |
| port_closure | 0.291773 | 0.381023 |
| airspace | 0.291773 | 0.381023 |
| military | 0.145886 | 0.145886 |
| conflict | 0.505973 | 0.505973 |
| unclassified | 0.145886 | 0.145886 |

These fixtures use the rule score with confidence 0.8, two entities, length 100, one keyword and unit proximity and recency through composite risk and route aggregation. They do not exercise a live route. core/label_policy.py keeps the legacy route multipliers. I assigned provisional severity 0.55 to operational disruptions, 0.70 to piracy and 0.30 to generic shipping, military, cyber and diplomacy. These are policy choices with no empirical calibration.

## Phase 2

`python -m ml.train.labeling` rebuilt 70 local GKG/Events archive pairs. The suite passed 81 tests. Of 77,260 titled observations, 58,347 were first representatives. Suggestion counts were 37,508 zero, 14,027 one and 6,812 two or more. Empty votes stay unknown. Duplicate observations and their votes are retained separately.

Hit rates count representatives with a positive vote divided by 58,347. Multiple sources and labels may hit. These measure coverage only. Heuristic votes include every nonzero category. Keyword hints are independent rules. Tone and Goldstein are intensity signals only.

| Class | CAMEO | GKG | Heuristic | Keyword |
| --- | ---: | ---: | ---: | ---: |
| conflict | 1829 (3.135%) | 6130 (10.506%) | 1385 (2.374%) | 0 (0.000%) |
| protest | 317 (0.543%) | 3117 (5.342%) | 1211 (2.076%) | 0 (0.000%) |
| sanctions | 0 (0.000%) | 720 (1.234%) | 236 (0.404%) | 0 (0.000%) |
| disaster | 0 (0.000%) | 4639 (7.951%) | 453 (0.776%) | 0 (0.000%) |
| terrorism | 0 (0.000%) | 1516 (2.598%) | 427 (0.732%) | 0 (0.000%) |
| safe | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) | 450 (0.771%) |
| military | 143 (0.245%) | 2345 (4.019%) | 610 (1.045%) | 0 (0.000%) |
| shipping | 0 (0.000%) | 0 (0.000%) | 537 (0.920%) | 0 (0.000%) |
| piracy | 0 (0.000%) | 82 (0.141%) | 97 (0.166%) | 36 (0.062%) |
| cyber | 0 (0.000%) | 917 (1.572%) | 91 (0.156%) | 0 (0.000%) |
| airspace | 0 (0.000%) | 0 (0.000%) | 58 (0.099%) | 137 (0.235%) |
| diplomacy | 6453 (11.060%) | 0 (0.000%) | 917 (1.572%) | 0 (0.000%) |
| port_closure | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) |
| border_disruption | 0 (0.000%) | 0 (0.000%) | 2 (0.003%) | 0 (0.000%) |
| infrastructure | 0 (0.000%) | 0 (0.000%) | 26 (0.045%) | 0 (0.000%) |
| instability | 0 (0.000%) | 0 (0.000%) | 4 (0.007%) | 0 (0.000%) |
| maritime | 0 (0.000%) | 0 (0.000%) | 4 (0.007%) | 0 (0.000%) |

8,890 distinct unmapped themes. Top five by headline count:

- TAX_FNCACT (45,580)
- EPU_POLICY (21,733)
- TAX_ETHNICITY (18,630)
- UNGP_FORESTS_RIVERS_OCEANS (18,429)
- CRISISLEX_CRISISLEXREC (18,045)

The complete list, source rates and input hashes are in data/review_queue/frozen-v1/report.json. The frozen events.jsonl SHA-256 is `300a8c8d39fc3ce95c5a6b9f2b6cf65fdb6ff27eb899eb1f3c44d712aea0a0db`. The directory is excluded from Git. Do not regenerate or substitute a different snapshot for candidate comparisons.

Group by transitive matches on event IDs, GDELT IDs, normalized title or URL. Use the earliest observed batch in UTC and only its votes. Event matches are approximate. Paraphrases can escape grouping and generic headlines can overmerge. Archive observation time may differ from publication time.

| Split | First observed | Groups |
| --- | --- | ---: |
| Training | Before September 2026 | 32,689 |
| Development | September to October | 6,570 |
| Calibration | November to December 19 | 12,412 |
| Test | December 20 onward | 6,676 |

The benchmark reuses historical archives. Prior weak experiments may have seen these headlines. Do not claim a completely fresh external test. Reserve a genuinely unseen future sample for final release validation.

All future candidates must use this exact partition, the same eligible IDs and missing-label masks, equal tuning budgets of eight configurations per model, seeds 17, 42 and 73, dev-only early stopping and threshold selection, and per-class sigmoid calibration fitted only on the calibration partition. Freeze the configurations and thresholds before one joint test evaluation. No tuning, calibration, training or test scoring has occurred in this audit.

## Phase 3

`python -m scripts.review --export-blind` created 600 items sampled uniformly without replacement from training groups, including 369 without suggestions. `python -m scripts.review --agreement` returned zero records for both reviewers. No agreement estimate is available. Follow the [protocol](REVIEW_PROTOCOL.md). Stop until human review.
