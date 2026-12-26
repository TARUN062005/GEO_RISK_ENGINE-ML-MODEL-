# Experimental supplement and development pilot

2026-12-26. GPT-6 reviewed 651 more headlines in 16 batches. Each row is marked ai_reviewed with review_source ai. All originals remain local. Reviewers saw headline strings only. Topic searches select candidates without assigning categories. The original blinded audit, random split files and protected test data were left intact.

## Collection

The rare queue sampled matching headlines without replacement from the 51,671 frozen pre-test groups after excluding existing queues and normalized titles. It contains 129 training, 30 development and 103 calibration candidates. Searches covered terror, piracy, hijacking, maritime attacks, airspace, flight disruption, ransomware, cyberattacks and breaches. Sampling was targeted. No population weights can be inferred.

The other three queues used public WordPress posts metadata dated before September 2026. Each request asked for 100 posts and retained publication time, URL and headline. Marine used the search pirates at splash247.com and www.marineinsight.com (199 unique titles). Security used terrorist attack at www.thedefensepost.com (100). Targeted used title search terror at www.premiumtimesng.com and www.thedefensepost.com and narrowed to attack-related titles (90). Publication date is not incident date. Review reuse rights before external upload. No full articles or raw datasets are committed.

## Training only

Run python -m scripts.rare_review on the local frozen queues to replay the pinned selections. The supplementary file is data/candidate-ai-supplement/supplemented-train.jsonl. The script verifies queue hashes and provenance and checks normalized titles against audit, training, development and calibration. It never opens the test partition. Known follow-ups and repeats were omitted by manual selection. Paraphrases and cross-source overlap remain possible. The targeted samples have unit optimization weights and no design weight. Source imbalance can teach publisher style or topic shortcuts.

The original Kaduna abduction headline explicitly attributes the attack to terrorists. The supplement changes its unknown category to terrorism with the prior decision preserved. Freight relevance remains unknown. The Jordan charges case remains uncertain. Criminal charges alone do not establish an incident classification.

101 supplemental examples plus 3,148 original training rows yield 3,249 rows. Terrorism rose from 0 to 38, piracy from 1 to 45. These are headline counts, not confirmed distinct real-world incidents. No human verification or production eligibility is claimed.

## Development agreement with AI labels

The CPU pilot used the notebook TF-IDF path with seed 17, learning rate 0.003, dropout 0, positive weight power 0.5, development early stopping and thresholds, and separate sigmoid calibration. No weights were promoted. The development data was used to tune thresholds, so these results are optimistic.

| Head | Dev positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Conflict | 11 | .500 | .545 | .522 |
| Protest | 3 | .033 | .333 | .061 |
| Sanctions | 3 | 1.000 | .333 | .500 |
| Disaster | 5 | .750 | .600 | .667 |
| Safe | 514 | .962 | .990 | .976 |
| Military | 8 | 1.000 | .125 | .222 |
| Diplomacy | 13 | .727 | .615 | .667 |
| Freight relevance | 7 | .429 | .429 | .429 |

Development macro-F1 agreement across seven supported categories was 0.5163. The relevance head is separate. Terrorism, shipping, piracy, cyber and airspace lack coverage in development or calibration. No 12-class score, generalization estimate or comparison to previous benchmark scores is justified.

The Kaggle notebook now requires the supplemental file and original manifest bundle. Keep the final cell sealed until event overlap review. Independent development and calibration coverage, three-seed GPU comparison, intensity targets and release qualification remain open. Production gates and inference are unchanged.
