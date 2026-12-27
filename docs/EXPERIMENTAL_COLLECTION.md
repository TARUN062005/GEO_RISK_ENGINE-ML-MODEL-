# Targeted evaluation collection

## Military boundary cases

DeBERTa averaged 60.71% military F1 and 66.67% recall on eight development positives. Inspect false alarms and misses separately. These scores alone cannot identify the cause. Collect matched examples from different events and publishers using the same actors and verbs where possible. These are search patterns, never training rows or automatic rules.

| Search for | Decision under REVIEW_PROTOCOL.md |
|---|---|
| Joint naval exercise begins, live-fire drill, simulated air raid, training sortie | Military when exercise is explicit. Simulated fire alone does not establish conflict. |
| Reinforcements arrive, brigade redeploys, carrier dispatched, reservists mobilized, troops withdrawn | Military for concrete force changes without reported fighting. Separate proposals, rumours and denials. |
| Troops exchange fire, drones strike convoy, artillery shells town, soldiers clash during deployment | Conflict for actual fighting. A military actor alone does not justify a second military label. |
| Defence ministers meet, ceasefire negotiations, basing treaty signed, envoy protests drills | Diplomacy. Also military only for an independently stated exercise or force change without fighting. |
| Army rescues flood victims, military veterans rally, defence shares rise, arms purchase debated | Look for disaster, protest or unrelated reporting. Do not infer deployment from an institution name. |
| Missile test vs missile hit, troops on alert vs ordered to deploy, talks about withdrawal vs completed withdrawal | Verify real action, target and timing. Hold ambiguous cases. Separate announced, active and resolved effects. |

Keep military challenge cases separate from the quotas below. Do not tune on these evaluation cases. Report false positives by competing class and support counts alongside recall and F1.

## Distinct positive assignments still needed

Conditional on approval of the 29 isolated AI candidates. Until then the full gap remains 196. No promotions are implied.

Category | Dev | Calibration | Total | Required evidence
---|---:|---:|---:|---
Piracy | 20 | 20 | 40 | Vessel robbery or maritime hijacking with identifiable vessel, location and date. Exclude generic attacks and roundup counts.
Shipping | 19 | 19 | 38 | Port, canal or maritime service interruption without a more specific cause.
Terrorism | 20 | 16 | 36 | Credible explicit terrorism attribution for an attack. Exclude threats, plots and duplicate casualty updates.
Airspace | 16 | 11 | 27 | Actual flight restriction, closure or corridor disruption with affected service.
Cyber | 18 | 8 | 26 | Identifiable network compromise, ransomware or digital service attack. Exclude generic warnings.
Total | 93 | 74 | 167 | Count each event once per category.

## Intake checklist

1. Copy one template line per article to a separate private staging file. Record original publisher, canonical URL without tracking, dates, permitted reuse and evidence for ML and hosting rights. Hold unresolved rights.
2. Assign by first observation UTC in 2026. Dev covers September 1 through October 31. Calibration covers November 1 through December 19. Quarantine earlier incidents with unclear prior coverage.
3. Compare source IDs, canonical URLs, normalized headline hashes and character-trigram Dice similarity above 0.90 against permitted pools and other candidates. Inspect translations, renamed vessels, follow-ups and casualty revisions using date, actor, target and place. Keep one representative per event and group all related coverage in one partition.
4. Check only an authorized precomputed label-free holdout exclusion index. Never open or regenerate it from protected rows here. If unavailable or a match is possible, quarantine pending clearance.
5. Review headline evidence independently of target category. Follow REVIEW_PROTOCOL.md. Keep unknowns unresolved and record AI provenance honestly. Exclude rejected and duplicate rows. Keep all targeted additions in separate challenge pools pending explicit approval, outside prevalence estimates, probability fitting and training.
