# Hybrid 3282 experimental reference

Keep SHADOW_ML_ENABLED=false. The production keyword classifier is unchanged.
The local hybrid-3282-lock.json pins the original DeBERTa checkpoint, keyword
rules and calibration. Its hybrid Macro-F1 was 63.20% on 655 labelled dev rows.

The adjacent hybrid-3282-context-lock.json records the experimental keyword
filter and original lock hash under data/candidate-ai-staging/. It removes
ambiguous military and shipping signals before the keyword and model union.
No ensemble or expanded GOV.UK calibration is selected.

The context filter scored 65.48% Macro-F1 and 71.43% military F1. It retained
76/100 approved rare labels, with zero military hits and zero affirmative
safety assertions on that subset. All seven cyber regression cases matched.
Shipping still had 88 false positives. These rules were developed on this
exam and require fresh validation. The coverage guard abstains when recall
evidence is missing. No checkpoint is certified for deployment.
