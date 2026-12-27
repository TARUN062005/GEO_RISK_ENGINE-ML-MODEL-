# Shadow label resolution on development data

CPU ONNX, one headline per call. Agreement with AI labels uses seven supported categories and excludes unknown rows. No threshold changes. Each score is sigmoid(a times logit plus b). The raw decision includes scores equal to threshold. A removes safe when any risk fires. B also replaces empty predictions with safe. Neither changes risk decisions.

Demo columns show calibrated probabilities for the naval exercise, terminal flooding and vessel boarding respectively. Dev hits and joint counts include all 596 rows. Joint counts can overlap across risks.

## SetFit (seed 42)

Category | a | b | Threshold | Exercise | Flood | Boarding | Dev hits | With safe
---|---:|---:|---:|---:|---:|---:|---:|---:
conflict | 1.256768 | -3.511550 | 0.437568 | 0.037503 | 0.002637 | 0.013536 | 9 | 0
protest | 1.272470 | -5.228628 | 0.119839 | 0.001819 | 0.007136 | 0.006909 | 2 | 1
sanctions | 1.090890 | -4.708047 | 0.086444 | 0.017852 | 0.001618 | 0.018480 | 4 | 0
disaster | 1.020790 | -3.106731 | 0.605019 | 0.012972 | 0.655524 | 0.029664 | 4 | 2
safe | 0.643349 | 0.612335 | 0.279245 | 0.576204 | 0.623541 | 0.631125 | 568 | -
military | 1.249149 | -4.646232 | 0.013404 | 0.054812 | 0.001637 | 0.021314 | 48 | 22
diplomacy | 0.619871 | -2.083332 | 0.457003 | 0.221135 | 0.018576 | 0.101341 | 10 | 0

Rule | Contradictions | Empty | Macro-F1 | Safe F1 | Military F1
---|---:|---:|---:|---:|---:
Raw | 25 (4.19%) | 0 | 78.121% | 98.367% | 26.923%
A | 0 (0.00%) | 0 | 78.131% | 98.431% | 26.923%
B | 0 (0.00%) | 0 | 78.131% | 98.431% | 26.923%

Positive examples within 0.00001 below the stored threshold occur for conflict, protest, safe. The CPU result can differ from the original lock near these boundaries.

## DeBERTa-v3-small (seed 73)

Category | a | b | Threshold | Exercise | Flood | Boarding | Dev hits | With safe
---|---:|---:|---:|---:|---:|---:|---:|---:
conflict | 1.683668 | -8.589395 | 0.301700 | 0.000094 | 0.000029 | 0.000086 | 9 | 0
protest | 0.583118 | -4.089538 | 0.100526 | 0.003125 | 0.012123 | 0.011012 | 2 | 2
sanctions | 1.039305 | -4.292277 | 0.713112 | 0.132343 | 0.001210 | 0.005753 | 3 | 1
disaster | 0.592389 | -3.857695 | 0.486634 | 0.009877 | 0.390720 | 0.015887 | 6 | 0
safe | 0.781858 | 1.272240 | 0.360378 | 0.379124 | 0.230559 | 0.413408 | 550 | -
military | 1.111782 | -4.126981 | 0.700145 | 0.792455 | 0.002531 | 0.050347 | 7 | 1
diplomacy | 0.703826 | -2.961080 | 0.758752 | 0.096137 | 0.006741 | 0.025813 | 9 | 2

Rule | Contradictions | Empty | Macro-F1 | Safe F1 | Military F1
---|---:|---:|---:|---:|---:
Raw | 6 (1.01%) | 16 | 85.424% | 98.447% | 53.333%
A | 0 (0.00%) | 16 | 85.479% | 98.828% | 53.333%
B | 0 (0.00%) | 0 | 85.467% | 98.744% | 53.333%

Positive examples within 0.00001 below the stored threshold occur for protest, military, diplomacy. The CPU result can differ from the original lock near these boundaries.

Choose A to preserve abstentions. No positive risk threshold crossing does not establish safety, especially with five uncalibrated categories. A contradictory output is removed without correcting any false risk alert.
