# Spec-driven checking pilot (RT1 / RQ2) — NOT complete

24 AGC pilot cases x {clean, shared heat fault} x 3 models (Mistral Small 24B, Qwen3-235B, Gemini 2.5 Flash, OpenRouter ZDR) x 2 repetitions. S0 baseline; S1 = spec content as prose; S2 = structured spec; S3 = S2 + code checks, violations or escalate -> deferred to a person; S4 = S3 + one revision. 'cost d' = (1 - coverage)·d + errors / n, with an error costing 1 and asking a person costing d. The water-balance rule alone has balanced accuracy 0.75 on these 24 cases. Threshold learned on 10 non-pilot days.

Check violations in S2 answers (out of 288): C2_W_rule 7, C3_conflict_flag 2, C6_escalate 12

| condition   | fault                                           |   n |   coverage |   accuracy (covered) |   balanced acc (covered) |   missed dry (covered) |   cost d=0.2 |   cost d=0.35 |
|:------------|:------------------------------------------------|----:|-----------:|---------------------:|-------------------------:|-----------------------:|-------------:|--------------:|
| S0          | clean                                           | 144 |       1    |                 0.62 |                     0.62 |                   0.36 |         0.38 |          0.38 |
| S1          | clean                                           | 144 |       1    |                 0.74 |                     0.74 |                   0.18 |         0.26 |          0.26 |
| S2          | clean                                           | 144 |       1    |                 0.72 |                     0.72 |                   0.18 |         0.28 |          0.28 |
| S3          | clean                                           | 144 |       0.9  |                 0.73 |                     0.72 |                   0.17 |         0.26 |          0.28 |
| S4          | clean                                           | 144 |       0.93 |                 0.74 |                     0.73 |                   0.17 |         0.26 |          0.27 |
| S0          | clean, google/gemini-2.5-flash                  |  48 |       1    |                 0.73 |                     0.73 |                   0.38 |         0.27 |          0.27 |
| S1          | clean, google/gemini-2.5-flash                  |  48 |       1    |                 0.75 |                     0.75 |                   0.17 |         0.25 |          0.25 |
| S2          | clean, google/gemini-2.5-flash                  |  48 |       1    |                 0.73 |                     0.73 |                   0.17 |         0.27 |          0.27 |
| S3          | clean, google/gemini-2.5-flash                  |  48 |       0.96 |                 0.74 |                     0.73 |                   0.17 |         0.26 |          0.26 |
| S4          | clean, google/gemini-2.5-flash                  |  48 |       0.96 |                 0.74 |                     0.73 |                   0.17 |         0.26 |          0.26 |
| S0          | clean, mistralai/mistral-small-3.2-24b-instruct |  48 |       1    |                 0.54 |                     0.54 |                   0.62 |         0.46 |          0.46 |
| S1          | clean, mistralai/mistral-small-3.2-24b-instruct |  48 |       1    |                 0.73 |                     0.73 |                   0.21 |         0.27 |          0.27 |
| S2          | clean, mistralai/mistral-small-3.2-24b-instruct |  48 |       1    |                 0.73 |                     0.73 |                   0.21 |         0.27 |          0.27 |
| S3          | clean, mistralai/mistral-small-3.2-24b-instruct |  48 |       0.9  |                 0.72 |                     0.71 |                   0.17 |         0.27 |          0.29 |
| S4          | clean, mistralai/mistral-small-3.2-24b-instruct |  48 |       0.96 |                 0.74 |                     0.74 |                   0.17 |         0.26 |          0.26 |
| S0          | clean, qwen/qwen3-235b-a22b-2507                |  48 |       1    |                 0.58 |                     0.58 |                   0.08 |         0.42 |          0.42 |
| S1          | clean, qwen/qwen3-235b-a22b-2507                |  48 |       1    |                 0.75 |                     0.75 |                   0.17 |         0.25 |          0.25 |
| S2          | clean, qwen/qwen3-235b-a22b-2507                |  48 |       1    |                 0.69 |                     0.69 |                   0.17 |         0.31 |          0.31 |
| S3          | clean, qwen/qwen3-235b-a22b-2507                |  48 |       0.85 |                 0.73 |                     0.72 |                   0.17 |         0.26 |          0.28 |
| S4          | clean, qwen/qwen3-235b-a22b-2507                |  48 |       0.88 |                 0.74 |                     0.73 |                   0.17 |         0.25 |          0.27 |
| S0          | shared_heat                                     | 144 |       1    |                 0.65 |                     0.65 |                   0.31 |         0.35 |          0.35 |
| S1          | shared_heat                                     | 144 |       1    |                 0.74 |                     0.74 |                   0.19 |         0.26 |          0.26 |
| S2          | shared_heat                                     | 144 |       1    |                 0.7  |                     0.7  |                   0.17 |         0.3  |          0.3  |
| S3          | shared_heat                                     | 144 |       0.83 |                 0.74 |                     0.73 |                   0.16 |         0.25 |          0.27 |
| S4          | shared_heat                                     | 144 |       0.84 |                 0.74 |                     0.73 |                   0.16 |         0.25 |          0.27 |