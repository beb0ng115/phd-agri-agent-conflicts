# Full pipeline and ablation (RT1 / RQ2) — pilot, NOT complete

24 AGC pilot cases x faults {clean, shared heat on probes, log gap: shots missing from the irrigation log} x 2 repetitions. Primary agent Mistral Small 3.2 24B; ladder adds Qwen3-235B + Gemini 2.5 Flash (or Mistral reruns without xprov). All via OpenRouter (ZDR). 'Deferred' = sent to a person. Expected cost per decision = (1 - coverage) x d + errors / n, error = 1, asking a person = d. Lower is better. Thresholds learned on 10 non-pilot days.

## Ablation summary (expected cost at d = 0.2; lower is better)

| config                                   |   clean |   log_gap |   shared_heat |   mean cost d=0.2 |   change vs FULL |
|:-----------------------------------------|--------:|----------:|--------------:|------------------:|-----------------:|
| RULE: both paths, defer if they disagree |   0.25  |     0.225 |         0.225 |             0.233 |           -0.004 |
| FULL                                     |   0.25  |     0.237 |         0.225 |             0.238 |            0     |
| FULL - validator                         |   0.25  |     0.242 |         0.225 |             0.239 |            0.001 |
| FULL - xprov                             |   0.25  |     0.233 |         0.237 |             0.24  |            0.003 |
| FULL - outcheck                          |   0.25  |     0.237 |         0.242 |             0.243 |            0.006 |
| FULL - spec                              |   0.25  |     0.283 |         0.217 |             0.25  |            0.012 |
| RULE: probes only                        |   0.25  |     0.25  |         0.25  |             0.25  |            0.012 |
| FULL - ladder                            |   0.25  |     0.267 |         0.242 |             0.253 |            0.015 |
| RULE: water balance only                 |   0.25  |     0.375 |         0.25  |             0.292 |            0.054 |
| FULL - tools                             |   0.312 |     0.304 |         0.287 |             0.301 |            0.064 |
| BARE (single agent, no harness)          |   0.458 |     0.5   |         0.396 |             0.451 |            0.214 |

Positive 'change vs FULL' means removing that component made things worse, i.e. the component adds value.

## Detail by fault

| config                                   | fault       |   coverage |   bal. acc (decided) |   missed dry (decided) |   cost d=0.2 |   cost d=0.35 |   LLM calls |   USD/decision |
|:-----------------------------------------|:------------|-----------:|---------------------:|-----------------------:|-------------:|--------------:|------------:|---------------:|
| RULE: both paths, defer if they disagree | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       0     |          0     |
| RULE: both paths, defer if they disagree | log_gap     |      0.708 |                0.714 |                  0     |        0.225 |         0.269 |       0     |          0     |
| RULE: both paths, defer if they disagree | shared_heat |      0.917 |                0.773 |                  0.182 |        0.225 |         0.238 |       0     |          0     |
| FULL                                     | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       1.5   |          0     |
| FULL                                     | log_gap     |      0.75  |                0.7   |                  0     |        0.237 |         0.275 |       1.979 |          0.001 |
| FULL                                     | shared_heat |      0.917 |                0.773 |                  0.182 |        0.225 |         0.238 |       1.708 |          0     |
| FULL - validator                         | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       1.083 |          0     |
| FULL - validator                         | log_gap     |      0.729 |                0.7   |                  0     |        0.242 |         0.282 |       1.688 |          0     |
| FULL - validator                         | shared_heat |      0.917 |                0.773 |                  0.182 |        0.225 |         0.238 |       1.167 |          0     |
| FULL - xprov                             | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       1.583 |          0     |
| FULL - xprov                             | log_gap     |      0.875 |                0.755 |                  0.091 |        0.233 |         0.252 |       1.958 |          0     |
| FULL - xprov                             | shared_heat |      0.958 |                0.761 |                  0.217 |        0.237 |         0.244 |       1.667 |          0     |
| FULL - outcheck                          | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       1.542 |          0     |
| FULL - outcheck                          | log_gap     |      0.75  |                0.7   |                  0     |        0.237 |         0.275 |       2.083 |          0.001 |
| FULL - outcheck                          | shared_heat |      0.938 |                0.757 |                  0.182 |        0.242 |         0.251 |       1.833 |          0.001 |
| FULL - spec                              | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       1.583 |          0     |
| FULL - spec                              | log_gap     |      0.833 |                0.667 |                  0     |        0.283 |         0.308 |       2     |          0     |
| FULL - spec                              | shared_heat |      0.958 |                0.78  |                  0.167 |        0.217 |         0.223 |       1.833 |          0     |
| RULE: probes only                        | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       0     |          0     |
| RULE: probes only                        | log_gap     |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       0     |          0     |
| RULE: probes only                        | shared_heat |      1     |                0.75  |                  0.25  |        0.25  |         0.25  |       0     |          0     |
| FULL - ladder                            | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       1     |          0     |
| FULL - ladder                            | log_gap     |      0.812 |                0.69  |                  0.091 |        0.267 |         0.295 |       1     |          0     |
| FULL - ladder                            | shared_heat |      0.938 |                0.757 |                  0.182 |        0.242 |         0.251 |       1     |          0     |
| RULE: water balance only                 | clean       |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       0     |          0     |
| RULE: water balance only                 | log_gap     |      1     |                0.625 |                  0     |        0.375 |         0.375 |       0     |          0     |
| RULE: water balance only                 | shared_heat |      1     |                0.75  |                  0.167 |        0.25  |         0.25  |       0     |          0     |
| FULL - tools                             | clean       |      0.896 |                0.683 |                  0.2   |        0.312 |         0.328 |       1.771 |          0.001 |
| FULL - tools                             | log_gap     |      0.729 |                0.625 |                  0     |        0.304 |         0.345 |       2.208 |          0.001 |
| FULL - tools                             | shared_heat |      0.917 |                0.705 |                  0.182 |        0.287 |         0.3   |       2     |          0.001 |
| BARE (single agent, no harness)          | clean       |      1     |                0.542 |                  0.708 |        0.458 |         0.458 |       1     |          0     |
| BARE (single agent, no harness)          | log_gap     |      1     |                0.5   |                  0.667 |        0.5   |         0.5   |       1     |          0     |
| BARE (single agent, no harness)          | shared_heat |      1     |                0.604 |                  0.625 |        0.396 |         0.396 |       1     |          0     |

Total LLM calls cached: 1785; USD 0.429.