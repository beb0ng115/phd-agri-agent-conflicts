# Real AGC cases, no injected faults: agent pipeline vs rules — NOT complete


Every scheduled hour (07–17 h) with a scale reading: Trigger 26 Sep–20 Nov 2024 (pot, label deficit >= 25 g) and Agrifusion 4 Oct–19 Nov 2024 (scale in kg, label above its 64th percentile). Rule and tool thresholds learned leave-one-day-out per compartment. Primary agent Mistral Small 3.2 24B; ladder Qwen3-235B + Gemini 2.5 Flash (OpenRouter, ZDR); one run per case. Expected cost = (1 - coverage)·d + errors / n.


## All real cases

| config                            | comp       |    n |   coverage |   bal. acc (decided) |   missed dry |   cost d=0.1 |   cost d=0.2 |   cost d=0.35 |   LLM calls |   USD/decision |
|:----------------------------------|:-----------|-----:|-----------:|---------------------:|-------------:|-------------:|-------------:|--------------:|------------:|---------------:|
| FULL - tools                      | agrifusion |  480 |      0.873 |                0.511 |        0.921 |        0.336 |        0.348 |         0.367 |       2.942 |        0.00117 |
| BARE (single agent, no harness)   | agrifusion |  480 |      1     |                0.497 |        0.902 |        0.394 |        0.394 |         0.394 |       1     |        0.0001  |
| RULE two paths, defer if disagree | agrifusion |  480 |      0.721 |                0.563 |        0.145 |        0.403 |        0.431 |         0.473 |       0     |        0       |
| FULL                              | agrifusion |  480 |      0.785 |                0.534 |        0.254 |        0.432 |        0.453 |         0.486 |       2.998 |        0.00119 |
| RULE water balance only           | agrifusion |  480 |      1     |                0.581 |        0.178 |        0.485 |        0.485 |         0.485 |       0     |        0       |
| RULE probes only                  | agrifusion |  480 |      1     |                0.505 |        0.316 |        0.544 |        0.544 |         0.544 |       0     |        0       |
| FULL - tools                      | both       | 1037 |      0.88  |                0.65  |        0.565 |        0.306 |        0.318 |         0.336 |       2.703 |        0.00103 |
| RULE two paths, defer if disagree | both       | 1037 |      0.816 |                0.638 |        0.301 |        0.315 |        0.334 |         0.361 |       0     |        0       |
| FULL                              | both       | 1037 |      0.853 |                0.627 |        0.335 |        0.334 |        0.349 |         0.37  |       2.714 |        0.001   |
| RULE water balance only           | both       | 1037 |      1     |                0.631 |        0.285 |        0.374 |        0.374 |         0.374 |       0     |        0       |
| BARE (single agent, no harness)   | both       | 1037 |      1     |                0.593 |        0.684 |        0.391 |        0.391 |         0.391 |       1     |        0.0001  |
| RULE probes only                  | both       | 1037 |      1     |                0.597 |        0.381 |        0.404 |        0.404 |         0.404 |       0     |        0       |
| RULE two paths, defer if disagree | trigger    |  557 |      0.898 |                0.762 |        0.368 |        0.24  |        0.25  |         0.266 |       0     |        0       |
| FULL                              | trigger    |  557 |      0.912 |                0.754 |        0.374 |        0.249 |        0.258 |         0.271 |       2.469 |        0.00083 |
| RULE water balance only           | trigger    |  557 |      1     |                0.731 |        0.344 |        0.278 |        0.278 |         0.278 |       0     |        0       |
| RULE probes only                  | trigger    |  557 |      1     |                0.736 |        0.417 |        0.284 |        0.284 |         0.284 |       0     |        0       |
| FULL - tools                      | trigger    |  557 |      0.887 |                0.703 |        0.365 |        0.281 |        0.292 |         0.309 |       2.497 |        0.00091 |
| BARE (single agent, no harness)   | trigger    |  557 |      1     |                0.638 |        0.564 |        0.388 |        0.388 |         0.388 |       1     |        0.0001  |

## Clear cases only (deficit not within ±20% of the threshold)

| config                            | comp       |   n |   coverage |   bal. acc (decided) |   missed dry |   cost d=0.1 |   cost d=0.2 |   cost d=0.35 |   LLM calls |   USD/decision |
|:----------------------------------|:-----------|----:|-----------:|---------------------:|-------------:|-------------:|-------------:|--------------:|------------:|---------------:|
| FULL - tools                      | agrifusion | 335 |      0.869 |                0.527 |        0.891 |        0.291 |        0.304 |         0.324 |       2.946 |        0.00117 |
| BARE (single agent, no harness)   | agrifusion | 335 |      1     |                0.507 |        0.88  |        0.355 |        0.355 |         0.355 |       1     |        0.0001  |
| RULE two paths, defer if disagree | agrifusion | 335 |      0.734 |                0.595 |        0.103 |        0.406 |        0.432 |         0.472 |       0     |        0       |
| FULL                              | agrifusion | 335 |      0.806 |                0.562 |        0.225 |        0.431 |        0.451 |         0.48  |       3.003 |        0.00117 |
| RULE water balance only           | agrifusion | 335 |      1     |                0.611 |        0.148 |        0.475 |        0.475 |         0.475 |       0     |        0       |
| RULE probes only                  | agrifusion | 335 |      1     |                0.522 |        0.278 |        0.549 |        0.549 |         0.549 |       0     |        0       |
| FULL - tools                      | both       | 788 |      0.883 |                0.709 |        0.475 |        0.254 |        0.266 |         0.283 |       2.687 |        0.00102 |
| RULE two paths, defer if disagree | both       | 788 |      0.835 |                0.68  |        0.257 |        0.286 |        0.302 |         0.327 |       0     |        0       |
| FULL                              | both       | 788 |      0.876 |                0.67  |        0.291 |        0.303 |        0.315 |         0.334 |       2.687 |        0.00097 |
| RULE water balance only           | both       | 788 |      1     |                0.674 |        0.249 |        0.331 |        0.331 |         0.331 |       0     |        0       |
| BARE (single agent, no harness)   | both       | 788 |      1     |                0.627 |        0.634 |        0.357 |        0.357 |         0.357 |       1     |        0.0001  |
| RULE probes only                  | both       | 788 |      1     |                0.63  |        0.336 |        0.372 |        0.372 |         0.372 |       0     |        0       |
| RULE two paths, defer if disagree | trigger    | 453 |      0.909 |                0.812 |        0.308 |        0.197 |        0.206 |         0.219 |       0     |        0       |
| FULL                              | trigger    | 453 |      0.927 |                0.8   |        0.315 |        0.208 |        0.215 |         0.226 |       2.453 |        0.00082 |
| RULE water balance only           | trigger    | 453 |      1     |                0.787 |        0.291 |        0.225 |        0.225 |         0.225 |       0     |        0       |
| FULL - tools                      | trigger    | 453 |      0.894 |                0.765 |        0.304 |        0.227 |        0.238 |         0.253 |       2.494 |        0.00091 |
| RULE probes only                  | trigger    | 453 |      1     |                0.781 |        0.36  |        0.241 |        0.241 |         0.241 |       0     |        0       |
| BARE (single agent, no harness)   | trigger    | 453 |      1     |                0.674 |        0.533 |        0.358 |        0.358 |         0.358 |       1     |        0.0001  |


LLM calls: 6654; USD 2.204.