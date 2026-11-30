# Agentic studio pilot (RT1 / RQ2) — NOT complete

24 AGC pilot cases x {clean, shared heat fault}; every role is Mistral Small 3.2 24B (OpenRouter, ZDR), one answer per role per case; conditions reuse those answers and are charged only for the calls they use. Rule = water-balance rule learned on non-pilot days. Majority vote; ties broken by mean p_dry.

| cond                 | fault       |   n |   balanced acc |   missed dry |   USD per decision |   calls per decision |
|:---------------------|:------------|----:|---------------:|-------------:|-------------------:|---------------------:|
| A single             | clean       |  24 |           0.62 |         0.5  |            0.0001  |                 1    |
| A single             | shared_heat |  24 |           0.62 |         0.33 |            0.0001  |                 1    |
| B fixed 3            | clean       |  24 |           0.71 |         0.25 |            0.00025 |                 3    |
| B fixed 3            | shared_heat |  24 |           0.71 |         0.17 |            0.00025 |                 3    |
| C all 20             | clean       |  24 |           0.71 |         0.42 |            0.00177 |                20    |
| C all 20             | shared_heat |  24 |           0.58 |         0.75 |            0.00175 |                20    |
| D recruiter          | clean       |  24 |           0.71 |         0.25 |            0.00092 |                10.38 |
| D recruiter          | shared_heat |  24 |           0.62 |         0.58 |            0.00085 |                 9.67 |
| E ladder             | clean       |  24 |           0.75 |         0.17 |            0.00024 |                 2.67 |
| E ladder             | shared_heat |  24 |           0.71 |         0.17 |            0.00025 |                 2.67 |
| Rule (water balance) | clean       |  24 |           0.75 |         0.17 |            0       |                 0    |
| Rule (water balance) | shared_heat |  24 |           0.75 |         0.17 |            0       |                 0    |

Recruiter: mean team size 9.0 (min 3, max 14). Team size when the single agent was wrong: 9.2; when right: 8.9.
Most recruited roles: water_balance_analyst (42), probe3_reader (42), probe1_reader (41), probe2_reader (41), trend_analyst (30), reference_comparer (30), probe_synthesiser (29), weather_analyst (28)
Ladder E escalated on 33% of cases.