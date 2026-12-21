# Step 39 function pilot (base settings, seed 90, one run, 128 layouts x 4 objects)

| policy | engine | cyl46x70 | cyl46x58 | cyl54x58 | box46x46x70 | pooled stable | traces valid |
|---|---|---|---|---|---|---|---|
| v17b | mj | 22.7 | 15.6 | 55.5 | 68.0 | 40.4 | 4/4 |
| v17b | is | 25.0 | 22.7 | 53.1 | 72.7 | 43.4 | 4/4 |
| v15 | mj | 20.3 | 14.1 | 53.1 | 66.4 | 38.5 | 4/4 |
| v15 | is | 18.8 | 18.0 | 60.2 | 66.4 | 40.8 | 4/4 |
| v13 | mj | 29.7 | 12.5 | 62.5 | 68.8 | 43.4 | 4/4 |
| v13 | is | 22.7 | 18.8 | 63.3 | 67.2 | 43.0 | 4/4 |

Inclusion (all 8 traces valid and pooled stable >= 15% in each engine): v15 IN, v13 IN.

Per-episode outcome agreement with v17b on the same layouts (descriptive):

- v15 vs v17b, mj: 69.5% agree; both stable 24.2%, only v15 14.3%, only v17b 16.2%
- v15 vs v17b, is: 67.4% agree; both stable 25.8%, only v15 15.0%, only v17b 17.6%
- v13 vs v17b, mj: 65.4% agree; both stable 24.6%, only v13 18.8%, only v17b 15.8%
- v13 vs v17b, is: 65.6% agree; both stable 26.0%, only v13 17.0%, only v17b 17.4%

