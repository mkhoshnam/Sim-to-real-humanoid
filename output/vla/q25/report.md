| Arm | Both kept /128 | Both strict | Kept /256 | Strict | Wrong first lift | Abstained | Falls | Other object moved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| edge_none | 50 | 46 | 166 (64.8%) | 160 | 38 | 0 | 6 | 63 |
| edge_abstain | 54 | 52 | 164 (64.1%) | 159 | 6 | 35 | 8 | 30 |
| edge_look | 57 | 52 | 171 (66.8%) | 165 | 10 | 1 | 4 | 36 |
| fixed_none | 65 | 39 | 182 (71.1%) | 135 | 3 | 0 | 2 | 92 |
| fixed_round | 55 | 28 | 154 (60.2%) | 114 | 52 | 0 | 3 | 124 |
| fixed_look | 62 | 36 | 182 (71.1%) | 140 | 7 | 0 | 4 | 87 |

- edge_none both kept per seed (of 32): [14, 3, 15, 18]
- edge_abstain both kept per seed (of 32): [13, 4, 16, 21]
- edge_look both kept per seed (of 32): [12, 5, 20, 20]
- fixed_none both kept per seed (of 32): [18, 5, 20, 22]
- fixed_round both kept per seed (of 32): [17, 2, 19, 17]
- fixed_look both kept per seed (of 32): [15, 3, 23, 21]

- **Primary 1** edge_look vs edge_none: both kept 57 vs 50 (+5.5 pp), 23 wins / 16 losses, exact p = 0.337, layout bootstrap 95% -3.9 to +14.8 pp
- **Primary 2** fixed_none vs fixed_round: both kept 65 vs 55 (+7.8 pp), 26 wins / 16 losses, exact p = 0.164, layout bootstrap 95% -2.3 to +18.0 pp
- **Secondary** edge_abstain vs edge_none: both kept 54 vs 50 (+3.1 pp), 12 wins / 8 losses, exact p = 0.503, layout bootstrap 95% -3.9 to +10.2 pp
- **Secondary** edge_look vs edge_abstain: both kept 57 vs 54 (+2.3 pp), 22 wins / 19 losses, exact p = 0.755, layout bootstrap 95% -7.8 to +12.5 pp
- **Secondary** fixed_look vs fixed_none: both kept 62 vs 65 (-2.3 pp), 17 wins / 20 losses, exact p = 0.743, layout bootstrap 95% -10.9 to +7.0 pp
- **Layout effect** fixed_none vs edge_none: both kept 65 vs 50 (+11.7 pp), 34 wins / 19 losses, exact p = 0.0534, layout bootstrap 95% +0.8 to +22.7 pp

- edge_abstain: triggered 35/256 {'lone candidate contradicts noun': 35}; of those, edge_none kept 0 and lifted the wrong object first in 29
- edge_look: triggered 34/256 {'lone candidate contradicts noun': 34}; second view candidates {2: 34}; turn 0.91 s mean; after the look: correct first lift 27, wrong 1, kept 19, abstained 1
- fixed_look: triggered 0/256 {}; second view candidates {}; turn 0.00 s mean; after the look: correct first lift 0, wrong 0, kept 0, abstained 0
- median time to success (s): edge_none 1.98, edge_abstain 2.14, edge_look 2.22, fixed_none 1.72, fixed_round 1.80, fixed_look 1.72
