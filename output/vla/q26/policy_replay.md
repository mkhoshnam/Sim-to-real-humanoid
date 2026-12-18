# Step 26 policy replay

48 traces; recorded observations -> frozen expert offline; compared with the action recorded in the closed loop.

| device | batching | pass | rows | bit-identical | max abs diff |
|---|---|---|---|---|---|
| cpu | batch64 | 0 | 1843200 | 0 (0.00%) | 9.54e-06 |
| cpu | batch64 | 1 | 1843200 | 0 (0.00%) | 9.54e-06 |
| cpu | one_batch | 0 | 1843200 | 0 (0.00%) | 9.54e-06 |
| cuda:0 | batch64 | 0 | 1843200 | 1843200 (100.00%) | 0 |
| cuda:0 | batch64 | 1 | 1843200 | 1843200 (100.00%) | 0 |
| cuda:0 | one_batch | 0 | 1843200 | 0 (0.00%) | 1.01e-05 |
| cuda:1 | batch64 | 0 | 1843200 | 1843200 (100.00%) | 0 |
| cuda:1 | batch64 | 1 | 1843200 | 1843200 (100.00%) | 0 |
| cuda:1 | one_batch | 0 | 1843200 | 0 (0.00%) | 1.01e-05 |

By the GPU that recorded the run (batch 64, pass 0):

- replay on cpu, recorded on GPU0: 0/921600 bit-identical
- replay on cpu, recorded on GPU1: 0/921600 bit-identical
- replay on cuda:0, recorded on GPU0: 921600/921600 bit-identical
- replay on cuda:0, recorded on GPU1: 921600/921600 bit-identical
- replay on cuda:1, recorded on GPU0: 921600/921600 bit-identical
- replay on cuda:1, recorded on GPU1: 921600/921600 bit-identical
