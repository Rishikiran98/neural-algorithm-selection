# Multi-split results

Protocol SHA-256: `7baddc7e02b0e4d6c60613f7a02d9f9475216b02db13767acf5ccb6cf92562a8`

| Prediction | Verdict | Detail |
| --- | --- | --- |
| R1. The quotient leads by a wide margin in both non-abelian groups. | **PASS** | H27: 16/16, M27: 16/16 |
| R2. Abelian groups of the same order show no comparable stage. | **PASS** | Z27: 16/16, Z9xZ3: 16/16, Z3xZ3xZ3: 16/16 |
| R3. The specific lead is larger in each non-abelian group than in each abelian group. | **PASS** | H27 > Z27: 9.2e-05, H27 > Z9xZ3: 9.2e-05, H27 > Z3xZ3xZ3: 9.2e-05, M27 > Z27: 9.2e-05, M27 > Z9xZ3: 9.2e-05, M27 > Z3xZ3xZ3: 9.2e-05 |

| Group | Runs | Median quotient step (80%) | Reached 90% quotient | Reached 80% exact (95% interval) | Mean specific lead, steps (SD between splits / within) |
| --- | --- | --- | --- | --- | --- |
| H27 | 128 | 3,500 | 128 | 33 (19% to 33%) | 219,706 (17,775 / 47,828) |
| M27 | 128 | 3,000 | 128 | 34 (20% to 32%) | 209,123 (20,458 / 65,540) |
| Z27 | 128 | 3,000 | 128 | 128 (100% to 100%) | 57 (73 / 176) |
| Z9xZ3 | 128 | 2,000 | 128 | 128 (100% to 100%) | 236 (92 / 258) |
| Z3xZ3xZ3 | 128 | 1,500 | 128 | 128 (100% to 100%) | 61 (68 / 110) |
