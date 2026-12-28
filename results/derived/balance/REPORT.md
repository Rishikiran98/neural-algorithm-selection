# Cause experiment results

Protocol SHA-256: `2705219bd583d617ae23d0c2917d9e67f2e6e3778cf15b34cbbf194c44d65769`

| Test | Result |
| --- | --- |
| C1. Success share, H27, ρ₃ ×2 against no change | **LOWERED** (corrected p = 0.0029) |
| C1. Success share, H27, ρ₃ ×½ against no change | **NO CHANGE DETECTED** (corrected p = 1) |
| C1. Success share, M27, ρ₃ ×2 against no change | **NO CHANGE DETECTED** (corrected p = 1) |
| C1. Success share, M27, ρ₃ ×½ against no change | **LOWERED** (corrected p = 0.00049) |
| C2. ρ₃ ×2 lowers quotient accuracy | **PASS** (H27: p = 1.5e-05, M27: p = 1.5e-05) |
| C3. Balance explains the change, H27 | **SUPPORTED** |
| C3. Balance explains the change, M27 | **SUPPORTED** |

| Group | Arm | Reached 80% exact | Change in share, points (95% interval) | Final exact | Final quotient |
| --- | --- | --- | --- | --- | --- |
| H27 | No change | 23/128 | reference | 0.272 | 0.975 |
| H27 | ρ₃ ×2 | 3/128 | -16 (-23 to -9) | 0.367 | 0.706 |
| H27 | ρ₃ ×½ | 21/128 | -2 (-7 to +4) | 0.217 | 0.994 |
| H27 | Linear ×2 | 34/128 | +9 (+2 to +16) | 0.320 | 0.995 |
| H27 | Linear ×½ | 2/128 | -16 (-23 to -9) | 0.320 | 0.655 |
| H27 | Both ×2 | 22/128 | -1 (-3 to +2) | 0.284 | 0.975 |
| M27 | No change | 31/128 | reference | 0.302 | 0.974 |
| M27 | ρ₃ ×2 | 29/128 | -2 (-6 to +2) | 0.389 | 0.734 |
| M27 | ρ₃ ×½ | 4/128 | -21 (-30 to -13) | 0.166 | 0.993 |
| M27 | Linear ×2 | 16/128 | -12 (-19 to -5) | 0.253 | 0.994 |
| M27 | Linear ×½ | 20/128 | -9 (-15 to -3) | 0.318 | 0.686 |
| M27 | Both ×2 | 35/128 | +3 (-1 to +8) | 0.332 | 0.974 |
