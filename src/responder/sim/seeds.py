"""Reserved seed ranges (EVALS.md "Splits"), in one place so they cannot overlap.

- `FREE_SEEDS`: demos, prompt tuning and the golden set (seeds 1-30 have all been used so far).
- `DEV_SEEDS` / `TEST_SEEDS`: the M3 eval suite's dev and test splits (T3.1). The test split is
  frozen once used and never used for tuning.
- `HISTORY_SEEDS`: worlds whose ground truth seeds incident memory (T2.6), and nothing else.

A test checks that the ranges are disjoint and that the golden set uses free seeds only.
"""

from typing import Final

FREE_SEEDS: Final = range(0, 100)
DEV_SEEDS: Final = range(100, 400)
TEST_SEEDS: Final = range(400, 700)
HISTORY_SEEDS: Final = range(900, 1000)
