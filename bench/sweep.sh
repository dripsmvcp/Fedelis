#!/usr/bin/env bash
# Dose-response sweep: fact loss vs achieved compression, naive compiler.
# Turns Week-1's two points into a curve. floor disabled so no arm is rejected;
# we plot ACHIEVED compression (the model misses the target), not requested.
set -u
cd "$(dirname "$0")/.."
mkdir -p bench/results/sweep

READER=qwen3.5:4b
COMPILER=qwen2.5-coder:7b
SEED=deadbeef
SEEDS=2
TIMEOUT=360
# The Week-1 regime, pinned for comparability: the published loss points were
# measured at easy/6-docs with this reader, whose control arm clears the 80%
# floor there (docs/WEEK-1-RESULT.md). An unpinned run would default to
# default/20-docs, where this reader's control rate is unmeasured -- the curve
# would not share an x-axis with the points it exists to extend.
DOCS=6
DIFFICULTY=easy

# requested budgets; achieved will land higher (fixed OKF overhead on a small
# corpus), so push the low end hard to span the x-axis.
for C in 0.90 0.60 0.40 0.25 0.15 0.10; do
  OUT="bench/results/sweep/sweep-c${C}.json"
  echo "=== compress-to=${C} -> ${OUT} ==="
  python3 cli.py experiment \
    --seed "$SEED" --seeds "$SEEDS" \
    --docs "$DOCS" --difficulty "$DIFFICULTY" \
    --compiler-model "$COMPILER" --reader-model "$READER" \
    --compress-to "$C" --floor 100.0 \
    --compiler-timeout "$TIMEOUT" \
    --out "$OUT" \
    && echo "  ok ${C}" || echo "  FAILED ${C} (kept going)"
done
echo "=== sweep complete ==="
