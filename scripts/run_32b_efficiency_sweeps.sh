#!/usr/bin/env bash
set -euo pipefail

# SHARD_DEGREE=64 AC_BUDGET=0.5 ./batch/submit.sh sweep-sd64-b0.5  batch/32b/sweep_efficiency.sh
# SHARD_DEGREE=32 AC_BUDGET=0.3 ./batch/submit.sh sweep-sd32-b0.3  batch/32b/sweep_efficiency.sh
# SHARD_DEGREE=32 AC_BUDGET=0.7 ./batch/submit.sh sweep-sd32-b0.7  batch/32b/sweep_efficiency.sh
# SHARD_DEGREE=32 AC_BUDGET=0.9 ./batch/submit.sh sweep-sd32-b0.9  batch/32b/sweep_efficiency.sh
# ./batch/submit.sh sweep-sd32-b0.5-pf0 batch/32b/sweep_efficiency.sh
# PREFETCH_FACTOR=1 ./batch/submit.sh sweep-sd32-b0.5-pf1 batch/32b/sweep_efficiency.sh
# SHARD_DEGREE=64 AC_BUDGET=0.5 ./batch/submit.sh sweep-sd64-b0.5-pf0 batch/32b/sweep_efficiency.sh
# SHARD_DEGREE=32 AC_BUDGET=0.7 ./batch/submit.sh sweep-sd32-b0.7-v2 batch/32b/sweep_efficiency.sh  # already submitted separately
SHARD_DEGREE=32 AC_BUDGET=0.9 ./batch/submit.sh sweep-sd32-b0.9-v2 batch/32b/sweep_efficiency.sh
