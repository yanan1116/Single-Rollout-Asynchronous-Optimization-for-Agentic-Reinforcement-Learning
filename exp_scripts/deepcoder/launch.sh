#!/usr/bin/env bash
# SAO on DeepCoder: the entry point. Train on the 24,287-problem train split (primeintellect, taco, lcbv5 of
# agentica-org/DeepCoder-Preview-Dataset), one rollout per problem, reward 1 only if every hidden test passes;
# the 687-problem test split (codeforces, lcbv5) is held out.
#
#   MODE=sync  RUN=smoke-sync BATCH=8 BUDGET=96 bash deepcoder/launch.sh                       # 10 warm-up + 2 actor steps
#   MODE=async RUN=async-e1 nohup bash deepcoder/launch.sh > /dev/null 2>&1 &                 # batch 64, 379 steps
#   MODE=sync  RUN=sync-e1  nohup bash deepcoder/launch.sh > /dev/null 2>&1 &
#
# This file only selects the benchmark. Every setting, check and recorded file is math/launch.sh's (BENCH=deepcoder
# block): the same stack, drivers (math/start_stream.py, math/sync_stream.py), MODE switch and run directory, with
# deepcoder/configs/deepcoder-sao.yaml, deepcoder/stream.py, the pool DEEPCODER_DATA/train_problems.jsonl and a
# grader preflight (deepcoder/check_grader.py --preflight) before the stack starts. Build the data once per host
# with deepcoder/setup_data.py.
set -euo pipefail
BENCH=deepcoder exec bash "$(cd "$(dirname "$0")" && pwd)/../math/launch.sh" "$@"
