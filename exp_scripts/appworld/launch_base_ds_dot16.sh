#!/usr/bin/env bash
# Run ON .16 once the GPUs are idle (user, 2026-11-05): base->SAO with difficulty sampling from the end of the critic
# warmup. Identical to the base->SAO run of 2026-10-09 (reef:sao-76fb540e, configs/serve-appworld-qwen35-tp2.yaml,
# num-critic-only-steps 10, tp2, sample cap 32768) except: difficulty sampling after step 10 (the last critic-only
# step; the first actor update trains on a DS batch) and 30 epochs (budget 2700 = 180 steps; lr constant,
# num-rollout unbounded). The config twin configs/serve-appworld-qwen35-tp2-ds.yaml only names the run root and tag.
# RUN_NAME (default ds) names the run root /works/yanan/reef-sao-appworld-qwen35-tp2-$RUN_NAME and the tag.
# DRIVER_FLAGS go to both drivers (uniform warmup and DS). User, 2026-11-06, after the first run died at step 39
# (host OOM while one episode's server hung): every task runs in a container, so the rerun (RUN_NAME=ds-r2) uses
# DRIVER_FLAGS="--container_servers --episode_timeout_s 2400" (longest of 8,365 earlier episodes: 1,246 s).
#   1. Kill leftover AppWorld servers by --root and their containers, remove reef-sao-stack, wait for free GPUs.
#   2. LAYOUT=tp2 SAO_CFG_VARIANT=ds SAO_BUDGET=2700 launch_16_qwen35_2gpu.sh formal.
#   3. Arm switch_difficulty_dot16.sh 10 for the new run.
#   4. Sample host memory every 60 s to $NEW_RUN/ops/host-mem.log (MemAvailable, the 5 largest processes by RSS),
#      so a next OOM names its process.
# VARIANT (config twin, default ds), BUDGET (episodes, default 2700), WARMUP_STEPS (the config's critic warmup, default
# SWITCH_STEP) and SWITCH_STEP (the DS switch step, default 10; not before the warmup ends) select another run of the same
# kind. User, 2026-11-06: warmup 40, DS after epoch 10 (step 60), 30 epochs, full checkpoints; launch on command:
#   RUN_NAME=warmup40-ds VARIANT=warmup40 BUDGET=2700 WARMUP_STEPS=40 SWITCH_STEP=60 \
#     DRIVER_FLAGS="--container_servers --episode_timeout_s 2400" setsid nohup bash launch_base_ds_dot16.sh > /dev/null 2>&1 < /dev/null &
# Log: /works/yanan/base-$RUN_NAME-launch.log.
set -u
VARIANT=${VARIANT:-ds}
RUN_NAME=${RUN_NAME:-ds}
DRIVER_FLAGS=${DRIVER_FLAGS-}
NEW_RUN=/works/yanan/reef-sao-appworld-qwen35-tp2-$RUN_NAME
BUDGET=${BUDGET:-2700}
SWITCH_STEP=${SWITCH_STEP:-10}
WARMUP_STEPS=${WARMUP_STEPS:-$SWITCH_STEP}
HERE="$(cd "$(dirname "$0")" && pwd)"; REPRO="$(cd "$HERE/.." && pwd)"
LOG=/works/yanan/base-$RUN_NAME-launch.log
log() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" >> "$LOG"; }
[ -e "$NEW_RUN/state" ] && { log "$NEW_RUN/state exists; nothing launched"; exit 1; }
grep -q "num-critic-only-steps: \"$WARMUP_STEPS\"" "$REPRO/configs/serve-appworld-qwen35-tp2-$VARIANT.yaml" \
  || { log "the config's critic warmup is not $WARMUP_STEPS steps; nothing launched"; exit 1; }
(( SWITCH_STEP >= WARMUP_STEPS )) || { log "DS switch step $SWITCH_STEP is inside the $WARMUP_STEPS-step warmup; nothing launched"; exit 1; }
(( BUDGET % 90 == 0 && BUDGET > SWITCH_STEP * 15 )) || { log "BUDGET $BUDGET is not whole epochs past step $SWITCH_STEP; nothing launched"; exit 1; }
ps -eo pid=,args= | awk '$0 ~ /appworld serve environment/ && $0 ~ /--root \/home\/yanan\/appworld-root( |$)/ {print $1}' \
  | xargs -r kill -9 && log "killed leftover AppWorld servers"
docker ps -aq --filter label=reef-sao-appworld-server | xargs -r docker rm -f > /dev/null && log "removed AppWorld server containers"
docker rm -f reef-sao-stack > /dev/null 2>&1 && log "removed the reef-sao-stack container"
busy=2
for _ in $(seq 1 60); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
  [ "$busy" = 0 ] && break; sleep 10
done
[ "$busy" = 0 ] || { log "GPUs still busy; NOT launched"; exit 1; }
TAG=appworld-qwen35-tp2-$RUN_NAME-b15-$(date +%Y%m%dT%H%M%S)
log "launching base->SAO ($VARIANT, critic warmup $WARMUP_STEPS) with DS from step $SWITCH_STEP (budget $BUDGET = $((BUDGET / 90)) epochs, tag $TAG, run $NEW_RUN, driver flags '$DRIVER_FLAGS')"
cd "$REPRO" && LAYOUT=tp2 SAO_CFG_VARIANT=$VARIANT SAO_BUDGET=$BUDGET SAO_MAX_SAMPLE_TOKENS=32768 TAG=$TAG \
  RUN_ROOT=$NEW_RUN SAO_DRIVER_FLAGS="$DRIVER_FLAGS" bash appworld/launch_16_qwen35_2gpu.sh formal >> "$LOG" 2>&1
rc=$?
log "launch_16_qwen35_2gpu.sh exited rc=$rc"
[ "$rc" = 0 ] && [ -s "$NEW_RUN/ops/launcher.pid" ] || { log "launch failed; difficulty switch NOT armed"; exit 1; }
RUN=$NEW_RUN OLD_TAG=$TAG VARIANT=$VARIANT BUDGET=$BUDGET DRIVER_FLAGS="$DRIVER_FLAGS" \
  setsid nohup bash "$HERE/switch_difficulty_dot16.sh" $SWITCH_STEP > /dev/null 2>&1 < /dev/null &
log "armed switch_difficulty_dot16.sh $SWITCH_STEP (pid $!; log $NEW_RUN/ops/switch.log)"
# Host memory every 60 s while the run's stack container exists.
setsid nohup bash -c 'sleep 120; while docker ps --format "{{.Names}}" | grep -qx reef-sao-stack; do
  { echo "$(TZ=America/New_York date "+%F %T") $(grep MemAvailable /proc/meminfo)"
    ps -eo rss=,pid=,comm= --sort=-rss | head -5 | awk "{printf \"  %.1f GB pid %s %s\n\", \$1/1048576, \$2, \$3}"; } >> "$1"
  sleep 60; done' _ "$NEW_RUN/ops/host-mem.log" > /dev/null 2>&1 < /dev/null &
log "host memory sampler started (pid $!; $NEW_RUN/ops/host-mem.log)"
