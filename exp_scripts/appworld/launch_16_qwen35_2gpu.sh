#!/usr/bin/env bash
# Launch SAO on AppWorld with Qwen3.5-4B on .16 (2x RTX 6000 Ada): SGLang on one GPU, actor+critic on
# the other (configs/serve-appworld-qwen35-2gpu*.yaml), synchronous batches, thinking off.
# Run ON .16. Everything goes through appworld/run_appworld.sh; this only fixes the host settings.
#
#   bash appworld/launch_16_qwen35_2gpu.sh smoke    # batch 4, budget 48 = 12 steps: 10 critic-only warm-up + 2 actor steps
#   bash appworld/launch_16_qwen35_2gpu.sh formal   # batch 15, budget 900 = 10 epochs of train90 = 60 steps
#
# LAYOUT selects the GPU layout (default 2gpu, unchanged):
#   2gpu  configs/serve-appworld-qwen35-2gpu*.yaml: SGLang on GPU 1, actor+critic on GPU 0
#   tp2   configs/serve-appworld-qwen35-tp2*.yaml: actor+critic TP2 over both GPUs, one SGLang engine per
#         GPU, colocated (the 2gpu layout OOMed on a ~26k-token sample, 2026-10-09 22:45)
# DRIVER_MODE selects the driver mode (default sync, unchanged); it is the switch for a sync vs async comparison:
#   sync   stream_appworld.py --sync: every batch from one weight version, the next batch waits for the publication
#   async  stream_appworld.py without --sync: generation runs ahead of training by at most SAO_AHEAD batches (default
#          1 here), paced by the progress file the sidecar writes; Reef admits samples up to max-staleness versions old.
#          Needs LAYOUT=2gpu: a colocated layout cannot sample while it trains. Compare it with DRIVER_MODE=sync on
#          the same LAYOUT=2gpu, so that only the driver mode differs.
# On LAYOUT=2gpu the actor holds the full vocabulary logits on one GPU and ran out of memory on a ~26k-token sample
# (2026-10-09), so its default SAO_MAX_SAMPLE_TOKENS is 16384 (length-filtered SAO: report the filter rate); tp2 keeps
# 32768.
# SAO_PROBLEMS (optional) is the driver's task-id file (default: train90), e.g. a smoke pool of long tasks.
# SAO_ECHO=1 runs the ECHO arm (user, 2026-10-23): the same layout, image and settings with the config's -echo
# twin (two sao-echo-* lines) and STACK_SAO_ECHO=1, which mounts the ECHO recipe files over the image. Unset: as before.
# SAO_ECHO_VARIANT=NAME (with SAO_ECHO=1) selects the -echo-NAME config, run root and tag instead, e.g. nodocs
# SAO_CFG_VARIANT=NAME (ECHO off) selects the -NAME config, run root and tag of a plain SAO variant, e.g. lr10x
# (configs/serve-appworld-qwen35-tp2-echo-nodocs.yaml: ECHO without API documentation, user 2026-10-23).
# SAO_MOUNT_RECIPE=1 mounts this checkout's recipes/sao/slime files over the image (STACK_SAO_ECHO=1) without ECHO,
# for a variant whose config uses switches newer than the image: the PPO baseline (user, 2026-11-04: SAO vs PPO),
# SAO_CFG_VARIANT=ppo (original base) or ppo-sftinit-r11 (SFT base), which refuses to start without it. Unset: as before.
# SAO_DRIVER_FLAGS adds stream_appworld.py flags after --sync (DRIVER_MODE=sync) --no_think (user, 2026-11-06: every task in a
# container, e.g. "--container_servers --episode_timeout_s 2400"). Unset: as before.
# LAYOUT=1gpu (user rule 2026-12-03: sync SAO on ONE GPU; DRIVER_MODE=sync only): the 2gpu config (or its -smoke /
# variant twin) with the two lines of the single-GPU colocated layout changed, colocate true and num-gpus-per-node "1"
# (as math/launch.sh MODE=sync), on host GPU GPU (default 0); sample cap 16384 like 2gpu (the actor holds the full
# vocabulary logits on one GPU); STACK_MEMORY 200g (120g was OOM-killed at batch 64). The run's config is written to results/appworld/<TAG>/serve.yaml.
# ALGO=sao|prpo selects the method (default sao, as before). prpo (user, 2026-12-04): rLLM's critic-free PRPO; the
# run's config is the SAO config passed through scripts/prpo_config.py (no critic, no warm-up, --sao-advantage prpo,
# PPO clip 0.2/0.28; everything else equal) and STACK_SAO_ECHO=1 mounts this checkout's recipes/sao/slime files,
# which implement the switch. Its run root and tag carry -prpo.
# ALGO=grpo (user, 2026-12-09): GRPO, the PRPO config with --sao-advantage grpo (scripts/prpo_config.py --advantage
# grpo) and the driver's --group_size GROUP_SIZE (default 8): every step runs BATCH / GROUP_SIZE tasks GROUP_SIZE
# times and reports group-normalized advantages. BATCH defaults to 32 (4 tasks x 8). Formal budget = EPOCHS (default
# 10) x 90 tasks x GROUP_SIZE = 7,200 episodes = 225 steps; in flight = BATCH. Checkpoints (user, 2026-12-09): one
# adapter per epoch, kept at the step that completes the epoch's last task (ceil(90 e G / BATCH): 23, 45, 68, ...,
# 225), no full bundles; the run config exports an adapter every step (checkpoint-every-n-versions 1) so an odd
# epoch step has one. Run root and tag carry -grpo.
# BATCH=N (optional) sets the run config's batch-size and global_batch_size (= SAO_BATCH) to N, e.g. 64 (user,
# 2026-12-04: the PRPO formal run); the run's config is then written to results/appworld/<TAG>/serve.yaml and the tag
# carries -b<N>. Choose SAO_BUDGET as a multiple of N (a sync run trains only whole batches). Unset: the config's batch.
# A GPU memory sampler writes RUN_ROOT/ops/gpu-mem.log every 10 s while the launcher runs.
#
# Host settings: STACK_NETWORK=private (own Ray), STACK_TE_FA2_SM89_HDIM256=1 (FlashAttention-2 for
# head_dim 256 on sm89), NVTE_DEBUG=1 (TE logs the attention backend it selected), STACK_MEMORY=160g
# (offloaded actor/critic state; the host has 250 GB). Run data on the local NVMe (/works/yanan).
set -euo pipefail
MODE=${1:?smoke|formal}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPRO="$(cd "$HERE/.." && pwd)"
[ "$(hostname)" = tai ] || [ -d /works/yanan ] || { echo "run this on .16 (/works/yanan is its NVMe)" >&2; exit 1; }
export IMAGE=${IMAGE:-reef:sao-76fb540e}
export LAYOUT=${LAYOUT:-2gpu}
case "$LAYOUT" in 2gpu|tp2|1gpu) ;; *) echo "LAYOUT must be 2gpu, tp2 or 1gpu, got $LAYOUT" >&2; exit 1 ;; esac
DRIVER_MODE=${DRIVER_MODE:-sync}
ALGO=${ALGO:-sao}
case "$ALGO" in sao|prpo|grpo) ;; *) echo "ALGO must be sao, prpo or grpo, got $ALGO" >&2; exit 1 ;; esac
if [ "$ALGO" = grpo ]; then
  GROUP_SIZE=${GROUP_SIZE:-8}
  [ "$MODE" = smoke ] && BATCH=${BATCH:-16} || BATCH=${BATCH:-32}
  [[ "$GROUP_SIZE" =~ ^[2-9][0-9]*$|^1[0-9]+$ ]] && [ $((BATCH % GROUP_SIZE)) = 0 ] \
    || { echo "GROUP_SIZE ($GROUP_SIZE) must be >= 2 and divide BATCH ($BATCH)" >&2; exit 1; }
  [ "$DRIVER_MODE" = sync ] || { echo "ALGO=grpo needs DRIVER_MODE=sync" >&2; exit 1; }
  SAO_DRIVER_FLAGS="${SAO_DRIVER_FLAGS:-} --group_size $GROUP_SIZE"
fi
if [ "$LAYOUT" = 1gpu ]; then
  [ "$DRIVER_MODE" = sync ] || { echo "LAYOUT=1gpu is colocated: DRIVER_MODE must be sync" >&2; exit 1; }
  GPU=${GPU:-0}
  [[ "$GPU" =~ ^[0-9]$ ]] || { echo "GPU must be one host GPU index, got $GPU" >&2; exit 1; }
  export STACK_GPUS=$GPU
else
  [ -z "${GPU:-}" ] || { echo "GPU selects the card of LAYOUT=1gpu only" >&2; exit 1; }
fi
CFG_LAYOUT=$LAYOUT; [ "$LAYOUT" = 1gpu ] && CFG_LAYOUT=2gpu   # 1gpu: the 2gpu config with two lines changed
ALGO_SUFFIX=""; [ "$ALGO" = prpo ] && ALGO_SUFFIX=-prpo; [ "$ALGO" = grpo ] && ALGO_SUFFIX=-grpo
if [ -n "${BATCH:-}" ]; then
  [[ "$BATCH" =~ ^[1-9][0-9]*$ ]] || { echo "BATCH must be a positive integer, got $BATCH" >&2; exit 1; }
  ALGO_SUFFIX=$ALGO_SUFFIX-b$BATCH
fi
case "$DRIVER_MODE" in
  sync) SYNC_FLAG=--sync ;;
  async) [ "$LAYOUT" = 2gpu ] || { echo "DRIVER_MODE=async needs LAYOUT=2gpu (tp2 is colocated: it cannot sample while it trains)" >&2; exit 1; }
         SYNC_FLAG=""; export SAO_AHEAD=${SAO_AHEAD:-1} ;;
  *) echo "DRIVER_MODE must be sync or async, got $DRIVER_MODE" >&2; exit 1 ;;
esac
ECHO_SUFFIX=""
if [ "${SAO_ECHO:-0}" = 1 ]; then ECHO_SUFFIX=-echo${SAO_ECHO_VARIANT:+-$SAO_ECHO_VARIANT}; fi
# SAO_CFG_VARIANT=NAME selects the -NAME config twin (e.g. lr10x: the SAO config with lr x10), its run root and tag,
# with the ECHO switch off. Unset: as before.
if [ -n "${SAO_CFG_VARIANT:-}" ]; then
  [ "${SAO_ECHO:-0}" = 1 ] && { echo "SAO_CFG_VARIANT is for plain SAO; unset SAO_ECHO" >&2; exit 1; }
  ECHO_SUFFIX=-$SAO_CFG_VARIANT
  case "$SAO_CFG_VARIANT" in
    ppo*) [ "${SAO_MOUNT_RECIPE:-0}" = 1 ] || { echo "SAO_CFG_VARIANT=$SAO_CFG_VARIANT needs SAO_MOUNT_RECIPE=1 (--sao-pg-loss/--sao-gae are not in the image)" >&2; exit 1; } ;;
  esac
fi
case "$MODE" in
  smoke)  export CFG=/repro/configs/serve-appworld-qwen35-$CFG_LAYOUT-smoke$ECHO_SUFFIX.yaml
          export RUN_ROOT=${RUN_ROOT:-/works/yanan/reef-sao-appworld-qwen35-$LAYOUT-smoke$ECHO_SUFFIX$ALGO_SUFFIX}
          if [ "$ALGO" = grpo ]; then export SAO_BUDGET=${SAO_BUDGET:-$((2 * BATCH))} SAO_IN_FLIGHT=$BATCH
          else export SAO_BUDGET=${SAO_BUDGET:-48} SAO_IN_FLIGHT=4; fi
          export TAG=${TAG:-appworld-qwen35-$LAYOUT-smoke$ECHO_SUFFIX$ALGO_SUFFIX-$DRIVER_MODE-$(date +%Y%m%dT%H%M%S)} ;;
  formal) export CFG=/repro/configs/serve-appworld-qwen35-$CFG_LAYOUT$ECHO_SUFFIX.yaml
          export RUN_ROOT=${RUN_ROOT:-/works/yanan/reef-sao-appworld-qwen35-$LAYOUT$ECHO_SUFFIX$ALGO_SUFFIX}
          # 10 epochs x 90 tasks, 15 per step -> 60 steps. SAO_BUDGET overrides the episodes (user, 2026-11-03:
          # the sftinit-r11 run trains 20 epochs = 1800); unset: 900 as before.
          if [ "$ALGO" = grpo ]; then   # 10 epochs x 90 tasks x GROUP_SIZE rollouts (user, 2026-12-09: same task epochs as PRPO/SAO)
            EPOCHS=${EPOCHS:-10}
            export SAO_BUDGET=${SAO_BUDGET:-$((EPOCHS * 90 * GROUP_SIZE))} SAO_IN_FLIGHT=${SAO_IN_FLIGHT:-$BATCH}
            export SIDECAR_FULL_EVERY=0 SIDECAR_FINAL_STEP=$((SAO_BUDGET / BATCH))
            export SIDECAR_ADAPTER_STEPS=$(for e in $(seq 1 "$EPOCHS"); do echo $(( (90 * e * GROUP_SIZE + BATCH - 1) / BATCH )); done | paste -sd,)
          else
          export SAO_BUDGET=${SAO_BUDGET:-900} SAO_IN_FLIGHT=${SAO_IN_FLIGHT:-15}  # SAO_IN_FLIGHT: e.g. 30 with the inflight30 config; unset: 15 as before
          fi
          export TAG=${TAG:-appworld-qwen35-$LAYOUT$ECHO_SUFFIX$ALGO_SUFFIX$([ -z "${BATCH:-}" ] && echo -b15)-$DRIVER_MODE-$(date +%Y%m%dT%H%M%S)} ;;
  *) echo "mode must be smoke or formal" >&2; exit 1 ;;
esac
export STACK_NETWORK=private STACK_TE_FA2_SM89_HDIM256=1
# 1gpu: 200g. The 2026-12-04 PRPO run (batch 64) was docker-OOMKilled at 120g in its second batch.
if [ "$LAYOUT" = 1gpu ]; then export STACK_MEMORY=${STACK_MEMORY:-200g}; else export STACK_MEMORY=${STACK_MEMORY:-160g}; fi
export STACK_SAO_ECHO=${SAO_ECHO:-${SAO_MOUNT_RECIPE:-0}}
[ "$ALGO" = prpo ] || [ "$ALGO" = grpo ] && STACK_SAO_ECHO=1   # the --sao-advantage switch lives in this checkout's recipes/sao/slime
export NVTE_DEBUG=${NVTE_DEBUG:-1} NVTE_DEBUG_LEVEL=${NVTE_DEBUG_LEVEL:-1}
export APPWORLD_ROOT=/home/yanan/appworld-root
# Train every sample that fits the 32k window (user, 2026-10-09): with the actor on its own 48 GB GPU the
# 16384 length filter of the colocated runs is not needed. max-tokens-per-gpu stays 16384 (packing knob);
# a longer sample gets a micro-batch of its own.
if [ "$LAYOUT" = tp2 ]; then export SAO_MAX_SAMPLE_TOKENS=${SAO_MAX_SAMPLE_TOKENS:-32768}; else export SAO_MAX_SAMPLE_TOKENS=${SAO_MAX_SAMPLE_TOKENS:-16384}; fi
docker image inspect "$IMAGE" >/dev/null || { echo "image $IMAGE is not on this host" >&2; exit 1; }
[ -e "$RUN_ROOT/state" ] && { echo "$RUN_ROOT/state exists; a fresh run needs a fresh RUN_ROOT" >&2; exit 1; }
if [ "$LAYOUT" = 1gpu ]; then
  busy=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
else
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
fi
[ "$busy" = 0 ] || { echo "a GPU this run needs is in use; refusing to launch" >&2; exit 1; }
if [ "$LAYOUT" = 1gpu ] || [ "$ALGO" != sao ] || [ -n "${BATCH:-}" ]; then
  # The run's own config, derived from the repository file: results/ is mounted in the stack at /repro/results.
  RUN_CFG=$REPRO/results/appworld/$TAG/serve.yaml
  mkdir -p "$(dirname "$RUN_CFG")"
  cp "$REPRO/${CFG#/repro/}" "$RUN_CFG"
  if [ "$LAYOUT" = 1gpu ]; then   # one GPU, colocated: the only two lines that change
    sed -i -e 's/^  colocate: false/  colocate: true/' -e 's/^    num-gpus-per-node: "2"/    num-gpus-per-node: "1"/' "$RUN_CFG"
    [ "$(grep -cE '^  colocate: true|^    num-gpus-per-node: "1"' "$RUN_CFG")" = 2 ] \
      || { echo "could not set the single-GPU colocated layout in $RUN_CFG" >&2; exit 1; }
  fi
  if [ "$ALGO" = prpo ]; then
    python3 "$REPRO/scripts/prpo_config.py" "$RUN_CFG" || { echo "could not write the PRPO config" >&2; exit 1; }
  fi
  if [ "$ALGO" = grpo ]; then
    python3 "$REPRO/scripts/prpo_config.py" "$RUN_CFG" --advantage grpo || { echo "could not write the GRPO config" >&2; exit 1; }
    sed -i -E 's/^(    checkpoint-every-n-versions: )[0-9]+/\11/' "$RUN_CFG"
    [ "$(grep -cE '^    checkpoint-every-n-versions: 1( |$)' "$RUN_CFG")" = 1 ] \
      || { echo "could not set checkpoint-every-n-versions 1 in $RUN_CFG" >&2; exit 1; }
  fi
  if [ -n "${BATCH:-}" ]; then   # both batch sizes must agree (recipe batch-size = Slime global_batch_size = SAO_BATCH)
    sed -i -E -e "s/^(    batch-size: )[0-9]+/\1$BATCH/" -e "s/^(    global_batch_size: )[0-9]+/\1$BATCH/" "$RUN_CFG"
    [ "$(grep -cE "^    (batch-size|global_batch_size): $BATCH( |\$)" "$RUN_CFG")" = 2 ] \
      || { echo "could not set the batch size $BATCH in $RUN_CFG" >&2; exit 1; }
    if [ "$DRIVER_MODE" = sync ] && [ $((SAO_BUDGET % BATCH)) != 0 ]; then
      echo "SAO_BUDGET $SAO_BUDGET is not a multiple of BATCH $BATCH (a sync run trains whole batches only)" >&2; exit 1
    fi
  fi
  export CFG_SOURCE=$CFG CFG=/repro/results/appworld/$TAG/serve.yaml
fi
mkdir -p "$RUN_ROOT/ops"
{
  echo "started_at=$(TZ=America/New_York date '+%FT%T%z') host=$(hostname) mode=$MODE tag=$TAG"
  echo "image=$IMAGE ($(docker image inspect -f '{{.Id}}' "$IMAGE")) cfg=$CFG run_root=$RUN_ROOT budget=$SAO_BUDGET in_flight=$SAO_IN_FLIGHT"
  echo "driver_mode=$DRIVER_MODE sync_flag=${SYNC_FLAG:-none} ahead=${SAO_AHEAD:-driver default} algo=$ALGO${CFG_SOURCE:+ cfg_source=$CFG_SOURCE}${GROUP_SIZE:+ group_size=$GROUP_SIZE batch=$BATCH}"
  echo "sidecar: adapter_every=${SIDECAR_ADAPTER_EVERY:-run_appworld default} adapter_steps=${SIDECAR_ADAPTER_STEPS:-none} full_every=${SIDECAR_FULL_EVERY:-run_appworld default} final_step=${SIDECAR_FINAL_STEP:-run_appworld default}"
  echo "stack: layout=$LAYOUT${STACK_GPUS:+ gpu=$STACK_GPUS} network=$STACK_NETWORK te_fa2_patch=$STACK_TE_FA2_SM89_HDIM256 memory=$STACK_MEMORY nvte_debug=$NVTE_DEBUG max_sample_tokens=$SAO_MAX_SAMPLE_TOKENS problems=${SAO_PROBLEMS:-train90} sao_echo=$STACK_SAO_ECHO driver_flags=${SAO_DRIVER_FLAGS:-}"
  (cd "$REPRO" && sha256sum "${CFG#/repro/}" ${CFG_SOURCE:+"${CFG_SOURCE#/repro/}"} appworld/run_appworld.sh appworld/stream_appworld.py appworld/appworld_container.py scripts/start_stack.sh \
    $([ "$ALGO" != sao ] && echo scripts/prpo_config.py) deepcoder/sidecar.py)
  if [ "$STACK_SAO_ECHO" = 1 ]; then
    (cd "$REPRO/.." && sha256sum recipes/sao/slime/__init__.py recipes/sao/slime/objective.py recipes/sao/slime/echo.py)
  fi
  echo "git: $(git -C "$REPRO/.." -c safe.directory='*' rev-parse --abbrev-ref HEAD) $(git -C "$REPRO/.." -c safe.directory='*' rev-parse --short HEAD) (exp_scripts uncommitted; launch uses the code on disk)"
} | tee "$RUN_ROOT/ops/launch.txt"
# shellcheck disable=SC2086  # SAO_DRIVER_FLAGS is a word list
setsid nohup bash "$HERE/run_appworld.sh" $SYNC_FLAG --no_think ${SAO_DRIVER_FLAGS:-} > "$RUN_ROOT/ops/launcher.log" 2>&1 < /dev/null &
echo $! > "$RUN_ROOT/ops/launcher.pid"
# GPU memory every 10 s while the launcher lives ("HH:MM:SS 0, MiB 1, MiB"), for the peak in the report.
setsid nohup bash -c 'while kill -0 "$1" 2>/dev/null; do echo "$(TZ=America/New_York date +%T) $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr "\n" " ")" >> "$2"; sleep 10; done' \
  _ "$(cat "$RUN_ROOT/ops/launcher.pid")" "$RUN_ROOT/ops/gpu-mem.log" > /dev/null 2>&1 < /dev/null &
echo "launcher pid $(cat "$RUN_ROOT/ops/launcher.pid"); driver log: $REPRO/results/appworld/$TAG/driver.log; stack log: $RUN_ROOT/state/stack/slime-driver.log"
