#!/usr/bin/env bash
# Launch sync SAO or PRPO on tau2-bench (airline + retail + telecom train split, tau2-bench d9222900) with Qwen3.5-4B,
# thinking off. The AppWorld launcher (appworld/launch_16_qwen35_2gpu.sh) with the benchmark swapped; sync only.
# Run ON the training host (.16 or .24: /works/yanan is its local disk).
#
#   bash tau2/launch.sh smoke     # batch 4, budget 48 = 12 steps (SAO: 10 critic-only warm-up + 2 actor steps)
#   bash tau2/launch.sh formal    # batch 15, EPOCHS 20 of train178 (user, 2026-12-09): budget 3,555 = 237 steps
#
# LAYOUT  tp2 (default; both GPUs, actor+critic TP2, one SGLang engine per GPU, colocated, samples up to 32,768
#         tokens: the AppWorld PRPO-vs-sync-SAO layout) | 1gpu (host GPU GPU, default 0; samples up to 16,384 tokens,
#         length-filtered: report the filter rate)
# ALGO    sao (default) | prpo: the run's config goes through scripts/prpo_config.py (no critic, no warm-up,
#         --sao-advantage prpo, PPO clip 0.2/0.28) and STACK_SAO_RECIPE=1 mounts this checkout's recipes/sao/slime.
# BATCH   optional: episodes per step (recipe batch-size = global_batch_size = SAO_BATCH); SAO_BUDGET must be a
#         multiple of it. SAO_BUDGET, SAO_IN_FLIGHT override the mode's defaults.
# EPOCHS  formal only (default 20, user 2026-12-09): budget = EPOCHS x 178 train tasks, rounded down to a multiple of
#         BATCH (the last partial batch is dropped, as in the DeepCoder runs): 20 x 178 = 3,560 -> 3,555 = 237 steps.
# User simulator, NL-assertion judge and COMMUNICATE judge: one self-hosted Qwen3.8-27B vLLM endpoint (user,
# 2026-12-09: no GPT model anywhere; SAO_HOSTED_LLM / SAO_HOSTED_API_BASE, default .16:1700 only (comma list = endpoints in turn), stream_tau2.py docstring).
# The OpenAI/Azure credentials are unset for the run; the driver's preflight makes a plain call and a tool call and
# stops the run if either fails. SAO_COMMUNICATE_SCORER passes through.
#
# Container and Reef port: reef-sao-tau2-tp2 on 8930 (tp2), reef-sao-tau2-gpu<GPU> on 8920+GPU (1gpu), so a tau2
# stack never takes the name or port of a math/DeepCoder stack (reef-sao-stack-gpu<GPU>, 8910+GPU).
# Outputs: the run's config, driver log, records and episodes in exp_scripts/results/tau2/<TAG>/; state, kept
# adapters and launcher logs in RUN_ROOT (/works/yanan/reef-sao-tau2-qwen35-<layout>[-smoke][-prpo][-b<N>]).
set -euo pipefail
MODE=${1:?smoke|formal}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPRO="$(cd "$HERE/.." && pwd)"
[ -d /works/yanan ] || { echo "run this on the training host (/works/yanan is its local disk)" >&2; exit 1; }
export IMAGE=${IMAGE:-reef:sao-76fb540e}
LAYOUT=${LAYOUT:-tp2}
ALGO=${ALGO:-sao}
case "$LAYOUT" in tp2|1gpu) ;; *) echo "LAYOUT must be tp2 or 1gpu, got $LAYOUT" >&2; exit 1 ;; esac
case "$ALGO" in sao|prpo) ;; *) echo "ALGO must be sao or prpo, got $ALGO" >&2; exit 1 ;; esac
if [ "$LAYOUT" = 1gpu ]; then
  GPU=${GPU:-0}
  [[ "$GPU" =~ ^[0-9]$ ]] || { echo "GPU must be one host GPU index, got $GPU" >&2; exit 1; }
  export STACK_GPUS=$GPU CONTAINER=reef-sao-tau2-gpu$GPU REEF_PORT=$((8920 + GPU))
  export STACK_MEMORY=${STACK_MEMORY:-200g} SAO_MAX_SAMPLE_TOKENS=${SAO_MAX_SAMPLE_TOKENS:-16384}
else
  [ -z "${GPU:-}" ] || { echo "GPU selects the card of LAYOUT=1gpu only" >&2; exit 1; }
  export CONTAINER=reef-sao-tau2-tp2 REEF_PORT=8930
  export STACK_MEMORY=${STACK_MEMORY:-160g} SAO_MAX_SAMPLE_TOKENS=${SAO_MAX_SAMPLE_TOKENS:-32768}
fi
SUFFIX=""; [ "$ALGO" = prpo ] && SUFFIX=-prpo
case "$MODE" in
  smoke)  BATCH=${BATCH:-4}; export SAO_BUDGET=${SAO_BUDGET:-48} SAO_IN_FLIGHT=${SAO_IN_FLIGHT:-4}; SUFFIX=-smoke$SUFFIX ;;
  formal) BATCH=${BATCH:-15}; EPOCHS=${EPOCHS:-20}
          [[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS must be a positive integer, got $EPOCHS" >&2; exit 1; }
          export SAO_BUDGET=${SAO_BUDGET:-$(( EPOCHS * 178 / BATCH * BATCH ))} SAO_IN_FLIGHT=${SAO_IN_FLIGHT:-15} ;;
  *) echo "mode must be smoke or formal" >&2; exit 1 ;;
esac
[[ "$BATCH" =~ ^[1-9][0-9]*$ ]] || { echo "BATCH must be a positive integer, got $BATCH" >&2; exit 1; }
[ $((SAO_BUDGET % BATCH)) = 0 ] || { echo "SAO_BUDGET $SAO_BUDGET is not a multiple of BATCH $BATCH (a sync run trains whole batches only)" >&2; exit 1; }
[ "$BATCH" = 15 ] || SUFFIX=$SUFFIX-b$BATCH
export SAO_BATCH=$BATCH
export TAG=${TAG:-tau2-qwen35-$LAYOUT$SUFFIX-sync-$(date +%Y%m%dT%H%M%S)}
export RUN_ROOT=${RUN_ROOT:-/works/yanan/reef-sao-tau2-qwen35-$LAYOUT$SUFFIX}
unset OPENAI_API_KEY OPENAI_BASE_URL OPENAI_API_BASE AZURE_OPENAI_API_KEY AZURE_API_KEY AZURE_API_BASE AZURE_OPENAI_ENDPOINT
export SAO_HOSTED_LLM=${SAO_HOSTED_LLM:-openai/Qwen/Qwen3.8-27B-FP8}
export SAO_HOSTED_API_BASE=${SAO_HOSTED_API_BASE:-http://10.225.68.16:1700/v1}
for base in ${SAO_HOSTED_API_BASE//,/ }; do
  curl -sf -m 10 -H "Authorization: Bearer ${SAO_HOSTED_API_KEY:-yyy}" "$base/models" | grep -q "\"${SAO_HOSTED_LLM#openai/}\"" \
    || { echo "$base does not serve ${SAO_HOSTED_LLM#openai/} (user simulator + judges)" >&2; exit 1; }
done
[ -x "$HERE/.venv/bin/python" ] || { echo "missing $HERE/.venv (bash tau2/setup_tau2_venv.sh)" >&2; exit 1; }
[ -x "$REPRO/.venv-driver/bin/python" ] || { echo "missing $REPRO/.venv-driver (scripts/setup_driver_venv.sh): the sidecar runs there" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null || { echo "image $IMAGE is not on this host" >&2; exit 1; }
[ -e "$RUN_ROOT/state" ] && { echo "$RUN_ROOT/state exists; a fresh run needs a fresh RUN_ROOT" >&2; exit 1; }
docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER" && { echo "container $CONTAINER exists; remove it first" >&2; exit 1; }
if [ "$LAYOUT" = 1gpu ]; then
  busy=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
else
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
fi
[ "$busy" = 0 ] || { echo "a GPU this run needs is in use; refusing to launch" >&2; exit 1; }

# The run's own config, derived from the repository file: results/ is mounted in the stack at /repro/results.
SRC_CFG=tau2/configs/serve-tau2-qwen35-$LAYOUT.yaml
RUN_CFG=$REPRO/results/tau2/$TAG/serve.yaml
mkdir -p "$(dirname "$RUN_CFG")"
cp "$REPRO/$SRC_CFG" "$RUN_CFG"
if [ "$ALGO" = prpo ]; then
  python3 "$REPRO/scripts/prpo_config.py" "$RUN_CFG" || { echo "could not write the PRPO config" >&2; exit 1; }
  export STACK_SAO_RECIPE=1   # the --sao-advantage switch lives in this checkout's recipes/sao/slime
else
  export STACK_SAO_RECIPE=0
fi
sed -i -E -e "s/^(    batch-size: )[0-9]+/\1$BATCH/" -e "s/^(    global_batch_size: )[0-9]+/\1$BATCH/" "$RUN_CFG"
[ "$(grep -cE "^    (batch-size|global_batch_size): $BATCH( |\$)" "$RUN_CFG")" = 2 ] \
  || { echo "could not set the batch size $BATCH in $RUN_CFG" >&2; exit 1; }
if [ "$MODE" = smoke ]; then   # a checkpoint every step, as the AppWorld smoke configs
  sed -i -E "s/^(    checkpoint-every-n-versions: )[0-9]+/\11/" "$RUN_CFG"
  grep -qE "^    checkpoint-every-n-versions: 1( |\$)" "$RUN_CFG" || { echo "could not set the smoke checkpoint interval" >&2; exit 1; }
fi
export CFG=/repro/results/tau2/$TAG/serve.yaml

mkdir -p "$RUN_ROOT/ops"
{
  echo "started_at=$(TZ=America/New_York date '+%FT%T%z') host=$(hostname) mode=$MODE tag=$TAG"
  echo "image=$IMAGE ($(docker image inspect -f '{{.Id}}' "$IMAGE")) cfg=$CFG cfg_source=$SRC_CFG run_root=$RUN_ROOT"
  echo "algo=$ALGO layout=$LAYOUT${STACK_GPUS:+ gpu=$STACK_GPUS} batch=$SAO_BATCH budget=$SAO_BUDGET in_flight=$SAO_IN_FLIGHT max_sample_tokens=$SAO_MAX_SAMPLE_TOKENS container=$CONTAINER port=$REEF_PORT memory=$STACK_MEMORY sao_recipe_mount=$STACK_SAO_RECIPE"
  echo "tau2=$(cat "$HERE"/.tau2-*/COMMIT) hosted_llm=$SAO_HOSTED_LLM hosted_api_base=$SAO_HOSTED_API_BASE (user simulator + NL judge + communicate judge) communicate_scorer=${SAO_COMMUNICATE_SCORER:-semantic}"
  (cd "$REPRO" && sha256sum "${CFG#/repro/}" "$SRC_CFG" tau2/run_tau2.sh tau2/stream_tau2.py tau2/tau2_common.py \
    scripts/start_stack.sh deepcoder/sidecar.py $([ "$ALGO" = prpo ] && echo scripts/prpo_config.py))
  if [ "$STACK_SAO_RECIPE" = 1 ]; then
    (cd "$REPRO/.." && sha256sum recipes/sao/slime/__init__.py recipes/sao/slime/objective.py recipes/sao/slime/echo.py)
  fi
  echo "git: $(git -C "$REPRO/.." -c safe.directory='*' rev-parse --abbrev-ref HEAD) $(git -C "$REPRO/.." -c safe.directory='*' rev-parse --short HEAD) (exp_scripts uncommitted; launch uses the code on disk)"
} | tee "$RUN_ROOT/ops/launch.txt"
setsid nohup bash "$HERE/run_tau2.sh" > "$RUN_ROOT/ops/launcher.log" 2>&1 < /dev/null &
echo $! > "$RUN_ROOT/ops/launcher.pid"
# GPU memory every 10 s while the launcher lives ("HH:MM:SS 0, MiB 1, MiB"), for the peak in the report.
setsid nohup bash -c 'while kill -0 "$1" 2>/dev/null; do echo "$(TZ=America/New_York date +%T) $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr "\n" " ")" >> "$2"; sleep 10; done' \
  _ "$(cat "$RUN_ROOT/ops/launcher.pid")" "$RUN_ROOT/ops/gpu-mem.log" > /dev/null 2>&1 < /dev/null &
echo "launcher pid $(cat "$RUN_ROOT/ops/launcher.pid"); driver log: $REPRO/results/tau2/$TAG/driver.log; stack log: $RUN_ROOT/state/reef.log"
