#!/usr/bin/env bash
# Build the AppWorld evaluation venv: Python 3.11 with vLLM 0.22.1 (torch 2.11.0+cu129), openai and transformers,
# pinned to requirements-eval.lock.txt (a freeze of the venv the 2026-10/11 evaluations ran in, without rLLM).
# AppWorld itself is not in this venv: the episode servers run from APPWORLD_VENV.
#
#   bash exp_scripts/appworld/eval/setup_eval_venv.sh        # creates exp_scripts/.venv-eval
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV=${EVAL_VENV:-$(cd "$HERE/../.." && pwd)/.venv-eval}
command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)" >&2; exit 1; }
[ -e "$VENV" ] && { echo "$VENV exists; remove it first to rebuild" >&2; exit 1; }
uv venv --python 3.11 "$VENV"
# --no-deps: the lock is a complete freeze; re-resolving it fails (mistral-common 1.11.7 declares numpy<2.4, the
# frozen venv has numpy 2.4.6 and ran every evaluation that way). flash-attn is skipped: it only builds from source
# against an installed torch, and the evaluation serves through vLLM, which ships its own attention kernels.
grep -v '^flash-attn==' "$HERE/requirements-eval.lock.txt" > "$VENV/requirements-eval.txt"
uv pip install --python "$VENV/bin/python" --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match --no-deps -r "$VENV/requirements-eval.txt"
"$VENV/bin/python" -c "import vllm, openai, transformers; print('vllm', vllm.__version__, 'openai', openai.__version__, 'transformers', transformers.__version__)"
echo "EVAL_PYTHON=$VENV/bin/python"
