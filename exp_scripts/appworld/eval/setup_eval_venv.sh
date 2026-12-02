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
uv pip install --python "$VENV/bin/python" --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match -r "$HERE/requirements-eval.lock.txt"
"$VENV/bin/python" -c "import vllm, openai, transformers; print('vllm', vllm.__version__, 'openai', openai.__version__, 'transformers', transformers.__version__)"
echo "EVAL_PYTHON=$VENV/bin/python"
