#!/usr/bin/env bash
# Create exp_scripts/.venv-driver: the host-side Python of the AppWorld, math and DeepCoder drivers and of the
# checkpoint copier. Packages: requirements-driver.txt, pinned to the versions of the venv every earlier run
# used (finqa/venv_constraints.txt is applied as constraints). Reef's own modules come from this repository.
#
#   bash exp_scripts/scripts/setup_driver_venv.sh        # once per host (the interpreter is the host's uv Python)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
VENV=${DRIVER_VENV:-$HERE/.venv-driver}
[ -e "$VENV" ] && { echo "$VENV exists; remove it first to rebuild" >&2; exit 1; }
uv venv --python 3.11.13 "$VENV"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements-driver.txt" -c "$HERE/finqa/venv_constraints.txt" \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu129
# The drivers import these exactly as at run time (reef from the repository root, tomli_w from .reef-deps).
(cd "$HERE/appworld" && PYTHONPATH="$HERE/appworld:$HERE/vendor:$HERE/..:$HERE/.reef-deps" "$VENV/bin/python" -c "
import transformers, reef_client, tomli_w
from reef.core.records_types import AgentRecord
from reef.train.processors.common import make_multi_turn_policy_trajectory
from appworld_react.episode import run_episode
print('driver imports OK, transformers', transformers.__version__)")
# DeepCoder: the vendored verifier and the packages of its graded programs and of the data setup.
(cd "$HERE/deepcoder" && PYTHONPATH="$HERE/deepcoder" "$VENV/bin/python" -c "
import numpy, pandas, pyarrow, datasets
from verifier.compatible_grader import ForkserverEvaluator, _timed_out
from verifier.prompts import SYSTEM_PROMPT
print('deepcoder imports OK, pyarrow', pyarrow.__version__, 'datasets', datasets.__version__)")
echo "ready: $VENV"
