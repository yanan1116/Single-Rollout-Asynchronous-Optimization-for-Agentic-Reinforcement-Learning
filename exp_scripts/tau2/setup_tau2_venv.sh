#!/usr/bin/env bash
# Create the tau2 line's Python (exp_scripts/tau2/.venv) and its pinned copy of tau2-bench (exp_scripts/tau2/.tau2-<commit>).
#
#   bash exp_scripts/tau2/setup_tau2_venv.sh        # once; ~/agents is shared by the hosts, so one build serves all
#
# Source: the tau2-bench checkout TAU2_SRC (default /home/yanan/agents/tau2-bench, the user's checkout; read only) at
# commit TAU2_COMMIT (default d9222900, upstream main of 2026-12-07). The script never touches that checkout: it
# exports the commit's tracked files with `git archive` (so local edits or a later pull do not leak in), installs
# the package from the export (not editable), and the drivers point TAU2_DATA_DIR at the export's data/.
# Exported: src/, pyproject.toml, README.md, LICENSE and data/tau2 without results/ (577 MB of leaderboard runs).
# The other packages are the ones the drivers need next to tau2: the tokenizer that counts prompt tokens
# (versions of requirements-driver.txt) and tomli_w (Reef's record code, imported from this repository).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TAU2_SRC=${TAU2_SRC:-/home/yanan/agents/tau2-bench}
TAU2_COMMIT=${TAU2_COMMIT:-d9222900}
VENV=${TAU2_VENV:-$HERE/.venv}
[ -e "$VENV" ] && { echo "$VENV exists; remove it first to rebuild" >&2; exit 1; }
full=$(git -C "$TAU2_SRC" rev-parse --verify "$TAU2_COMMIT^{commit}") || { echo "$TAU2_SRC has no commit $TAU2_COMMIT" >&2; exit 1; }
EXPORT=$HERE/.tau2-${full:0:8}
if [ ! -e "$EXPORT/pyproject.toml" ]; then
  mkdir -p "$EXPORT"
  git -C "$TAU2_SRC" archive "$full" -- src pyproject.toml README.md LICENSE \
      data/tau2/benchmarks data/tau2/domains data/tau2/judge_catalog data/tau2/multilingual \
      data/tau2/multilingual_extensions data/tau2/task_subsets data/tau2/voice_design \
    | tar -x -C "$EXPORT"
  echo "$full" > "$EXPORT/COMMIT"
fi
[ "$(cat "$EXPORT/COMMIT")" = "$full" ] || { echo "$EXPORT holds $(cat "$EXPORT/COMMIT"), not $full" >&2; exit 1; }
uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" "$EXPORT" \
  transformers==5.5.4 tokenizers==0.22.2 jinja2==3.1.6 huggingface-hub==1.28.0 safetensors==0.8.0 tomli_w
# The driver's imports exactly as at run time: tau2 from the venv with the export's data, reef from the repository
# root, reef_client from vendor/.
(cd "$HERE" && TAU2_DATA_DIR="$EXPORT/data" PYTHONPATH="$HERE:$HERE/../vendor:$HERE/../.." "$VENV/bin/python" -c "
import importlib.metadata, json, transformers, tomli_w, reef_client, litellm
from reef.core.records_types import AgentRecord
from reef.train.processors.common import make_multi_turn_policy_trajectory
from tau2.registry import registry
from tau2.runner.build import build_text_orchestrator
counts = {}
for domain in ('airline', 'retail', 'telecom'):
    tasks = registry.get_tasks_loader(domain)()
    split = json.load(open('$EXPORT/data/tau2/domains/%s/split_tasks.json' % domain))
    ids = {t.id for t in tasks}
    assert set(split['train']) <= ids and set(split['test']) <= ids, domain
    counts[domain] = (len(split['train']), len(split['test']))
print('tau2 imports OK; train/test per domain', counts, 'litellm', importlib.metadata.version('litellm'))")
echo "ready: $VENV (tau2 $full, data $EXPORT/data)"
