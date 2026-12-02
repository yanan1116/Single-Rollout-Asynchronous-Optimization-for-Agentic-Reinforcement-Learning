#!/usr/bin/env bash
# Create a local AppWorld root for training or evaluation, from the installed AppWorld (APPWORLD_VENV).
#
#   bash appworld/setup_appworld_root.sh /home/yanan/appworld-root                              # data downloaded
#   bash appworld/setup_appworld_root.sh /home/yanan/appworld-root /home/yanan/appworld-root-eval   # data copied
#
# A root holds data/ (tasks, base databases, API docs, plus our two *_scen1 evaluation splits) and .cache/tests/ (AppWorld's package tests). Every AppWorld
# server our code starts sets APPWORLD_ROOT=<root> and APPWORLD_CACHE=<root>/.cache, and refuses to start ("The
# appworld package is not fully installed") without .cache/tests/package/apps. The root must be on a local disk: NFS
# staleness SIGBUS-killed AppWorld servers (2026-09). Use one root for training and another for evaluation.
#
# The tests are unpacked first (the AppWorld CLI checks them before it downloads data), from the installed package's
# own bundle (.source/tests.bundle). `appworld install` is not called: it also unpacks the apps into the shared venv,
# whose files running servers import.
set -euo pipefail
ROOT=${1:?usage: setup_appworld_root.sh <new root> [existing root to copy data from]}
SOURCE=${2:-}
APPWORLD_VENV=${APPWORLD_VENV:-/home/yanan/agents/gitlab/tail/appworld/.venv}
PY="$APPWORLD_VENV/bin/python"
[ -x "$PY" ] || { echo "missing $PY (APPWORLD_VENV)" >&2; exit 1; }
[ -e "$ROOT/data" ] && { echo "$ROOT/data exists; nothing done" >&2; exit 1; }
mkdir -p "$ROOT"
fs=$(stat -f -c %T "$ROOT")
case "$fs" in nfs*|fuse*) echo "$ROOT is on $fs; an AppWorld root must be on a local disk" >&2; exit 1 ;; esac

APPWORLD_ROOT="$ROOT" APPWORLD_CACHE="$ROOT/.cache" "$PY" - <<'PY'
import os
import appworld
from appworld.install import PASSWORD, SALT, unpack_bundle
from appworld.common.path_store import path_store
bundle = os.path.join(os.path.dirname(appworld.__file__), ".source", "tests.bundle")
unpack_bundle(bundle_file_path=bundle, base_directory=os.path.join(path_store.cache, "tests"), password=PASSWORD, salt=SALT)
PY

if [ -n "$SOURCE" ]; then
  [ -d "$SOURCE/data/tasks" ] || { echo "$SOURCE has no data/tasks" >&2; exit 1; }
  cp -a "$SOURCE/data" "$ROOT/"
else
  APPWORLD_ROOT="$ROOT" APPWORLD_CACHE="$ROOT/.cache" "$APPWORLD_VENV/bin/appworld" download data --root "$ROOT"
fi

# The evaluation splits of our protocol (one task per scenario, eval/splits/README.md), read from data/datasets.
cp "$(dirname "$0")"/eval/splits/test_normal_scen1.txt "$(dirname "$0")"/eval/splits/test_challenge_scen1.txt "$ROOT/data/datasets/"

APPWORLD_ROOT="$ROOT" APPWORLD_CACHE="$ROOT/.cache" "$PY" -W ignore - <<'PY'
import os
from importlib.metadata import version
from appworld.cli import is_fully_installed
root = os.environ["APPWORLD_ROOT"]
tasks = len(os.listdir(os.path.join(root, "data", "tasks")))
train = sum(1 for line in open(os.path.join(root, "data", "datasets", "train.txt")) if line.strip())
if not is_fully_installed():
    raise SystemExit(f"{root}: AppWorld still reports an incomplete installation")
print(f"ready: {root} (appworld {version('appworld')}, {tasks} tasks, train {train})")
PY
