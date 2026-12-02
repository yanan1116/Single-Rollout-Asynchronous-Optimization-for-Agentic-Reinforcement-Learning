"""DeepCoder scoring for the SAO stream driver (deepcoder/stream.py).

This is the rLLM DeepCoder verifier, unchanged (vendored in verifier/): compatible_grader's ForkserverEvaluator
around cookbooks/deepcoder's deepcoder_evaluator, which runs RewardCodeFn -> lcb_check_correctness_v2 against the
row's hidden tests. So the reward SAO trains on is the reward the rLLM PRPO and GRPO DeepCoder runs trained on, and
the prompt is the flow's own SYSTEM_PROMPT. Reward 1 only if every hidden test passes.

Ported from exp_scripts/deepcoder/deepcoder_grader.py of our Reef fork (2026-09). Changed: the imports (the
vendored verifier instead of rLLM on PYTHONPATH), the data path (DEEPCODER_DATA/<split>.parquet, written by
setup_data.py, instead of the rLLM registry under RLLM_HOME), DEEPCODER_SPLIT (train by default; test for an
evaluation), the table holds only the two columns RewardCodeFn reads (data_source, ground_truth: 30 GB resident
for all columns, measured 2026-12-02), and question() and the registry loader _rows() are gone (nothing calls
them; check_grader.py reads the other columns itself). grade() is unchanged.

The one addition over rLLM is a bounded re-grade on a verifier TIMEOUT. On .24 the CPU grader stalls under
concurrency, and a timeout there scores working code 0. Under GRPO those rollouts were dropped from the group;
SAO has no group to drop from, so the driver re-grades instead (the GRPO run measured ~96% of timeouts clearing on
a re-grade). A rollout still timing out after the re-grades scores 0 like any other failure and is flagged in
the records.

Memory (measured 2026-09-23 on .24). The first formal run held every train row as Python objects (34.7 GB
resident) and graded all 128 in-flight completions at once; parsing hidden tests of up to 153 MiB per task drove
the driver to 221 GB and Ray's memory monitor killed the training workers at 95%. So grade() reads ONE row from an
Arrow table of the split's parquet, and at most GRADE_CONCURRENCY (DEEPCODER_GRADE_CONCURRENCY, default 16)
completions are graded at a time. Generation keeps its full concurrency; grading takes seconds against a minute
of generation, so the cap costs no throughput.
"""

from __future__ import annotations

import functools
import os
import threading
from pathlib import Path
from types import SimpleNamespace

from verifier.compatible_grader import ForkserverEvaluator, _timed_out
from verifier.prompts import SYSTEM_PROMPT  # re-exported for the driver

__all__ = ["SYSTEM_PROMPT", "grade", "EXPECTED_ROWS"]

TIMEOUT_REGRADES = 2
GRADE_CONCURRENCY = int(os.environ.get("DEEPCODER_GRADE_CONCURRENCY", "16"))
EXPECTED_ROWS = {"train": 24287, "test": 687}
SPLIT = os.environ.get("DEEPCODER_SPLIT", "train")
GRADE_COLUMNS = ["data_source", "ground_truth"]  # everything RewardCodeFn reads from a row
_grade_slots = threading.BoundedSemaphore(GRADE_CONCURRENCY)
_evaluator: ForkserverEvaluator | None = None
_evaluator_lock = threading.Lock()


def split_path() -> Path:
    if SPLIT not in EXPECTED_ROWS:
        raise SystemExit(f"DEEPCODER_SPLIT must be one of {sorted(EXPECTED_ROWS)}, got {SPLIT!r}")
    home = os.environ.get("DEEPCODER_DATA")
    if not home:
        raise SystemExit("DEEPCODER_DATA must point at the directory deepcoder/setup_data.py wrote")
    return Path(home) / f"{SPLIT}.parquet"


@functools.lru_cache(maxsize=1)
def _table():
    """The split's grading columns as an Arrow table: column buffers, not 24k Python dicts."""
    import pyarrow.parquet as pq

    path = split_path()
    table = pq.read_table(path, columns=GRADE_COLUMNS, memory_map=True)
    if table.num_rows != EXPECTED_ROWS[SPLIT]:
        raise SystemExit(f"{path} has {table.num_rows} rows, expected {EXPECTED_ROWS[SPLIT]}")
    return table


def _row(problem_idx: int) -> dict:
    return _table().slice(problem_idx, 1).to_pylist()[0]


def grade(problem_idx: int, completion: str) -> tuple[float, dict]:
    """Score one completion against problem ``problem_idx``'s hidden tests."""
    global _evaluator
    with _evaluator_lock:
        if _evaluator is None:
            _evaluator = ForkserverEvaluator(drop_timeouts=False)
    episode = SimpleNamespace(artifacts={"answer": completion})
    regrades = 0
    with _grade_slots:
        row = _row(problem_idx)
        while True:
            out = _evaluator.evaluate(row, episode)
            timed_out = bool(_timed_out(getattr(out, "metadata", None)))
            if out.is_correct or not timed_out or regrades >= TIMEOUT_REGRADES:
                break
            regrades += 1
        del row
    correct = bool(out.is_correct)
    return (1.0 if correct else 0.0), {"grader_timeout": timed_out and not correct, "timeout_regrades": regrades}
