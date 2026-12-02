"""Check the DeepCoder grader on known programs: reference solutions must score 1, wrong programs 0.

    DEEPCODER_DATA=<dir> PYTHONPATH=exp_scripts/deepcoder exp_scripts/.venv-driver/bin/python \
        exp_scripts/deepcoder/check_grader.py [--per-subset 20] [--pool <problems.jsonl>]
    ... check_grader.py --preflight --pool <problems.jsonl>     # what deepcoder/launch.sh runs before the stack

Everything goes through deepcoder_grader.grade(), the driver's own call (forkserver verifier, the concurrency cap,
the re-grade on timeout), from a thread pool as wide as the driver's in-flight set. Completions are wrapped the
way the model answers: some prose, then the program in a fenced python block.

--pool        every pool line must name a row of the split and carry that row's question as its problem text.
--preflight   fixed cases only, every one must score as expected: hand-written correct programs for three lcbv5
              functional (call-based) problems, the dataset's reference solutions of three stdin problems
              (two primeintellect, one taco), and wrong programs and a reply without a code block (score 0).
default       the fixed cases plus, for --per-subset problems drawn per train subset (seeded): the first reference
              solution (primeintellect and taco carry them; lcbv5 does not) and a wrong program. A wrong program
              scoring 1 fails the check; a reference solution scoring 0 is reported, not failed. Expected ones:
              Python 2 programs, float outputs compared exactly, problems with several valid outputs, and every
              call-based primeintellect/taco problem (the rLLM normalization keeps no fn_name for them, so the
              verifier runs them as stdin programs; lcbv5 call-based problems keep theirs).
Exit status 0 only if every fixed case and every wrong program scored as expected.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepcoder_grader  # noqa: E402
from verifier.code_reward import extract_code_from_model  # noqa: E402

SUBSETS = {"primeintellect": (0, 16252), "taco": (16252, 23688), "lcbv5": (23688, 24287)}  # train rows

MAXIMUM_OR = '''from typing import List

class Solution:
    def maximumOr(self, nums: List[int], k: int) -> int:
        n = len(nums)
        prefix = [0] * (n + 1)
        suffix = [0] * (n + 1)
        for i in range(n):
            prefix[i + 1] = prefix[i] | nums[i]
        for i in range(n - 1, -1, -1):
            suffix[i] = suffix[i + 1] | nums[i]
        return max(prefix[i] | (nums[i] << k) | suffix[i + 1] for i in range(n))
'''
MAX_STRENGTH = '''from typing import List

class Solution:
    def maxStrength(self, nums: List[int]) -> int:
        best = None
        n = len(nums)
        for mask in range(1, 1 << n):
            product = 1
            for i in range(n):
                if mask >> i & 1:
                    product *= nums[i]
            if best is None or product > best:
                best = product
        return best
'''
SEMI_REPETITIVE = '''class Solution:
    def longestSemiRepetitiveSubstring(self, s: str) -> int:
        best = 0
        for i in range(len(s)):
            for j in range(i + 1, len(s) + 1):
                t = s[i:j]
                if sum(1 for a, b in zip(t, t[1:]) if a == b) <= 1:
                    best = max(best, j - i)
        return best
'''
WRONG_FUNCTIONAL = '''class Solution:
    def {name}(self, *args, **kwargs):
        return -123456789
'''
WRONG_STDIN = "import sys\ndata = sys.stdin.read()\nprint(-123456789)\n"

# (train row, func_name, program): lcbv5 functional problems with hand-written solutions.
FUNCTIONAL = [(23698, "maximumOr", MAXIMUM_OR), (23699, "maxStrength", MAX_STRENGTH),
              (23707, "longestSemiRepetitiveSubstring", SEMI_REPETITIVE)]
# Train rows whose first reference solution passes all hidden tests (checked 2026-12-02 on .29: 59/59, 13/13 and
# 94/94 tests). Row 0's does not: its problem accepts any order of the output, the verifier compares exactly.
PREFLIGHT_REFERENCE = [1, 1553, 16252]


def reply(program: str) -> str:
    """A model-style reply around ``program``. PrimeIntellect solutions come fenced already: unwrap them first."""
    program = extract_code_from_model(program) or program
    return f"Let me reason about the problem and write the program.\n\n```python\n{program.rstrip()}\n```\n"


def read_rows(indices: list[int], columns: list[str]) -> dict[int, dict]:
    """Rows of the split by index, reading only their row groups (the grader's table holds two columns)."""
    import pyarrow.parquet as pq

    handle = pq.ParquetFile(deepcoder_grader.split_path())
    starts, offset = [], 0
    for group in range(handle.num_row_groups):
        starts.append(offset)
        offset += handle.metadata.row_group(group).num_rows
    rows: dict[int, dict] = {}
    for idx in sorted(set(indices)):
        group = max(g for g, start in enumerate(starts) if start <= idx)
        rows[idx] = handle.read_row_group(group, columns=columns).slice(idx - starts[group], 1).to_pylist()[0]
    return rows


def check_pool(pool: Path) -> None:
    import pyarrow.parquet as pq

    questions = pq.read_table(deepcoder_grader.split_path(), columns=["question"]).column("question").to_pylist()
    if len(questions) != deepcoder_grader.EXPECTED_ROWS[deepcoder_grader.SPLIT]:
        raise SystemExit(f"the {deepcoder_grader.SPLIT} split has {len(questions)} questions")
    rows = 0
    with open(pool) as handle:
        for line in handle:
            row = json.loads(line)
            idx = row["problem_idx"]
            if not (isinstance(idx, int) and 0 <= idx < len(questions)):
                raise SystemExit(f"pool {pool}: problem_idx {idx!r} is not a row of the {deepcoder_grader.SPLIT} split")
            if row["problem"] != questions[idx]:
                raise SystemExit(f"pool {pool}: problem_idx {idx} does not carry the split's question for that row")
            rows += 1
    print(f"pool {pool}: {rows} rows, all match the {deepcoder_grader.SPLIT} split's questions", flush=True)


def fixed_cases() -> list[dict]:
    rows = read_rows([idx for idx, _, _ in FUNCTIONAL] + PREFLIGHT_REFERENCE, ["metadata", "solutions"])
    cases = []
    for idx, name, program in FUNCTIONAL:
        meta = json.loads(rows[idx]["metadata"])
        if meta.get("func_name") != name:
            raise SystemExit(f"row {idx} has func_name {meta.get('func_name')!r}, expected {name!r}")
        cases.append({"kind": "functional-correct", "idx": idx, "completion": reply(program), "expect": 1.0})
        cases.append({"kind": "functional-wrong", "idx": idx,
                      "completion": reply(WRONG_FUNCTIONAL.format(name=name)), "expect": 0.0})
    for idx in PREFLIGHT_REFERENCE:
        solution = rows[idx]["solutions"][0]
        cases.append({"kind": "stdin-reference", "idx": idx, "completion": reply(solution), "expect": 1.0})
        cases.append({"kind": "stdin-wrong", "idx": idx, "completion": reply(WRONG_STDIN), "expect": 0.0})
    cases.append({"kind": "no-code-block", "idx": PREFLIGHT_REFERENCE[0],
                  "completion": "The answer is 42.", "expect": 0.0})
    return cases


def sampled_cases(per_subset: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = {subset: sorted(rng.sample(range(lo, hi), per_subset)) for subset, (lo, hi) in SUBSETS.items()}
    rows = read_rows([idx for indices in picked.values() for idx in indices], ["solutions", "tests", "metadata"])
    cases = []
    for subset, indices in picked.items():
        for idx in indices:
            row = rows[idx]
            meta = json.loads(row["metadata"] or "{}")
            raw_tests = json.loads(row["tests"])
            call_based = bool(meta.get("func_name")) or (isinstance(raw_tests, dict) and "fn_name" in raw_tests) or (
                isinstance(raw_tests, list) and any(t.get("fn_name") or t.get("type") == "function_call"
                                                    for t in raw_tests if isinstance(t, dict)))
            style = "call" if call_based else "stdin"
            wrong = WRONG_FUNCTIONAL.format(name=meta["func_name"]) if meta.get("func_name") else WRONG_STDIN
            cases.append({"kind": f"{subset}-{style}-wrong", "idx": idx, "completion": reply(wrong), "expect": 0.0})
            if row["solutions"]:
                cases.append({"kind": f"{subset}-{style}-reference", "idx": idx,
                              "completion": reply(row["solutions"][0]), "expect": None})
    return cases


def run(cases: list[dict], workers: int) -> None:
    def one(case: dict) -> dict:
        started = time.time()
        score, grading = deepcoder_grader.grade(case["idx"], case["completion"])
        return {**case, "score": score, **grading, "seconds": round(time.time() - started, 1)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, cases))
    tally: dict[str, Counter] = defaultdict(Counter)
    bad = []
    for r in results:
        tally[r["kind"]]["n"] += 1
        tally[r["kind"]]["score1"] += int(r["score"] == 1.0)
        tally[r["kind"]]["grader_timeout"] += int(r["grader_timeout"])
        tally[r["kind"]]["regrades"] += r["timeout_regrades"]
        if r["expect"] is not None and r["score"] != r["expect"]:
            bad.append(r)
        if r["expect"] is None and r["score"] != 1.0:
            print(f"  reference solution scored 0: {r['kind']} row {r['idx']} "
                  f"(grader_timeout={r['grader_timeout']}, {r['seconds']}s)", flush=True)
    for kind in sorted(tally):
        t = tally[kind]
        print(f"{kind:34s} scored 1: {t['score1']:3d}/{t['n']:<3d} grader_timeout: {t['grader_timeout']} "
              f"regrades: {t['regrades']}", flush=True)
    seconds = [r["seconds"] for r in results]
    print(f"{len(results)} gradings, {workers} threads, cap {deepcoder_grader.GRADE_CONCURRENCY}: "
          f"max {max(seconds)}s per grading", flush=True)
    for r in bad:
        print(f"UNEXPECTED: {r['kind']} row {r['idx']} scored {r['score']}, expected {r['expect']} "
              f"(grader_timeout={r['grader_timeout']})", flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} case(s) scored against expectation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preflight", action="store_true", help="fixed cases only")
    parser.add_argument("--pool", type=Path, help="problems JSONL to check against the split")
    parser.add_argument("--per-subset", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=64, help="grading threads (the driver's in-flight width)")
    args = parser.parse_args()
    if deepcoder_grader.SPLIT != "train":
        raise SystemExit("check_grader.py checks the train split (DEEPCODER_SPLIT=train)")
    started = time.time()
    deepcoder_grader._table()
    print(f"{deepcoder_grader.SPLIT} split loaded in {time.time() - started:.0f}s", flush=True)
    if args.pool:
        check_pool(args.pool)
    cases = fixed_cases()
    if not args.preflight:
        cases += sampled_cases(args.per_subset, args.seed)
    run(cases, args.workers)
    print(f"grader check passed in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
