"""Build the DeepCoder data directory: train/test parquet with the hidden tests, and the problems JSONL.

    exp_scripts/.venv-driver/bin/python exp_scripts/deepcoder/setup_data.py [DATA_DIR]   # default /home/yanan/reef-sao/deepcoder-data

Downloads agentica-org/DeepCoder-Preview-Dataset (pinned revision, into the Hugging Face hub cache) and normalizes
it exactly as cookbooks/deepcoder/prepare_deepcoder_data.py of our rllm repository (commit ce22f908) did for every
rLLM and SAO DeepCoder run: the same five subsets in the same order, _normalize_tests and _preprocess copied byte
for byte, map with writer_batch_size 10 and num_proc 16. Train is primeintellect + taco + lcbv5 (24,287 rows),
test is codeforces + lcbv5 (687 rows); a different count stops the script. The parquet writer options are those of
exp_scripts/deepcoder-run/prepare_full.py (row groups of 32 rows, no dictionary, 1 MiB pages): the hidden tests
of some problems exceed Arrow's 2 GB page limit otherwise.

Written to DATA_DIR (local disk, outside git; deepcoder/launch.sh reads DEEPCODER_DATA):
  train.parquet, test.parquet   every column of the normalized rows (question, ground_truth, data_source, ...);
                                deepcoder_grader.py reads row ``problem_idx`` of the split for its hidden tests
  train_problems.jsonl, test_problems.jsonl   one line per row: problem_idx (= parquet row), problem (= the row's
                                question, the user message), subset; the driver's SAO_PROBLEMS
  manifest.json                 revision, row counts per subset, sha256 of every file
The datasets library's own Arrow cache goes to DATA_DIR/.hf-datasets-cache and is removed at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verifier.prompts import fetch_live_code_bench_system_prompt  # noqa: E402  (no third-party imports)

REPO = "agentica-org/DeepCoder-Preview-Dataset"
REVISION = "177913a7bd43791646ef6a43645caa3c871ab3db"  # the snapshot the 2026-09 rLLM/SAO DeepCoder runs used
TRAIN_SUBSETS = ("primeintellect", "taco", "lcbv5")
TEST_SUBSETS = ("codeforces", "lcbv5")
EXPECTED = {"train": 24287, "test": 687}
DEFAULT_DIR = "/home/yanan/reef-sao/deepcoder-data"
WRITE_BATCH = 256
PARQUET_OPTIONS = {"use_dictionary": False, "data_page_size": 1024 * 1024}  # + row_group_size 32 per write
ROW_GROUP = 32


# --- copied byte for byte from cookbooks/deepcoder/prepare_deepcoder_data.py (rllm ce22f908) ---------------------
def _normalize_tests(tests_raw):
    """Normalize the various Deepcoder test schemas into a flat list of dicts.

    - Codeforces / LiveCodeBench: already a list of {input, output, testtype}.
    - TACO / APPS: a dict {"inputs": [...], "outputs": [...]}.
    """
    if isinstance(tests_raw, str):
        tests = json.loads(tests_raw)
    else:
        tests = tests_raw
    if isinstance(tests, dict) and "inputs" in tests and "outputs" in tests:
        return [{"input": i, "output": o, "testtype": "stdin_stdout"} for i, o in zip(tests["inputs"], tests["outputs"], strict=False)]
    if isinstance(tests, list):
        return tests
    return [tests] if tests else []


def _preprocess(example: dict, idx: int) -> dict:
    starter_code = example.get("starter_code", "") or ""
    question = fetch_live_code_bench_system_prompt(example["problem"], starter_code or None)

    metadata = example.get("metadata", {}) or {}
    tests = _normalize_tests(example.get("tests"))

    for t in tests:
        if t.get("testtype") == "functional" and metadata.get("func_name") is not None:
            t["metadata"] = {"func_name": str(metadata["func_name"])}
        else:
            t["metadata"] = {"func_name": None}

    return {
        "uid": f"deepcoder_{idx}",
        "index": idx,
        "question": question,
        "ground_truth": json.dumps(tests),
        "data_source": "livecodebench",
        "starter_code": starter_code,
        "metadata": json.dumps(metadata),
    }
# --- end of the copy -----------------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(load_dataset, concatenate_datasets, split: str, subsets: tuple[str, ...]):
    parts = [load_dataset(REPO, name=name, split=split, revision=REVISION) for name in subsets]
    return concatenate_datasets(parts), [(name, len(part)) for name, part in zip(subsets, parts)]


def write_split(ds, out_dir: Path, split: str, sizes: list[tuple[str, int]]) -> None:
    import pyarrow.parquet as pq

    subset_of = [name for name, count in sizes for _ in range(count)]
    if len(subset_of) != len(ds):
        raise SystemExit(f"{split}: subset sizes {sizes} do not add up to {len(ds)} rows")
    parquet_tmp = out_dir / f".{split}.parquet.tmp"
    jsonl_tmp = out_dir / f".{split}_problems.jsonl.tmp"
    writer = None
    position = 0
    with open(jsonl_tmp, "w") as problems:
        for batch in ds.with_format("arrow").iter(batch_size=WRITE_BATCH):
            if writer is None:
                writer = pq.ParquetWriter(parquet_tmp, batch.schema, **PARQUET_OPTIONS)
            writer.write_table(batch, row_group_size=ROW_GROUP)
            for index, question in zip(batch.column("index").to_pylist(), batch.column("question").to_pylist()):
                if index != position:
                    raise SystemExit(f"{split}: row {position} has index {index}")
                problems.write(json.dumps({"problem_idx": position, "problem": question,
                                           "subset": subset_of[position]}) + "\n")
                position += 1
    writer.close()
    if position != EXPECTED[split]:
        raise SystemExit(f"{split}: wrote {position} rows, expected {EXPECTED[split]}")
    parquet_tmp.rename(out_dir / f"{split}.parquet")
    jsonl_tmp.rename(out_dir / f"{split}_problems.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", nargs="?", default=os.environ.get("DEEPCODER_DATA", DEFAULT_DIR))
    parser.add_argument("--num-proc", type=int, default=16, help="datasets.map workers (the source's 16)")
    args = parser.parse_args()
    out_dir = Path(args.data_dir).resolve()
    repository = HERE.parents[1]
    if out_dir.is_relative_to(repository) or str(out_dir).startswith("/home/yanan/agents/"):
        raise SystemExit(f"{out_dir} is inside the repository or on the NFS tree; use the training host's local disk")
    done = [name for name in ("train.parquet", "test.parquet", "manifest.json") if (out_dir / name).exists()]
    if done:
        raise SystemExit(f"{out_dir} already holds {done}; remove them to rebuild")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / ".hf-datasets-cache"
    os.environ["HF_DATASETS_CACHE"] = str(cache)  # before importing datasets

    from datasets import concatenate_datasets, load_dataset  # noqa: E402


    started = time.time()
    manifest: dict = {"repo": REPO, "revision": REVISION, "built": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                      "source": "cookbooks/deepcoder/prepare_deepcoder_data.py (rllm ce22f908)", "splits": {}}
    for split, subsets in (("train", TRAIN_SUBSETS), ("test", TEST_SUBSETS)):
        ds, sizes = load_split(load_dataset, concatenate_datasets, split, subsets)
        if len(ds) != EXPECTED[split]:
            raise SystemExit(f"{split}: {len(ds)} rows from {sizes}, expected {EXPECTED[split]}")
        ds = ds.map(_preprocess, with_indices=True, writer_batch_size=10, num_proc=args.num_proc)
        write_split(ds, out_dir, split, sizes)
        manifest["splits"][split] = {"rows": len(ds), "subsets": dict(sizes), "columns": ds.column_names}
        print(f"{split}: {len(ds)} rows {dict(sizes)} ({time.time() - started:.0f}s)", flush=True)
        del ds
    shutil.rmtree(cache, ignore_errors=True)
    manifest["sha256"] = {name: sha256(out_dir / name) for name in
                          ("train.parquet", "test.parquet", "train_problems.jsonl", "test_problems.jsonl")}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out_dir} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
