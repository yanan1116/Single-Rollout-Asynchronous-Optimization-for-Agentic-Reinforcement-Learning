"""MODE=sync driver for a run that continues a crashed sync run: sync_stream.py with a skipped prefix.

A continuation (math/launch.sh RESUME_FROM=<crashed run> RESUME_STEP=<N>) starts a new Reef stack whose actor
resumes from the crashed run's step-N adapter slot (LoRA weights, fp32 main parameters, Adam moments and schedule
position; launch.sh copies the snapshot). The data must resume too: this driver is sync_stream.py unchanged except
that the seeded problem order (stream.py's problem_order with SAO_SEED) drops its first SAO_SKIP_BATCHES x
SAO_BATCH problems, so the continuation's batch k is the crashed run's batch SAO_SKIP_BATCHES + k. SAO_BUDGET is
the continuation's own budget (the remaining batches x SAO_BATCH). Record positions (records/stream.jsonl,
driver.log) count from 0 in the continuation; add SAO_SKIP_BATCHES x SAO_BATCH for the position in the full order.

problem_order is deterministic in (pool, SAO_SEED, budget) and extends epoch by epoch, so a longer budget never
changes a shorter one's prefix: order(skip + budget)[skip:] is exactly the crashed run's remaining order.
"""

from __future__ import annotations

import os

import start_stream
import sync_stream

SKIP_BATCHES = int(os.environ.get("SAO_SKIP_BATCHES", "0"))


def load_stream_skipping() -> dict:
    stream = load_stream()
    full_order, batch = stream["problem_order"], stream["BATCH"]
    skip = SKIP_BATCHES * batch

    def problem_order(problems: list[dict], budget: int) -> list[dict]:
        order = full_order(problems, skip + budget)
        if len(order) != skip + budget:
            raise SystemExit(f"sync_stream_resume: the order has {len(order)} problems, expected {skip + budget}")
        return order[skip:]

    stream["problem_order"] = problem_order
    print(f"sync_stream_resume: skipping the first {SKIP_BATCHES} batches ({skip} problems) of the order", flush=True)
    return stream


load_stream = start_stream.load_stream

if __name__ == "__main__":
    if SKIP_BATCHES < 1:
        raise SystemExit("sync_stream_resume: SAO_SKIP_BATCHES must be a positive number of batches")
    start_stream.load_stream = load_stream_skipping  # sync_stream.main() calls start_stream.load_stream()
    sync_stream.main()
