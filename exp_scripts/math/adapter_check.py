"""Smoke check of a run's kept LoRA adapters: the weights move from step to step and the B matrices are non-zero.

  python3 adapter_check.py <run_dir>/adapters          (inside the reef image: needs torch + safetensors)

For every adapters/step_N it prints the global L2 norm of the lora_B tensors (zero at initialization) and of the
lora_A tensors, and the L2 norm of the change of all tensors against the previous kept step. Early steps may
legitimately repeat (SAO's critic-only warm-up steps leave the actor alone, and Megatron's first optimizer step
runs at lr 0), so it exits 1 only when the last step equals the one before it or its B norm is zero.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def norms(path: Path) -> tuple[dict[str, torch.Tensor], float, float]:
    tensors = {k: v.float() for k, v in load_file(str(path / "adapter_model.safetensors")).items()}
    nonfinite = [k for k, v in tensors.items() if not torch.isfinite(v).all()]
    if nonfinite:
        raise ValueError(f"{path.name}: {len(nonfinite)} tensors hold NaN/Inf, e.g. {nonfinite[0]}")
    b = sum(float(v.pow(2).sum()) for k, v in tensors.items() if "lora_B" in k) ** 0.5
    a = sum(float(v.pow(2).sum()) for k, v in tensors.items() if "lora_A" in k) ** 0.5
    return tensors, a, b


def main() -> None:
    root = Path(sys.argv[1])
    steps = sorted((p for p in root.glob("step_*") if p.is_dir()), key=lambda p: int(p.name.split("_")[1]))
    if not steps:
        raise SystemExit(f"no step_* adapters under {root}")
    previous = None
    failures = []
    for path in steps:
        try:
            tensors, a, b = norms(path)
        except ValueError as error:
            failures.append(str(error))
            print(f"{path.name}: NON-FINITE", flush=True)
            previous = None
            continue
        largest = max(float(v.abs().max()) for v in tensors.values())
        delta = None
        if previous is not None:
            if set(previous) != set(tensors):
                failures.append(f"{path.name}: tensor names differ from the previous step")
            else:
                delta = sum(float((tensors[k] - previous[k]).pow(2).sum()) for k in tensors) ** 0.5
                if delta == 0.0 and path is steps[-1]:
                    failures.append(f"{path.name}: identical to the previous step")
        print(f"{path.name}: tensors={len(tensors)} |A|={a:.4f} |B|={b:.6f} max|w|={largest:.4f} "
              f"|delta vs previous|={'-' if delta is None else f'{delta:.6f}'}", flush=True)
        previous = tensors
    if not failures and norms(steps[-1])[2] == 0.0:
        failures.append(f"{steps[-1].name}: every lora_B tensor is zero (the adapter is the base model)")
    if failures:
        print("FAIL: " + "; ".join(failures))
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()
