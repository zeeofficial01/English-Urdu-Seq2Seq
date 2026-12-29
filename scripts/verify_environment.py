#!/usr/bin/env python3
"""Verify the project-local Python environment for English-Urdu NMT.

Run from anywhere with:
    .venv/bin/python scripts/verify_environment.py
"""

from __future__ import annotations

import importlib
import platform
import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = PROJECT_ROOT / ".venv"

# (distribution name, import name used for the smoke test)
DISTRIBUTIONS = [
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("scikit-learn", "sklearn"),
    ("nltk", "nltk"),
    ("sacrebleu", "sacrebleu"),
    ("tqdm", "tqdm"),
    ("PyYAML", "yaml"),
    ("jupyter", "jupyter_core"),
]


def main() -> int:
    failures: list[str] = []

    print("=== English-Urdu Seq2Seq environment verification ===")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {platform.python_version()}")

    actual_prefix = Path(sys.prefix).resolve()
    local_venv = actual_prefix == VENV_DIR.resolve()
    print(f"Active virtualenv : {actual_prefix}")
    print(f"Project-local venv: {local_venv}")

    if sys.version_info[:2] != (3, 12):
        failures.append(f"Expected Python 3.12, found {platform.python_version()}")
    if not local_venv:
        failures.append(f"Interpreter is not using {VENV_DIR}")
    if Path(sys.executable).parent.resolve() != (VENV_DIR / "bin").resolve():
        failures.append(f"Expected interpreter under {VENV_DIR / 'bin'}")

    print("\nInstalled packages:")
    for distribution, module in DISTRIBUTIONS:
        try:
            importlib.import_module(module)
            pkg_version = metadata.version(distribution)
        except Exception as exc:  # pragma: no cover - failure path for reporting
            failures.append(f"{distribution}: {exc}")
            print(f"  [FAIL] {distribution:<12} {exc}")
        else:
            print(f"  [ OK ] {distribution:<12} {pkg_version}")

    import torch

    cuda_available = torch.cuda.is_available()
    cuda_build = torch.version.cuda
    cpu_available = True
    result: torch.Tensor | None = None
    try:
        tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        result = tensor @ tensor
        cpu_available = result.device.type == "cpu" and tuple(result.shape) == (2, 2)
    except Exception as exc:  # pragma: no cover - failure path for reporting
        cpu_available = False
        failures.append(f"CPU tensor operation failed: {exc}")

    print("\nPyTorch / CPU:")
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  CUDA build      : {cuda_build}")
    print(f"  CUDA available  : {cuda_available}")
    print(f"  CPU available   : {cpu_available}")
    print(f"  CPU threads     : {torch.get_num_threads()}")
    print(f"  CPU matmul test : {result.tolist() if result is not None else 'FAILED'}")

    if cuda_build is not None:
        failures.append(f"Expected CPU-only PyTorch, but torch.version.cuda={cuda_build!r}")
    if cuda_available:
        failures.append("CUDA is unexpectedly available")
    if not cpu_available:
        failures.append("CPU tensor operation failed")

    import numpy as np
    import pandas as pd

    print("\nNumPy / Pandas:")
    print(f"  NumPy version   : {np.__version__}")
    print(f"  Pandas version  : {pd.__version__}")
    print(f"  NumPy test      : {np.arange(3).tolist()}")
    print(f"  Pandas test     : {int(pd.Series([1, 2, 3]).sum())}")

    gpu_tokens = ("nvidia", "triton", "cudnn", "nccl", "tensorrt", "xformers")
    gpu_packages = sorted(
        name
        for name in (dist.metadata.get("Name") or "" for dist in metadata.distributions())
        if any(token in name.lower() for token in gpu_tokens)
    )
    print(f"\nGPU-related packages: {gpu_packages or 'none'}")
    if gpu_packages:
        failures.append(f"Unexpected GPU-related packages installed: {gpu_packages}")

    print()
    if failures:
        print("RESULT: FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("RESULT: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
