"""Process-level guards for this machine (Intel Mac, macOS 12).

XGBoost ships LLVM libomp and PyTorch ships Intel libiomp5. Loaded in the same
process, multi-threaded PyTorch ops segfault (exit 139). Neither import order
nor KMP_DUPLICATE_LIB_OK fixes it reliably.

Rule: XGBoost scripts never import torch, GNN scripts never import xgboost.
Both write results to outputs/results.csv, so comparisons still live in one table.

Call the matching guard at the top of every experiment script.
"""
import sys


def xgboost_only() -> None:
    """Call at the top of XGBoost scripts."""
    if sys.modules.get("torch") is not None:
        raise RuntimeError(
            "torch is already imported. XGBoost + PyTorch in one process crashes "
            "on this machine. Run XGBoost in its own script (see src/runtime.py)."
        )
    sys.modules["torch"] = None  # any later `import torch` fails loudly


def torch_only() -> None:
    """Call at the top of GNN scripts."""
    if sys.modules.get("xgboost") is not None:
        raise RuntimeError(
            "xgboost is already imported. XGBoost + PyTorch in one process crashes "
            "on this machine. Run the GNN in its own script (see src/runtime.py)."
        )
    sys.modules["xgboost"] = None  # any later `import xgboost` fails loudly
