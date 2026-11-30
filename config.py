"""Shared configuration and CLI helpers for modelling modules."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_DATA_DIR = Path(os.environ.get("DC_DATA_DIR", "data"))
DEFAULT_OUT_DIR = Path(os.environ.get("DC_OUT_DIR", "outputs"))
DEFAULT_SEED = 42


def parse_module_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing preprocessed analysis-ready CSV tables.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory where JSON/CSV modelling outputs are written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base random seed for reproducible resampling and neural-network training.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    return args
