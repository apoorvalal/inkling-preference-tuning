"""Input layout shared by the XPU and CUDA workers."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
INPUTS = (
    Path(os.environ.get("INKLING_INPUTS", PROJECT / "inputs")).expanduser().resolve()
)
INKLING = INPUTS / "inkling"
DOLLY = INPUTS / "databricks-dolly-15k.jsonl"
HH = INPUTS / "datasets" / "hh-rlhf"
DISTILBERT = INPUTS / "distilbert"
MODERN = INPUTS / "modernbert"
