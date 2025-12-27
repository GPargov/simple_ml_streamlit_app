from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Timing:
    seconds: float


class Timer:
    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.seconds = time.perf_counter() - self._t0


def enforce_size_guardrails(n_rows: int, n_cols: int, max_cells: int = 5_000_000):
    # cells = rows * cols. This is a pragmatic “don’t melt the laptop” guardrail.
    cells = n_rows * n_cols
    if cells > max_cells:
        raise ValueError(
            f"Dataset too large for in-app training (cells={cells:,} > {max_cells:,}). "
            "Use a batch job / Spark / Databricks for training."
        )
