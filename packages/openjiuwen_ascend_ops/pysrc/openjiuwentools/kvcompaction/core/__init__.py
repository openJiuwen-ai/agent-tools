"""Core primitives for low-memory KV cache compaction."""

from .chunking import (
    DEFAULT_KEY_CHUNK_SIZE,
    DEFAULT_SCORE_BLOCK_BYTES,
    iter_ranges,
    plan_key_chunk,
    plan_query_chunk,
)
from .solvers import BatchedLinearSolveInfo, solve_linear_system_batched

__all__ = [
    "BatchedLinearSolveInfo",
    "DEFAULT_KEY_CHUNK_SIZE",
    "DEFAULT_SCORE_BLOCK_BYTES",
    "iter_ranges",
    "plan_key_chunk",
    "plan_query_chunk",
    "solve_linear_system_batched",
]
