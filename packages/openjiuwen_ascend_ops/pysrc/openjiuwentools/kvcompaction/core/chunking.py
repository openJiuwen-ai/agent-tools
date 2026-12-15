"""Chunk planning utilities.

The low-memory algorithm keeps at most one ``(query_chunk, seq_len)`` score
block on the device.  The helpers in this module translate a byte budget into
concrete chunk sizes and provide small iteration helpers.
"""

from __future__ import annotations

from typing import Iterator, Optional

DEFAULT_SCORE_BLOCK_BYTES = 64 * 1024 * 1024
DEFAULT_KEY_CHUNK_SIZE = 8192
MIN_QUERY_CHUNK = 4
MAX_QUERY_CHUNK = 1024


def plan_query_chunk(
    num_queries: int,
    seq_len: int,
    block_bytes: int,
    *,
    min_chunk: int = MIN_QUERY_CHUNK,
    max_chunk: int = MAX_QUERY_CHUNK,
) -> int:
    """Return the number of queries that fit in one fp32 score block.

    The block has shape ``(query_chunk, seq_len)`` and 4 bytes per element.
    ``block_bytes`` therefore bounds the largest temporary allocation of the
    scoring pass.  ``min_chunk`` keeps long-context blocks from degenerating
    into narrow GEMMs, and ``max_chunk`` caps the block size for short
    contexts.
    """
    if num_queries <= 0:
        raise ValueError(f"num_queries must be positive, got {num_queries}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")

    by_budget = block_bytes // max(1, seq_len * 4)
    chunk = max(min_chunk, min(max_chunk, int(by_budget)))
    return max(1, min(chunk, num_queries))


def plan_query_chunk_batched(
    batch_size: int,
    num_queries: int,
    seq_len: int,
    block_bytes: int,
    *,
    min_chunk: int = 1,
    max_chunk: int = 1024,
) -> int:
    """Query chunk for a ``(B, b, T)`` score block."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_queries <= 0:
        raise ValueError(f"num_queries must be positive, got {num_queries}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")
    by_budget = block_bytes // max(1, batch_size * seq_len * 4)
    chunk = max(min_chunk, min(max_chunk, int(by_budget)))
    return max(1, min(chunk, num_queries))


def plan_key_chunk(seq_len: int, configured: Optional[int] = None) -> int:
    """Return the number of keys processed per matmul / value accumulation."""
    if configured is not None:
        if configured <= 0:
            raise ValueError(f"key_chunk_size must be positive, got {configured}")
        return min(configured, seq_len)
    return min(DEFAULT_KEY_CHUNK_SIZE, seq_len)


def iter_ranges(total: int, chunk: int) -> Iterator[tuple[int, int]]:
    """Yield ``[start, end)`` ranges covering ``range(total)``."""
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    for start in range(0, total, chunk):
        yield start, min(start + chunk, total)
