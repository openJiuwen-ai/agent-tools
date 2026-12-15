"""Low-memory KV cache compaction algorithms and utilities.

This package implements Attention-Matching style KV cache compaction with a
memory footprint that is independent of the product of the number of queries
and the context length.  It runs on Ascend NPUs (through ``torch_npu``), CUDA
GPUs and CPUs with the same code path.

Public API
----------
``AMHighestAttentionKeys``
    Low-memory implementation of the paper's ``AM-HighestAttnKeys`` algorithm.
``AMHighestAttentionKeysConfig``
    Configuration object for the algorithm.
``am_highest_attention_keys``
    Functional wrapper with the same defaults as the class.
``BatchedAMHighestAttentionKeys``
    Multi-head batched variant for ``(B, T, d)`` inputs.
``CompactionResult`` / ``BatchedCompactionResult``
    Structured results returned by the compaction methods.
``BaseCompactionAlgorithm``
    Base interface for single-head algorithms.

Example::

>>> from openjiuwentools.kvcompaction import AMHighestAttentionKeys
>>> algo = AMHighestAttentionKeys()          # AM-HighestAttnKeys defaults
>>> result = algo.compact(keys, values, queries, target_size=512)
>>> result.keys, result.beta, result.values, result.indices
"""

from .algorithms.am_highest_attention_keys import (
    AMHighestAttentionKeys,
    AMHighestAttentionKeysConfig,
    am_highest_attention_keys,
)
from .algorithms.base import (
    BaseCompactionAlgorithm,
    BatchedCompactionResult,
    CompactionResult,
)
from .algorithms.batched_am_highest_attention_keys import BatchedAMHighestAttentionKeys

__all__ = [
    "AMHighestAttentionKeys",
    "AMHighestAttentionKeysConfig",
    "BatchedAMHighestAttentionKeys",
    "BatchedCompactionResult",
    "am_highest_attention_keys",
    "BaseCompactionAlgorithm",
    "CompactionResult",
]

__version__ = "0.1.0"
