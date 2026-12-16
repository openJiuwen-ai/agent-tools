"""Base types for per-(layer, head) KV cache compaction algorithms."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch


def resolve_target_size(target_size: Any, seq_len: int) -> Tuple[int, bool]:
    """Validate ``target_size`` and clamp it to ``seq_len``.

    Returns the effective target size and whether clamping was needed.
    """
    if isinstance(target_size, bool) or not isinstance(target_size, (int, float)):
        raise TypeError(f"target_size must be an int, got {type(target_size)!r}")
    if isinstance(target_size, float) and (not math.isfinite(target_size) or not target_size.is_integer()):
        raise ValueError(f"target_size must be an integer, got {target_size}")
    target = int(target_size)
    if target < 0:
        raise ValueError(f"target_size must be non-negative, got {target_size}")
    return min(target, seq_len), target > seq_len


def _validate_cache_dtypes(
    keys: torch.Tensor,
    values: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    if keys.dtype != values.dtype:
        raise ValueError(f"keys/values dtype mismatch: {keys.dtype} vs {values.dtype}")
    if beta.dtype != keys.dtype:
        raise ValueError(f"beta dtype must match keys dtype ({keys.dtype}), got {beta.dtype}")


def _validate_indices(
    indices: torch.Tensor,
    expected_shape: Tuple[int, ...],
    seq_len: int,
    *,
    check_indices: bool,
) -> None:
    if indices.shape != expected_shape:
        raise ValueError(f"indices must have shape {expected_shape}, got {tuple(indices.shape)}")
    if indices.dtype != torch.long:
        raise ValueError(f"indices must have dtype int64, got {indices.dtype}")
    if check_indices and indices.numel() > 0:
        min_index = int(indices.min().item())
        max_index = int(indices.max().item())
        if min_index < 0 or max_index >= seq_len:
            raise ValueError(f"indices must be in [0, {seq_len}), got [{min_index}, {max_index}]")


@dataclass
class CompactionResult:
    """Container for a compacted ``(layer, head)`` cache slice.

    Attributes
    ----------
    keys:
        Compacted keys ``C1`` of shape ``(t, head_dim)``.
    beta:
        Additive log-bias ``beta`` of shape ``(t,)`` in the model dtype.
    values:
        Compacted values ``C2`` of shape ``(t, head_dim)`` in the model dtype.
    indices:
        Selected source positions as an ``int64`` tensor of shape ``(t,)`` on
        the same device as the inputs.  Kept as a tensor so downstream code can
        gather without a host synchronisation.
    stats:
        Optional diagnostics (chunk sizes, solver mode, workspace estimate).

    """

    keys: torch.Tensor
    beta: torch.Tensor
    values: torch.Tensor
    indices: torch.Tensor
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def target_size(self) -> int:
        return int(self.keys.shape[0])

    def indices_list(self) -> List[int]:
        """Return selected positions as a Python list (host synchronisation)."""
        return [int(i) for i in self.indices.detach().cpu().tolist()]

    def validate(self, seq_len: int, head_dim: int, *, check_indices: bool = False) -> None:
        """Validate tensor shapes/dtypes for a cache slice of the given size.

        ``check_indices`` additionally verifies that every index is in
        ``[0, seq_len)``.  It is disabled by default because the check forces
        a device synchronisation.
        """
        if self.keys.ndim != 2:
            raise ValueError(f"keys must be 2-D, got {tuple(self.keys.shape)}")
        t = self.keys.shape[0]
        if self.keys.shape != (t, head_dim):
            raise ValueError(f"keys must have shape ({t}, {head_dim}), got {tuple(self.keys.shape)}")
        if self.values.shape != (t, head_dim):
            raise ValueError(f"values must have shape ({t}, {head_dim}), got {tuple(self.values.shape)}")
        if self.beta.shape != (t,):
            raise ValueError(f"beta must have shape ({t},), got {tuple(self.beta.shape)}")
        _validate_indices(self.indices, (t,), seq_len, check_indices=check_indices)
        _validate_cache_dtypes(self.keys, self.values, self.beta)


@dataclass
class BatchedCompactionResult:
    """Container for a batched (multi-head) compaction result.

    Attributes
    ----------
    keys:
        ``C1`` of shape ``(B, t, head_dim)``.
    beta:
        ``(B, t)`` in the model dtype.
    values:
        ``C2`` of shape ``(B, t, head_dim)``.
    indices:
        Selected source positions ``(B, t)`` (int64, on the input device).
    stats:
        Diagnostics, including per-head solver convergence information.

    """

    keys: torch.Tensor
    beta: torch.Tensor
    values: torch.Tensor
    indices: torch.Tensor
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.keys.shape[0])

    @property
    def target_size(self) -> int:
        return int(self.keys.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.keys.shape[2])

    def validate(self, seq_len: int, head_dim: int, *, check_indices: bool = False) -> None:
        if self.keys.ndim != 3:
            raise ValueError(f"batched keys must be 3-D, got {tuple(self.keys.shape)}")
        batch, target, dim = self.keys.shape
        if dim != head_dim:
            raise ValueError(f"head_dim mismatch: expected {head_dim}, got {dim}")
        if self.values.shape != self.keys.shape:
            raise ValueError(f"values must match keys {tuple(self.keys.shape)}, got {tuple(self.values.shape)}")
        if self.beta.shape != (batch, target):
            raise ValueError(f"beta must have shape {(batch, target)}, got {tuple(self.beta.shape)}")
        _validate_indices(
            self.indices,
            (batch, target),
            seq_len,
            check_indices=check_indices,
        )
        _validate_cache_dtypes(self.keys, self.values, self.beta)


class BaseCompactionAlgorithm(ABC):
    """Interface for algorithms operating on one ``(layer, head)`` slice.

    Implementations receive ``(seq_len, head_dim)`` keys/values and
    ``(num_queries, head_dim)`` query vectors, and return a smaller cache of
    ``target_size`` entries.
    """

    @staticmethod
    @abstractmethod
    def name() -> str:
        """Human-readable algorithm name used for logging."""

    @abstractmethod
    def compact(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
        target_size: int,
        attention_bias: Optional[torch.Tensor] = None,
    ) -> CompactionResult:
        """Compact one cache slice.

        Parameters
        ----------
        keys, values:
            ``(seq_len, head_dim)`` source cache in the model dtype.
        queries:
            ``(num_queries, head_dim)`` training queries in the model dtype.
        target_size:
            Number of entries in the compacted cache.
        attention_bias:
            Optional additive bias applied to the *source* attention scores.
            See ``prepare_attention_bias``.

        Returns
        -------
        CompactionResult

        """

    def compute_compacted_cache(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
        target_size: int,
        attention_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        """Return ``(C1, beta, C2, indices)`` with indices as a Python list."""
        result = self.compact(keys, values, queries, target_size, attention_bias=attention_bias)
        return result.keys, result.beta, result.values, result.indices_list()
