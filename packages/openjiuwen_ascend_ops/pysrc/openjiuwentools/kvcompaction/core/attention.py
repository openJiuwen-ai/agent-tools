"""Blocked attention primitives used by the compactor.

All functions in this module are pure ``torch`` and avoid materialising an
``(num_queries, seq_len)`` score matrix.  The largest temporary is a single
score block of shape ``(query_chunk, seq_len)`` in ``float32``.
"""

from __future__ import annotations

from typing import Optional

import torch

from .chunking import iter_ranges

# ---------------------------------------------------------------------------
# Attention bias handling
# ---------------------------------------------------------------------------


def _validate_bias_values(bias: torch.Tensor) -> None:
    """Reject NaN, +Inf and rows where every key is masked with ``-inf``."""
    if bool(torch.isnan(bias).any().item()):
        raise ValueError("attention_bias contains NaN values")
    if bool(torch.isposinf(bias).any().item()):
        raise ValueError("attention_bias contains +Inf values")
    if bias.ndim == 1:
        all_masked = torch.isneginf(bias).all()
    else:
        all_masked = torch.isneginf(bias).all(dim=-1).any()
    if bool(all_masked.item()):
        raise ValueError("attention_bias contains an all -inf row that masks every key")


def prepare_attention_bias(
    bias: Optional[torch.Tensor],
    num_queries: int,
    seq_len: int,
    *,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Validate an additive attention bias and move it to ``device``/fp32.

    Accepted shapes (``n`` = number of queries, ``T`` = sequence length):

    * ``(T,)``      -- shared by all queries
    * ``(1, T)``    -- shared by all queries
    * ``(n, T)``    -- full per-query bias (caller already pays ``O(nT)``)
    * ``(n, 1)``    -- per-query scalar bias
    * ``(1, 1)``    -- constant bias shared by all queries and keys
    """
    if bias is None:
        return None
    if not isinstance(bias, torch.Tensor):
        raise TypeError(f"attention_bias must be a torch.Tensor or None, got {type(bias)!r}")

    if bias.ndim == 1:
        if bias.numel() != seq_len:
            raise ValueError(f"1-D attention_bias must have length seq_len={seq_len}, got {bias.numel()}")
    elif bias.ndim == 2:
        rows, cols = bias.shape
        if cols not in (1, seq_len):
            raise ValueError(f"2-D attention_bias must have shape (n, {seq_len}) or (n, 1), got {tuple(bias.shape)}")
        if rows not in (1, num_queries):
            raise ValueError(f"2-D attention_bias must have 1 or n={num_queries} rows, got {tuple(bias.shape)}")
    else:
        raise ValueError(f"attention_bias must be 1-D or 2-D, got {bias.ndim}-D")

    if bias.device != device or bias.dtype != torch.float32:
        bias = bias.to(device=device, dtype=torch.float32)
    _validate_bias_values(bias)
    return bias


def bias_slice(
    bias: Optional[torch.Tensor],
    query_start: int,
    query_end: int,
    key_start: int,
    key_end: int,
) -> Optional[torch.Tensor]:
    """Return the bias part covering a score block, broadcastable to ``(b, T)``."""
    if bias is None:
        return None
    if bias.ndim == 1:
        return bias[key_start:key_end]
    if bias.shape[1] == 1:
        if bias.shape[0] == 1:
            return bias
        return bias[query_start:query_end, :]
    if bias.shape[0] == 1:
        return bias[:, key_start:key_end]
    return bias[query_start:query_end, key_start:key_end]


def bias_for_selected(
    bias: Optional[torch.Tensor],
    query_start: int,
    query_end: int,
    indices: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Return the bias of the *selected keys* for one query block.

    The returned tensor is broadcastable to ``(b, t)``:
    ``(t,)`` for a shared bias, ``(b, 1)`` for a per-query scalar bias, and
    ``(b, t)`` for a full per-query bias.
    """
    if bias is None:
        return None
    if bias.ndim == 1:
        return bias.index_select(0, indices)
    if bias.shape[1] == 1:
        if bias.shape[0] == 1:
            return bias
        return bias[query_start:query_end, :]
    if bias.shape[0] == 1:
        return bias[0].index_select(0, indices)
    return bias[query_start:query_end].index_select(1, indices)


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------


def _promote_fp16(tensor: torch.Tensor) -> torch.Tensor:
    """Cast fp16 matmul operands to fp32 before multiplying to avoid overflow."""
    return tensor.to(torch.float32) if tensor.dtype == torch.float16 else tensor


@torch.no_grad()
def scaled_scores(
    queries: torch.Tensor,
    keys: torch.Tensor,
    inv_sqrt_head_dim: float,
) -> torch.Tensor:
    """Return ``(queries @ keys.T) * inv_sqrt_head_dim`` in ``float32``.

    ``float16`` operands are promoted to ``float32`` before the matmul so the
    dot products cannot overflow to ``inf``.  Other dtypes multiply in the
    model dtype and are then upcast for scaling and softmax.
    """
    if queries.dtype == torch.float16 or keys.dtype == torch.float16:
        scores = _promote_fp16(queries) @ _promote_fp16(keys).T
    else:
        scores = (queries @ keys.T).to(torch.float32)
    return scores.mul_(inv_sqrt_head_dim)


@torch.no_grad()
def scaled_scores_batched(
    queries: torch.Tensor,
    keys: torch.Tensor,
    inv_sqrt_head_dim: float,
) -> torch.Tensor:
    """Batched counterpart of :func:`scaled_scores` for ``(B, n, d)`` inputs."""
    if queries.shape[0] != keys.shape[0] or queries.shape[2] != keys.shape[2]:
        raise ValueError(
            f"queries and keys must share batch and head_dim, got {tuple(queries.shape)} and {tuple(keys.shape)}"
        )
    if queries.dtype == torch.float16 or keys.dtype == torch.float16:
        scores = torch.bmm(_promote_fp16(queries), _promote_fp16(keys).transpose(1, 2))
    else:
        scores = torch.bmm(queries, keys.transpose(1, 2)).to(torch.float32)
    return scores.mul_(inv_sqrt_head_dim)


@torch.no_grad()
def score_block_into(
    out: torch.Tensor,
    queries: torch.Tensor,
    keys: torch.Tensor,
    inv_sqrt_head_dim: float,
    *,
    key_chunk_size: int,
    query_offset: int = 0,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill ``out`` with scaled query-key scores for one query block.

    Parameters
    ----------
    out:
        Pre-allocated ``(query_block, seq_len)`` ``float32`` tensor.
    queries:
        ``(query_block, head_dim)`` tensor in the model dtype.
    keys:
        ``(seq_len, head_dim)`` tensor in the model dtype.
    inv_sqrt_head_dim:
        ``head_dim ** -0.5`` scaling factor.
    key_chunk_size:
        Number of keys per matmul.
    query_offset:
        Offset of ``queries`` inside the full query matrix (needed for
        per-query attention biases).
    bias:
        Optional attention bias (see :func:`prepare_attention_bias`).

    Returns
    -------
    torch.Tensor
        ``out`` (returned for convenience).

    """
    seq_len = keys.shape[0]
    query_block = queries.shape[0]
    if out.shape != (query_block, seq_len):
        raise ValueError(f"score block must have shape {(query_block, seq_len)}, got {tuple(out.shape)}")
    if out.dtype != torch.float32:
        raise ValueError(f"score block must be float32, got {out.dtype}")

    queries_for_scores = _promote_fp16(queries)
    for key_start, key_end in iter_ranges(seq_len, key_chunk_size):
        out[:, key_start:key_end] = scaled_scores(
            queries_for_scores,
            keys[key_start:key_end],
            inv_sqrt_head_dim,
        )

        part = bias_slice(bias, query_offset, query_offset + query_block, key_start, key_end)
        if part is not None:
            out[:, key_start:key_end].add_(part)

    return out


# ---------------------------------------------------------------------------
# Key-score accumulation
# ---------------------------------------------------------------------------


class KeyScoreAccumulator:
    """Accumulate per-key attention statistics over query blocks.

    Supported modes:

    * ``"rms"``  -- ``sqrt(mean_q attention[q, k] ** 2)``
    * ``"mean"`` -- ``mean_q attention[q, k]``
    * ``"max"``  -- ``max_q attention[q, k]``

    For the two sum-based modes a Kahan compensated accumulator keeps the
    per-block reduction accurate across queries.
    """

    _VALID_MODES = ("mean", "rms", "max")

    def __init__(
        self,
        mode: str,
        seq_len: int,
        *,
        device: torch.device,
        compensated: bool = True,
    ):
        if mode not in self._VALID_MODES:
            raise ValueError(f"mode must be one of {self._VALID_MODES}, got {mode!r}")
        self.mode = mode
        self.seq_len = int(seq_len)
        self.compensated = bool(compensated and mode != "max")
        self.acc = torch.zeros(self.seq_len, dtype=torch.float32, device=device)
        if mode == "max":
            self.acc.fill_(float("-inf"))
        self.comp = torch.zeros(self.seq_len, dtype=torch.float32, device=device) if self.compensated else None

    @torch.no_grad()
    def update(self, weights: torch.Tensor) -> None:
        """Add the contribution of one query block.

        Parameters
        ----------
        weights:
            Normalised attention weights of shape ``(query_block, seq_len)``
            in ``float32``.

        """
        if weights.ndim != 2 or weights.shape[1] != self.seq_len:
            raise ValueError(f"weights must have shape (b, {self.seq_len}), got {tuple(weights.shape)}")
        if self.mode == "rms":
            block = (weights * weights).sum(dim=0)
        elif self.mode == "mean":
            block = weights.sum(dim=0)
        else:
            block = weights.max(dim=0).values
            self.acc = torch.maximum(self.acc, block)
            return

        if self.comp is None:
            self.acc += block
            return
        # Kahan compensated summation.
        y = block - self.comp
        t = self.acc + y
        self.comp = (t - self.acc) - y
        self.acc = t

    @torch.no_grad()
    def finalize(self, num_queries: int) -> torch.Tensor:
        """Return the per-key score vector of shape ``(seq_len,)``."""
        if num_queries <= 0:
            raise ValueError(f"num_queries must be positive, got {num_queries}")
        if self.mode == "rms":
            return torch.sqrt(self.acc / num_queries)
        if self.mode == "mean":
            return self.acc / num_queries
        return self.acc


# ---------------------------------------------------------------------------
# Value accumulation / evaluation helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def weighted_values(
    weights: torch.Tensor,
    values: torch.Tensor,
    *,
    max_cast_bytes: int = 32 * 1024 * 1024,
) -> torch.Tensor:
    """Compute ``weights @ values.float()`` with bounded temporary memory.

    ``weights`` is ``(b, seq_len)`` in fp32 and ``values`` is
    ``(seq_len, head_dim)`` in the model dtype.  Small value tensors are cast
    once; large ones are processed in key chunks to cap the fp32 temporary at
    roughly ``max_cast_bytes``.
    """
    if values.dtype == torch.float32:
        return weights @ values
    seq_len, head_dim = values.shape
    if seq_len * head_dim * 4 <= max_cast_bytes:
        return weights @ values.to(torch.float32)

    out = torch.zeros((weights.shape[0], head_dim), dtype=torch.float32, device=weights.device)
    chunk = max(1, int(max_cast_bytes // max(1, head_dim * 4)))
    for start, end in iter_ranges(seq_len, chunk):
        out += weights[:, start:end] @ values[start:end].to(torch.float32)
    return out


@torch.no_grad()
def blockwise_softmax_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    query_chunk_size: int,
    key_chunk_size: int,
    attention_bias: Optional[torch.Tensor] = None,
    value_cast_bytes: int = 32 * 1024 * 1024,
) -> torch.Tensor:
    """Compute standard attention output with bounded memory.

    Used by tests to evaluate a compacted cache without allocating the full
    score matrix.
    """
    if queries.ndim != 2 or keys.ndim != 2 or values.ndim != 2:
        raise ValueError("queries, keys and values must be 2-D")
    if keys.shape != values.shape:
        raise ValueError(f"keys and values must have the same shape, got {tuple(keys.shape)} and {tuple(values.shape)}")
    if keys.shape[1] != queries.shape[1]:
        raise ValueError(f"head_dim mismatch: queries {queries.shape[1]} vs keys {keys.shape[1]}")

    num_queries = queries.shape[0]
    seq_len = keys.shape[0]
    head_dim = keys.shape[1]
    inv_sqrt_d = float(head_dim) ** -0.5
    out = torch.empty((num_queries, head_dim), dtype=torch.float32, device=queries.device)

    for query_start, query_end in iter_ranges(num_queries, query_chunk_size):
        block = torch.empty((query_end - query_start, seq_len), dtype=torch.float32, device=queries.device)
        score_block_into(
            block,
            queries[query_start:query_end],
            keys,
            inv_sqrt_d,
            key_chunk_size=key_chunk_size,
            query_offset=query_start,
            bias=attention_bias,
        )
        block.sub_(block.amax(dim=1, keepdim=True)).exp_()
        block.div_(block.sum(dim=1, keepdim=True))
        out[query_start:query_end] = weighted_values(block, values, max_cast_bytes=value_cast_bytes)
    return out


@torch.no_grad()
def blockwise_compacted_attention(
    queries: torch.Tensor,
    compacted_keys: torch.Tensor,
    beta: torch.Tensor,
    compacted_values: torch.Tensor,
    *,
    query_chunk_size: int,
) -> torch.Tensor:
    """Attention output of a compacted cache (``softmax(q C1^T / sqrt(d) + beta) C2``)."""
    if compacted_keys.shape != compacted_values.shape:
        raise ValueError(
            "compacted keys and values must have the same shape, "
            f"got {tuple(compacted_keys.shape)} and {tuple(compacted_values.shape)}"
        )
    if beta.ndim != 1 or beta.shape[0] != compacted_keys.shape[0]:
        raise ValueError(f"beta must have shape ({compacted_keys.shape[0]},), got {tuple(beta.shape)}")
    num_queries = queries.shape[0]
    head_dim = compacted_keys.shape[1]
    inv_sqrt_d = float(head_dim) ** -0.5
    beta32 = beta.to(torch.float32)
    out = torch.empty((num_queries, head_dim), dtype=torch.float32, device=queries.device)

    for query_start, query_end in iter_ranges(num_queries, query_chunk_size):
        scores = scaled_scores(queries[query_start:query_end], compacted_keys, inv_sqrt_d).add_(beta32[None, :])
        scores.sub_(scores.amax(dim=1, keepdim=True)).exp_()
        scores.div_(scores.sum(dim=1, keepdim=True))
        out[query_start:query_end] = scores @ compacted_values.to(torch.float32)
    return out


# ---------------------------------------------------------------------------
# Batched (multi-head) variants
# ---------------------------------------------------------------------------


def prepare_attention_bias_batched(
    bias: Optional[torch.Tensor],
    batch: int,
    num_queries: int,
    seq_len: int,
    *,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Validate a per-head attention bias.

    Accepted shapes (``B`` = number of heads):

    * ``(B, T)``
    * ``(B, 1, T)``
    * ``(B, n, T)``
    * ``(B, n, 1)``
    * ``(B, 1, 1)``
    """
    if bias is None:
        return None
    if not isinstance(bias, torch.Tensor):
        raise TypeError(f"attention_bias must be a torch.Tensor or None, got {type(bias)!r}")

    if bias.ndim == 2:
        if bias.shape[0] != batch or bias.shape[1] != seq_len:
            raise ValueError(f"2-D attention_bias must have shape ({batch}, {seq_len}), got {tuple(bias.shape)}")
    elif bias.ndim == 3:
        rows, cols = bias.shape[0], bias.shape[2]
        if rows != batch or cols not in (1, seq_len):
            raise ValueError(
                f"3-D attention_bias must have shape ({batch}, n or 1, {seq_len} or 1), got {tuple(bias.shape)}"
            )
        if bias.shape[1] not in (1, num_queries):
            raise ValueError(f"attention_bias query dimension must be 1 or n={num_queries}, got {bias.shape[1]}")
    else:
        raise ValueError(f"attention_bias must be 2-D or 3-D, got {bias.ndim}-D")

    if bias.device != device or bias.dtype != torch.float32:
        bias = bias.to(device=device, dtype=torch.float32)
    _validate_bias_values(bias)
    return bias


def bias_slice_batched(
    bias: Optional[torch.Tensor],
    query_start: int,
    query_end: int,
    key_start: int,
    key_end: int,
) -> Optional[torch.Tensor]:
    """Return the bias part for a score block, broadcastable to ``(B, b, T)``."""
    if bias is None:
        return None
    if bias.ndim == 2:
        return bias[:, key_start:key_end].unsqueeze(1)
    if bias.shape[1] == 1 and bias.shape[2] == 1:
        return bias
    if bias.shape[1] == 1:
        return bias[:, :, key_start:key_end]
    if bias.shape[2] == 1:
        return bias[:, query_start:query_end, :]
    return bias[:, query_start:query_end, key_start:key_end]


def bias_for_selected_batched(
    bias: Optional[torch.Tensor],
    query_start: int,
    query_end: int,
    indices: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Return the selected-key bias, broadcastable to ``(B, b, t)``."""
    if bias is None:
        return None
    if bias.ndim == 2:
        return torch.gather(bias, 1, indices).unsqueeze(1)
    if bias.shape[1] == 1 and bias.shape[2] == 1:
        return bias
    if bias.shape[1] == 1:
        return torch.gather(bias[:, 0, :], 1, indices).unsqueeze(1)
    if bias.shape[2] == 1:
        return bias[:, query_start:query_end, :]
    block = bias[:, query_start:query_end, :]
    gather_index = indices[:, None, :].expand(-1, query_end - query_start, -1)
    return torch.gather(block, 2, gather_index)


def validate_selected_bias(
    bias: Optional[torch.Tensor],
    indices: torch.Tensor,
    *,
    num_queries: int,
    query_chunk_size: int,
) -> None:
    """Raise when a query's selected keys are all masked by ``-inf`` bias.

    Pooling key scores can spread a neighbour's score onto a masked position,
    so top-k may select keys that carry ``-inf`` bias for every query.  This
    check rejects such a selection before it can poison the beta solve.
    """
    if bias is None:
        return
    for query_start, query_end in iter_ranges(num_queries, query_chunk_size):
        part = bias_for_selected(bias, query_start, query_end, indices)
        rows = part if part.ndim == 2 else part.unsqueeze(0).expand(query_end - query_start, -1)
        if bool(torch.isneginf(rows).all(dim=1).any().item()):
            raise ValueError(
                "attention_bias masks every selected key for at least one query; "
                "adjust the mask/pooling settings or increase target_size"
            )


def validate_selected_bias_batched(
    bias: Optional[torch.Tensor],
    indices: torch.Tensor,
    *,
    num_queries: int,
    query_chunk_size: int,
) -> None:
    """Batched counterpart of :func:`validate_selected_bias`."""
    if bias is None:
        return
    batch, target = indices.shape
    for query_start, query_end in iter_ranges(num_queries, query_chunk_size):
        part = bias_for_selected_batched(bias, query_start, query_end, indices)
        rows = part.expand(batch, query_end - query_start, target)
        if bool(torch.isneginf(rows).all(dim=2).any().item()):
            raise ValueError(
                "attention_bias masks every selected key for at least one query; "
                "adjust the mask/pooling settings or increase target_size"
            )


@torch.no_grad()
def score_block_into_batched(
    out: torch.Tensor,
    queries: torch.Tensor,
    keys: torch.Tensor,
    inv_sqrt_head_dim: float,
    *,
    key_chunk_size: int,
    query_offset: int = 0,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill ``(B, b, T)`` scores for a block of heads and queries."""
    batch, query_block, _ = queries.shape
    seq_len = keys.shape[1]
    if out.shape != (batch, query_block, seq_len):
        raise ValueError(f"score block must have shape {(batch, query_block, seq_len)}, got {tuple(out.shape)}")
    if out.dtype != torch.float32:
        raise ValueError(f"score block must be float32, got {out.dtype}")

    queries_for_scores = _promote_fp16(queries)
    for key_start, key_end in iter_ranges(seq_len, key_chunk_size):
        out[:, :, key_start:key_end] = scaled_scores_batched(
            queries_for_scores,
            keys[:, key_start:key_end, :],
            inv_sqrt_head_dim,
        )
        part = bias_slice_batched(bias, query_offset, query_offset + query_block, key_start, key_end)
        if part is not None:
            out[:, :, key_start:key_end].add_(part)
    return out


class BatchedKeyScoreAccumulator:
    """Per-head key-score accumulator of shape ``(B, T)``."""

    _VALID_MODES = ("mean", "rms", "max")

    def __init__(
        self,
        mode: str,
        batch: int,
        seq_len: int,
        *,
        device: torch.device,
        compensated: bool = True,
    ):
        if mode not in self._VALID_MODES:
            raise ValueError(f"mode must be one of {self._VALID_MODES}, got {mode!r}")
        self.mode = mode
        self.seq_len = int(seq_len)
        self.batch = int(batch)
        self.compensated = bool(compensated and mode != "max")
        self.acc = torch.zeros((self.batch, self.seq_len), dtype=torch.float32, device=device)
        if mode == "max":
            self.acc.fill_(float("-inf"))
        self.comp = (
            torch.zeros((self.batch, self.seq_len), dtype=torch.float32, device=device) if self.compensated else None
        )

    @torch.no_grad()
    def update(self, weights: torch.Tensor) -> None:
        if weights.ndim != 3 or weights.shape[0] != self.batch or weights.shape[2] != self.seq_len:
            raise ValueError(f"weights must have shape ({self.batch}, b, {self.seq_len}), got {tuple(weights.shape)}")
        if self.mode == "rms":
            block = (weights * weights).sum(dim=1)
        elif self.mode == "mean":
            block = weights.sum(dim=1)
        else:
            block = weights.max(dim=1).values
            self.acc = torch.maximum(self.acc, block)
            return

        if self.comp is None:
            self.acc += block
            return
        y = block - self.comp
        t = self.acc + y
        self.comp = (t - self.acc) - y
        self.acc = t

    @torch.no_grad()
    def finalize(self, num_queries: int) -> torch.Tensor:
        if num_queries <= 0:
            raise ValueError(f"num_queries must be positive, got {num_queries}")
        if self.mode == "rms":
            return torch.sqrt(self.acc / num_queries)
        if self.mode == "mean":
            return self.acc / num_queries
        return self.acc


@torch.no_grad()
def weighted_values_batched(
    weights: torch.Tensor,
    values: torch.Tensor,
    *,
    max_cast_bytes: int = 32 * 1024 * 1024,
) -> torch.Tensor:
    """Compute ``bmm(weights, values.float())`` with bounded fp32 temporaries."""
    if values.dtype == torch.float32:
        return torch.bmm(weights, values)
    batch, seq_len, head_dim = values.shape
    if batch * seq_len * head_dim * 4 <= max_cast_bytes:
        return torch.bmm(weights, values.to(torch.float32)).to(torch.float32)
    out = torch.zeros(
        (batch, weights.shape[1], head_dim),
        dtype=torch.float32,
        device=weights.device,
    )
    chunk = max(1, int(max_cast_bytes // max(1, batch * head_dim * 4)))
    for start, end in iter_ranges(seq_len, chunk):
        out += torch.bmm(weights[:, :, start:end], values[:, start:end, :].to(torch.float32))
    return out


@torch.no_grad()
def blockwise_softmax_attention_batched(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    query_chunk_size: int,
    key_chunk_size: int,
    attention_bias: Optional[torch.Tensor] = None,
    value_cast_bytes: int = 32 * 1024 * 1024,
) -> torch.Tensor:
    """Compute standard attention output for ``(B, n, d)`` queries with bounded memory."""
    if queries.ndim != 3 or keys.ndim != 3 or values.ndim != 3:
        raise ValueError("queries, keys and values must be 3-D")
    batch, num_queries, head_dim = queries.shape
    seq_len = keys.shape[1]
    if keys.shape != values.shape or keys.shape[2] != head_dim:
        raise ValueError("keys/values must both be (B, T, d)")
    inv_sqrt_d = float(head_dim) ** -0.5
    out = torch.empty((batch, num_queries, head_dim), dtype=torch.float32, device=queries.device)
    for query_start, query_end in iter_ranges(num_queries, query_chunk_size):
        block = torch.empty(
            (batch, query_end - query_start, seq_len),
            dtype=torch.float32,
            device=queries.device,
        )
        score_block_into_batched(
            block,
            queries[:, query_start:query_end, :],
            keys,
            inv_sqrt_d,
            key_chunk_size=key_chunk_size,
            query_offset=query_start,
            bias=attention_bias,
        )
        block.sub_(block.amax(dim=2, keepdim=True)).exp_()
        block.div_(block.sum(dim=2, keepdim=True))
        out[:, query_start:query_end, :] = weighted_values_batched(block, values, max_cast_bytes=value_cast_bytes)
    return out


@torch.no_grad()
def blockwise_compacted_attention_batched(
    queries: torch.Tensor,
    compacted_keys: torch.Tensor,
    beta: torch.Tensor,
    compacted_values: torch.Tensor,
    *,
    query_chunk_size: int,
) -> torch.Tensor:
    """Batched output of a compacted cache."""
    if compacted_keys.shape != compacted_values.shape:
        raise ValueError("compacted keys and values must have the same shape")
    if beta.shape != (compacted_keys.shape[0], compacted_keys.shape[1]):
        raise ValueError(
            f"beta must have shape {(compacted_keys.shape[0], compacted_keys.shape[1])}, got {tuple(beta.shape)}"
        )
    batch, num_queries, head_dim = queries.shape
    inv_sqrt_d = float(head_dim) ** -0.5
    beta32 = beta.to(torch.float32)
    out = torch.empty((batch, num_queries, head_dim), dtype=torch.float32, device=queries.device)
    for query_start, query_end in iter_ranges(num_queries, query_chunk_size):
        scores = scaled_scores_batched(
            queries[:, query_start:query_end, :],
            compacted_keys,
            inv_sqrt_d,
        ).add_(beta32[:, None, :])
        scores.sub_(scores.amax(dim=2, keepdim=True)).exp_()
        scores.div_(scores.sum(dim=2, keepdim=True))
        out[:, query_start:query_end, :] = torch.bmm(scores, compacted_values.to(torch.float32))
    return out
