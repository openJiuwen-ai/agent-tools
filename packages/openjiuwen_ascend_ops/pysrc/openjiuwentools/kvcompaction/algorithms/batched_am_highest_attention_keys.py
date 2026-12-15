"""Batched (multi-head) implementation of ``AM-HighestAttnKeys``.

This is the batched counterpart of :class:`AMHighestAttentionKeys`.  It
compacts ``B`` independent ``(seq_len, head_dim)`` cache slices in one call:

    keys    (B, T, d)  -> C1     (B, t, d)
    values  (B, T, d)  -> C2     (B, t, d)
    queries (B, n, d)  -> beta   (B, t)
                         indices(B, t)

The batch dimension is normally the KV-head dimension of one layer.  All
heads in a batch must share the same ``T``, ``n`` and ``t``.  Heterogeneous
per-head targets are a scheduling concern handled before compaction (group by
``t`` or pad the Gram with an identity block); they are intentionally not part
of this kernel.

The implementation uses ``torch.bmm`` for scoring and
``solve_linear_system_batched`` for the dense solves.  With
``linear_solver="cg"`` the entire solve stays on the input device.

On Ascend NPUs the Gram update switches from batched ``baddbmm`` to a per-head
``addmm`` loop at target sizes ``>= 1024``; the batched CG matvec uses a
per-head ``matmul`` at ``t >= 4096`` (see ``core.solvers``).
"""

from __future__ import annotations

import logging
from dataclasses import fields, replace
from typing import Any, Dict, Optional

import torch
from torch.nn import functional

from ..core.attention import (
    BatchedKeyScoreAccumulator,
    bias_for_selected_batched,
    prepare_attention_bias_batched,
    scaled_scores_batched,
    score_block_into_batched,
    validate_selected_bias_batched,
    weighted_values_batched,
)
from ..core.chunking import iter_ranges, plan_key_chunk, plan_query_chunk_batched
from ..core.solvers import (
    check_finite,
    nnls_from_gram_batched,
    solve_linear_system_batched,
    spectral_norm_sq_from_gram_batched,
)
from .am_highest_attention_keys import AMHighestAttentionKeysConfig
from .base import BatchedCompactionResult, resolve_target_size

logger = logging.getLogger(__name__)

# Per-head ``addmm`` Gram accumulation threshold on Ascend NPUs.
_PER_HEAD_GRAM_MIN_TARGET = 1024

# Very long contexts make the byte-budgeted chunk tiny (``B*T*4`` grows with
# ``T``), which turns the score matmul into a launch-bound sequence of narrow
# GEMMs.  Keep at least this many queries per head so the matmul stays wide;
# the byte budget remains a soft cap for long contexts.
_MIN_SCORE_QUERY_CHUNK = 64


def _accumulate_gram(
    gram: torch.Tensor,
    block: torch.Tensor,
    *,
    per_head: Optional[bool] = None,
) -> None:
    """Add ``block^T block`` to every head of ``gram``.

    ``gram`` is ``(B, t, t)`` and ``block`` is ``(B, q, t)``, both fp32.
    ``per_head`` overrides the automatic backend choice (used by tests).
    """
    if per_head is None:
        per_head = gram.device.type == "npu" and gram.shape[0] > 1 and gram.shape[1] >= _PER_HEAD_GRAM_MIN_TARGET
    if per_head:
        for head in range(gram.shape[0]):
            gram[head].addmm_(block[head].T, block[head])
    else:
        gram.baddbmm_(block.transpose(1, 2), block)


class BatchedAMHighestAttentionKeys:
    """Batched AM-HighestAttnKeys for a set of independent heads.

    The configuration object is shared with the single-head implementation.
    ``solver_strategy="materialized"`` is not supported in the batched class:
    the batched path always operates on per-head Gram matrices
    (``normal_eq``), which is the low-memory representation.

    ``score_block_bytes`` is the budget for the **whole** batched score
    block ``(B, b, T)``.  The budget is a soft cap: at least
    ``_MIN_SCORE_QUERY_CHUNK`` queries per head are always processed so that
    very long contexts do not degenerate into thousands of narrow GEMMs.
    """

    def __init__(
        self,
        config: Optional[AMHighestAttentionKeysConfig] = None,
        **overrides: Any,
    ):
        if config is None:
            config = AMHighestAttentionKeysConfig()
        elif not isinstance(config, AMHighestAttentionKeysConfig):
            raise TypeError(f"config must be an AMHighestAttentionKeysConfig instance, got {type(config)!r}")
        if overrides:
            allowed = {field.name for field in fields(AMHighestAttentionKeysConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"Unknown configuration options: {sorted(unknown)}. Valid options: {sorted(allowed)}")
            config = replace(config, **overrides)
        if config.solver_strategy == "materialized":
            raise ValueError(
                "BatchedAMHighestAttentionKeys supports solver_strategy='auto' or "
                "'normal_eq' only; the batched path always uses per-head Gram matrices."
            )
        self.config = config

    @staticmethod
    def name() -> str:
        return "BatchedAM-HighestAttnKeys"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compact(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
        target_size: int,
        attention_bias: Optional[torch.Tensor] = None,
    ) -> BatchedCompactionResult:
        """Compact a batch of cache slices with a shared target size ``t``."""
        self._validate_inputs(keys, values, queries)
        cfg = self.config

        batch, seq_len, head_dim = keys.shape
        num_queries = queries.shape[1]
        target, target_clamped = resolve_target_size(target_size, seq_len)
        if target_clamped:
            logger.warning(
                "target_size=%d exceeds seq_len=%d; clamping to seq_len",
                int(target_size),
                seq_len,
            )
        if num_queries < target:
            needs_beta_gram = cfg.beta_method == "nnls"
            needs_c2_gram = cfg.c2_method == "lsq" and not cfg.c2_ridge_lambda
            if cfg.linear_solver == "cg" or needs_beta_gram or needs_c2_gram:
                raise ValueError(
                    "BatchedAMHighestAttentionKeys requires num_queries >= target_size "
                    f"for the Gram path (got {num_queries} < {target}); "
                    "use AMHighestAttentionKeys for under-determined targets."
                )
        device = keys.device

        if cfg.check_finite:
            check_finite("keys", keys)
            check_finite("values", values)
            check_finite("queries", queries)

        bias = prepare_attention_bias_batched(attention_bias, batch, num_queries, seq_len, device=device)

        stats: Dict[str, Any] = {
            "algorithm": self.name(),
            "batch_size": int(batch),
            "seq_len": int(seq_len),
            "head_dim": int(head_dim),
            "num_queries": int(num_queries),
            "target_size": int(target),
            "target_size_clamped": target_clamped,
            "config": cfg.to_dict(),
        }

        if target == 0:
            stats["solver_strategy_used"] = "none"
            return BatchedCompactionResult(
                keys=keys.new_zeros((batch, 0, head_dim)),
                beta=keys.new_zeros((batch, 0)),
                values=values.new_zeros((batch, 0, head_dim)),
                indices=torch.empty((batch, 0), dtype=torch.long, device=device),
                stats=stats,
            )

        effective_block_bytes = int(cfg.score_block_bytes)
        if cfg.query_chunk_size:
            # An explicit chunk size controls every stage.
            query_chunk = int(cfg.query_chunk_size)
            solve_chunk = int(cfg.query_chunk_size)
        else:
            query_chunk = plan_query_chunk_batched(
                batch,
                num_queries,
                seq_len,
                effective_block_bytes,
                min_chunk=_MIN_SCORE_QUERY_CHUNK,
            )
            solve_chunk = plan_query_chunk_batched(batch, num_queries, target, int(cfg.solve_block_bytes))
        query_chunk = max(1, min(int(query_chunk), num_queries))
        solve_chunk = max(1, min(int(solve_chunk), num_queries))
        key_chunk = plan_key_chunk(seq_len, cfg.key_chunk_size)
        stats["query_chunk_size"] = int(query_chunk)
        stats["solve_chunk_size"] = int(solve_chunk)
        stats["key_chunk_size"] = int(key_chunk)
        stats["effective_score_block_bytes"] = int(effective_block_bytes)
        stats["effective_solve_block_bytes"] = int(cfg.solve_block_bytes)
        stats["actual_score_block_bytes"] = int(batch * query_chunk * seq_len * 4)
        stats["actual_solve_block_bytes"] = int(batch * solve_chunk * target * 4)

        need_row_stats = cfg.beta_method == "nnls"
        need_values_target = cfg.c2_method == "lsq"
        values_for_y = values
        if need_values_target and values.dtype != torch.float32 and values.numel() * 4 <= cfg.value_cast_bytes:
            values_for_y = values.to(torch.float32)
        cached_values_bytes = values_for_y.numel() * 4 if values_for_y is not values else 0

        scores, row_max, row_z, values_target = self._compute_key_scores(
            keys=keys,
            values_for_y=values_for_y,
            queries=queries,
            bias=bias,
            query_chunk=query_chunk,
            key_chunk=key_chunk,
            need_row_stats=need_row_stats,
            need_values_target=need_values_target,
        )

        if cfg.pooling is not None:
            scores = self._pool(scores)

        indices = torch.topk(scores, target, dim=1, largest=True, sorted=True).indices
        validate_selected_bias_batched(
            bias,
            indices,
            num_queries=num_queries,
            query_chunk_size=query_chunk,
        )
        gathered = indices.unsqueeze(-1).expand(-1, -1, head_dim)
        keys_selected = torch.gather(keys, 1, gathered)

        beta32 = self._compute_beta(
            queries=queries,
            keys_selected=keys_selected,
            indices=indices,
            row_max=row_max,
            row_z=row_z,
            bias=bias,
            query_chunk=solve_chunk,
            stats=stats,
        )
        beta = beta32.to(keys.dtype)

        values_compacted = self._compute_values(
            queries=queries,
            keys_selected=keys_selected,
            beta=beta,
            values=values,
            values_target=values_target,
            indices=indices,
            query_chunk=solve_chunk,
            stats=stats,
        )

        if cfg.beta_method == "zero" and cfg.c2_method == "direct":
            stats["solver_strategy_used"] = "none"
        else:
            stats["solver_strategy_used"] = "normal_eq"
        stats["estimated_workspace_bytes"] = self._estimate_workspace_bytes(
            batch=batch,
            num_queries=num_queries,
            seq_len=seq_len,
            head_dim=head_dim,
            target=target,
            query_chunk=query_chunk,
            solve_chunk=solve_chunk,
            need_row_stats=need_row_stats,
            need_values_target=need_values_target,
            cached_values_bytes=cached_values_bytes,
        )

        result = BatchedCompactionResult(
            keys=keys_selected,
            beta=beta,
            values=values_compacted,
            indices=indices.to(torch.long),
            stats=stats,
        )
        result.validate(seq_len, head_dim)
        return result

    def compute_compacted_cache(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
        target_size: int,
        attention_bias: Optional[torch.Tensor] = None,
    ):
        """Return ``(C1, beta, C2, indices)`` with batched tensors."""
        result = self.compact(keys, values, queries, target_size, attention_bias)
        return result.keys, result.beta, result.values, result.indices

    # ------------------------------------------------------------------
    # Stage 1: blocked batched scoring
    # ------------------------------------------------------------------
    def _compute_key_scores(
        self,
        *,
        keys: torch.Tensor,
        values_for_y: torch.Tensor,
        queries: torch.Tensor,
        bias: Optional[torch.Tensor],
        query_chunk: int,
        key_chunk: int,
        need_row_stats: bool,
        need_values_target: bool,
    ):
        cfg = self.config
        batch, num_queries, head_dim = queries.shape
        seq_len = keys.shape[1]
        device = keys.device
        inv_sqrt_d = float(head_dim) ** -0.5

        row_max = torch.empty((batch, num_queries), dtype=torch.float32, device=device) if need_row_stats else None
        row_z = torch.empty((batch, num_queries), dtype=torch.float32, device=device) if need_row_stats else None
        values_target = (
            torch.empty((batch, num_queries, head_dim), dtype=torch.float32, device=device)
            if need_values_target
            else None
        )

        accumulator = BatchedKeyScoreAccumulator(
            cfg.score_method,
            batch,
            seq_len,
            device=device,
            compensated=cfg.compensated_scores,
        )
        score_buffer = torch.empty((batch, query_chunk, seq_len), dtype=torch.float32, device=device)

        for query_start, query_end in iter_ranges(num_queries, query_chunk):
            block_size = query_end - query_start
            block = score_buffer[:, :block_size]
            score_block_into_batched(
                block,
                queries[:, query_start:query_end, :],
                keys,
                inv_sqrt_d,
                key_chunk_size=key_chunk,
                query_offset=query_start,
                bias=bias,
            )
            row_max_block = block.amax(dim=2)
            block.sub_(row_max_block.unsqueeze(-1)).exp_()
            row_z_block = block.sum(dim=2)
            block.div_(row_z_block.unsqueeze(-1))
            accumulator.update(block)

            if values_target is not None:
                if values_for_y.dtype == torch.float32:
                    values_target[:, query_start:query_end, :] = torch.bmm(block, values_for_y)
                else:
                    values_target[:, query_start:query_end, :] = weighted_values_batched(
                        block, values_for_y, max_cast_bytes=cfg.value_cast_bytes
                    )
            if row_max is not None and row_z is not None:
                row_max[:, query_start:query_end] = row_max_block
                row_z[:, query_start:query_end] = row_z_block
            del block, row_max_block, row_z_block

        del score_buffer
        scores = accumulator.finalize(num_queries)
        return scores, row_max, row_z, values_target

    def _pool(self, scores: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if cfg.pooling is None:
            return scores
        pooled = scores.unsqueeze(1)  # (B, 1, T)
        if cfg.pooling == "avgpool":
            pooled = functional.avg_pool1d(
                pooled,
                kernel_size=cfg.kernel_size,
                padding=cfg.kernel_size // 2,
                stride=1,
                count_include_pad=False,
            )
        else:
            pooled = functional.max_pool1d(
                pooled,
                kernel_size=cfg.kernel_size,
                padding=cfg.kernel_size // 2,
                stride=1,
            )
        return pooled.squeeze(1)

    # ------------------------------------------------------------------
    # Stage 2: beta
    # ------------------------------------------------------------------
    def _compute_beta(
        self,
        *,
        queries: torch.Tensor,
        keys_selected: torch.Tensor,
        indices: torch.Tensor,
        row_max: Optional[torch.Tensor],
        row_z: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        query_chunk: int,
        stats: Dict[str, Any],
    ) -> torch.Tensor:
        cfg = self.config
        batch, num_queries, head_dim = queries.shape
        target = keys_selected.shape[1]
        device = queries.device
        inv_sqrt_d = float(head_dim) ** -0.5

        if cfg.beta_method == "zero":
            stats["beta_solve"] = {
                "method": "zero",
                "converged": [True] * batch,
                "iterations": [0] * batch,
                "relative_residual": [0.0] * batch,
                "breakdown": [False] * batch,
                "fallback_used": [False] * batch,
            }
            return torch.zeros((batch, target), dtype=torch.float32, device=device)

        if row_max is None or row_z is None:
            raise RuntimeError("row_max and row_z are required for beta_method='nnls'")
        gram = torch.zeros((batch, target, target), dtype=torch.float32, device=device)
        rhs = torch.zeros((batch, target), dtype=torch.float32, device=device)

        for query_start, query_end in iter_ranges(num_queries, query_chunk):
            block = scaled_scores_batched(queries[:, query_start:query_end, :], keys_selected, inv_sqrt_d)
            block_bias = bias_for_selected_batched(bias, query_start, query_end, indices)
            if block_bias is not None:
                block.add_(block_bias)
            block.sub_(row_max[:, query_start:query_end].unsqueeze(-1)).exp_()
            _accumulate_gram(gram, block)
            rhs += torch.bmm(block.transpose(1, 2), row_z[:, query_start:query_end].unsqueeze(-1)).squeeze(-1)
            del block

        values, solve_info = nnls_from_gram_batched(
            gram,
            rhs,
            iterations=cfg.nnls_iters,
            lower_bound=cfg.nnls_lower_bound,
            upper_bound=cfg.nnls_upper_bound,
            power_iters=cfg.nnls_power_iters,
            linear_solver=cfg.linear_solver,
            cg_max_iters=cfg.cg_max_iters,
            cg_rtol=cfg.cg_rtol,
            cg_atol=cfg.cg_atol,
            cg_damping=cfg.cg_damping,
            cg_check_every=cfg.cg_check_every,
            cg_fallback=cfg.cg_fallback,
            return_info=True,
            label="batched beta",
        )
        stats["beta_solve"] = solve_info.to_dict()
        if not torch.isfinite(values).all():
            raise RuntimeError(
                "batched NNLS produced non-finite values; increase the lower bound or use linear_solver='direct'"
            )
        return torch.log(values.clamp_min(torch.finfo(torch.float32).tiny))

    # ------------------------------------------------------------------
    # Stage 3: C2
    # ------------------------------------------------------------------
    def _compute_values(
        self,
        *,
        queries: torch.Tensor,
        keys_selected: torch.Tensor,
        beta: torch.Tensor,
        values: torch.Tensor,
        values_target: Optional[torch.Tensor],
        indices: torch.Tensor,
        query_chunk: int,
        stats: Dict[str, Any],
    ) -> torch.Tensor:
        cfg = self.config
        batch, num_queries, head_dim = queries.shape
        target = keys_selected.shape[1]
        device = queries.device
        inv_sqrt_d = float(head_dim) ** -0.5
        beta_for_scores = beta.to(torch.float32)

        if cfg.c2_method == "direct":
            gathered = indices.unsqueeze(-1).expand(-1, -1, values.shape[2])
            stats["c2_solve"] = {
                "method": "direct_values",
                "converged": [True] * batch,
                "iterations": [0] * batch,
                "relative_residual": [0.0] * batch,
                "breakdown": [False] * batch,
                "fallback_used": [False] * batch,
            }
            return torch.gather(values, 1, gathered)

        if values_target is None:
            raise RuntimeError("values_target is required for c2_method='lsq'")
        gram = torch.zeros((batch, target, target), dtype=torch.float32, device=device)
        rhs = torch.zeros((batch, target, head_dim), dtype=torch.float32, device=device)

        for query_start, query_end in iter_ranges(num_queries, query_chunk):
            scores = scaled_scores_batched(queries[:, query_start:query_end, :], keys_selected, inv_sqrt_d)
            scores.add_(beta_for_scores.unsqueeze(1))
            design = torch.softmax(scores, dim=2)
            _accumulate_gram(gram, design)
            rhs += torch.bmm(design.transpose(1, 2), values_target[:, query_start:query_end, :])
            del scores, design

        ridge: Any = 0.0
        if cfg.c2_ridge_lambda:
            if cfg.c2_ridge_scale == "spectral":
                ridge = float(cfg.c2_ridge_lambda) * spectral_norm_sq_from_gram_batched(
                    gram, iterations=cfg.nnls_power_iters
                )
            elif cfg.c2_ridge_scale == "frobenius":
                ridge = float(cfg.c2_ridge_lambda) * gram.diagonal(dim1=1, dim2=2).sum(dim=1) / float(num_queries)
            else:
                ridge = torch.full((batch,), float(cfg.c2_ridge_lambda), dtype=torch.float32, device=device)

        solve_info = solve_linear_system_batched(
            gram,
            rhs,
            method=cfg.linear_solver,
            ridge=ridge,
            cg_max_iters=cfg.cg_max_iters,
            cg_rtol=cfg.cg_rtol,
            cg_atol=cfg.cg_atol,
            cg_damping=cfg.cg_damping,
            cg_check_every=cfg.cg_check_every,
            cg_fallback=cfg.cg_fallback,
            label="batched C2",
        )
        solution = solve_info.solution
        c2_stats = solve_info.to_dict()
        c2_stats["refinements"] = []

        if cfg.c2_refine_iters > 0 and cfg.c2_ridge_lambda == 0 and cfg.linear_solver != "cg":
            for _ in range(cfg.c2_refine_iters):
                correction = torch.zeros_like(solution)
                for query_start, query_end in iter_ranges(num_queries, query_chunk):
                    scores = scaled_scores_batched(queries[:, query_start:query_end, :], keys_selected, inv_sqrt_d)
                    scores.add_(beta_for_scores.unsqueeze(1))
                    design = torch.softmax(scores, dim=2)
                    residual = values_target[:, query_start:query_end, :] - torch.bmm(design, solution)
                    correction.baddbmm_(design.transpose(1, 2), residual)
                    del scores, design, residual
                refine_info = solve_linear_system_batched(
                    gram,
                    correction,
                    method=cfg.linear_solver,
                    ridge=ridge,
                    cg_max_iters=cfg.cg_max_iters,
                    cg_rtol=cfg.cg_rtol,
                    cg_atol=cfg.cg_atol,
                    cg_damping=cfg.cg_damping,
                    cg_check_every=cfg.cg_check_every,
                    cg_fallback=cfg.cg_fallback,
                    label="batched C2 refinement",
                )
                solution = solution + refine_info.solution
                c2_stats["refinements"].append(refine_info.to_dict())

        stats["c2_solve"] = c2_stats
        return solution.to(values.dtype)

    # ------------------------------------------------------------------
    # Validation / helpers
    # ------------------------------------------------------------------
    @classmethod
    def _validate_inputs(cls, keys, values, queries) -> None:
        cls._validate_tensor_types(keys, values, queries)
        cls._validate_shapes(keys, values, queries)
        cls._validate_dtypes_and_devices(keys, values, queries)

    @staticmethod
    def _validate_tensor_types(keys, values, queries) -> None:
        for name, tensor in (("keys", keys), ("values", values), ("queries", queries)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)!r}")

    @staticmethod
    def _validate_shapes(keys, values, queries) -> None:
        if keys.ndim != 3:
            raise ValueError(f"keys must be 3-D (B, T, d), got {tuple(keys.shape)}")
        if values.shape != keys.shape:
            raise ValueError(f"values must have the same shape as keys {tuple(keys.shape)}, got {tuple(values.shape)}")
        if queries.ndim != 3:
            raise ValueError(f"queries must be 3-D (B, n, d), got {tuple(queries.shape)}")
        if queries.shape[0] != keys.shape[0]:
            raise ValueError(f"batch mismatch: keys B={keys.shape[0]}, queries B={queries.shape[0]}")
        if queries.shape[2] != keys.shape[2]:
            raise ValueError(f"head_dim mismatch: queries {queries.shape[2]} vs keys {keys.shape[2]}")
        if keys.shape[0] == 0 or keys.shape[1] == 0:
            raise ValueError("keys must have B > 0 and T > 0")
        if keys.shape[2] == 0:
            raise ValueError("head_dim must be positive")
        if queries.shape[1] == 0:
            raise ValueError("queries must have n > 0")

    @staticmethod
    def _validate_dtypes_and_devices(keys, values, queries) -> None:
        if not keys.is_floating_point():
            raise ValueError(f"keys must be a floating-point tensor, got {keys.dtype}")
        if keys.dtype != values.dtype or keys.dtype != queries.dtype:
            raise ValueError(f"dtype mismatch: keys={keys.dtype}, values={values.dtype}, queries={queries.dtype}")
        if keys.device != values.device or keys.device != queries.device:
            raise ValueError("keys, values and queries must be on the same device")

    def _estimate_workspace_bytes(
        self,
        *,
        batch: int,
        num_queries: int,
        seq_len: int,
        head_dim: int,
        target: int,
        query_chunk: int,
        solve_chunk: int,
        need_row_stats: bool,
        need_values_target: bool,
        cached_values_bytes: int,
    ) -> int:
        cfg = self.config
        total = batch * query_chunk * seq_len * 4
        total += batch * solve_chunk * target * 4
        total += batch * seq_len * 4 * (2 if cfg.compensated_scores and cfg.score_method != "max" else 1)
        total += cached_values_bytes
        if need_row_stats:
            total += batch * num_queries * 8
        if need_values_target:
            total += batch * num_queries * head_dim * 4
        total += batch * target * head_dim * 4
        if cfg.linear_solver == "cg":
            # One Gram plus the CG vectors (solution, residual, direction,
            # preconditioned residual, matvec output).
            total += batch * target * target * 4
            total += 5 * batch * target * head_dim * 4
        else:
            # The dense path may build a scaled copy and a solve workspace.
            total += 3 * batch * target * target * 4
        return int(total)

    def __repr__(self) -> str:  # pragma: no cover
        """Return a concise representation of the algorithm."""
        return f"{type(self).__name__}(config={self.config!r})"
