"""Memory-efficient implementation of the paper's ``AM-HighestAttnKeys``.

The scoring pass keeps at most one ``(query_chunk, seq_len)`` score block on
the device instead of materialising the full ``(num_queries, seq_len)``
attention matrix; memory therefore scales as
``O(query_chunk * seq_len + num_queries * head_dim + t ** 2)``.

Algorithm
---------
Given keys ``K``, values ``V`` and training queries ``Q``:

1. Compute ``S = Q K^T / sqrt(d)`` in blocks of queries.
2. For each query row, ``attention = softmax(S)``; reduce over queries to get a
   per-key score (``rms``, ``mean`` or ``max``).
3. Select the ``t`` keys with the highest scores.
4. Solve the box-constrained least-squares problem
   ``min_B ||exp(S[:, idx] - row_max) B - sum(exp(S - row_max))||^2`` for
   ``B`` and store ``beta = log(B)``.
5. Solve ``min_C ||softmax(Q C1^T / sqrt(d) + beta) C - softmax(S) V||_F`` for
   the compacted values ``C2``.

Two solver strategies are available:

``materialized``
    Builds the ``(n, t)`` design matrices and solves them densely.  Selected
    automatically when the matrices are small.
``normal_eq``
    Accumulates ``X^T X`` / ``X^T Y`` block-wise and solves the normal
    equations.  A single iterative-refinement step recovers the dense
    least-squares ``C2`` to roughly ``1e-6`` relative error at a fraction of
    the time and memory.  The dense Gram solve uses either the standard
    ``torch.linalg`` path (``linear_solver="auto"`` / ``"direct"``) or a
    Jacobi-preconditioned conjugate gradient (``linear_solver="cg"``) that
    stays entirely on the input device.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Optional, Tuple

import torch
from torch.nn import functional

from ..core.attention import (
    KeyScoreAccumulator,
    bias_for_selected,
    prepare_attention_bias,
    scaled_scores,
    score_block_into,
    validate_selected_bias,
    weighted_values,
)
from ..core.chunking import (
    DEFAULT_KEY_CHUNK_SIZE,
    DEFAULT_SCORE_BLOCK_BYTES,
    iter_ranges,
    plan_key_chunk,
    plan_query_chunk,
)
from ..core.solvers import (
    DEFAULT_NNLS_LOWER,
    DEFAULT_NNLS_UPPER,
    check_finite,
    exp_bounds,
    least_squares_from_matrix,
    nnls_from_gram,
    nnls_from_matrix,
    resolve_ridge,
    solve_linear_system,
    spectral_norm_sq_from_matrix,
)
from .base import BaseCompactionAlgorithm, CompactionResult, resolve_target_size

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


def _validate_choice(name: str, value: Any, choices: Tuple[Any, ...]) -> None:
    """Raise ``ValueError`` when ``value`` is not one of ``choices``."""
    if value not in choices:
        formatted = " or ".join(repr(choice) for choice in choices)
        raise ValueError(f"{name} must be {formatted}, got {value!r}")


def _validate_positive(name: str, value: Any) -> None:
    """Raise ``ValueError`` when ``value`` is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _validate_non_negative(name: str, value: Any) -> None:
    """Raise ``ValueError`` when ``value`` is negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


@dataclass(frozen=True)
class AMHighestAttentionKeysConfig:
    """Configuration of :class:`AMHighestAttentionKeys`.

    The first block selects the algorithm behaviour; the second block controls
    memory usage and the solver backend.

    Algorithm options
    -----------------
    score_method:
        ``"rms"`` (default, ``AM-HighestAttnKeys``), ``"mean"`` or ``"max"``.
    beta_method:
        ``"nnls"`` (default) or ``"zero"``.
    c2_method:
        ``"lsq"`` (default) or ``"direct"`` (copy the selected values).
    nnls_iters:
        Projected-gradient steps after the unconstrained NNLS solve.
    nnls_lower_bound / nnls_upper_bound:
        Box bounds for ``B`` (``beta = log B``).  Defaults ``exp(-3)`` and
        ``exp(3)``.
    c2_ridge_lambda / c2_solver / c2_ridge_scale:
        Ridge least-squares options for ``C2``.
    pooling / kernel_size:
        Optional 1-D pooling of the key scores before top-k selection.

    Memory-control options
    ----------------------
    solver_strategy:
        ``"auto"`` (default), ``"materialized"`` or ``"normal_eq"``.
        ``auto`` uses the materialised path when ``n * t`` fits
        ``materialize_threshold_bytes``, and the normal-equation path otherwise.
    materialize_threshold_bytes:
        Largest ``n * t * 4`` byte size for which ``auto`` materialises the
        design matrices.  Default 32 MiB.
    max_materialized_bytes:
        Hard safety limit for the estimated peak workspace of the
        materialised path (score block, cached values, design matrix and
        dense-solver temporaries).  Applies to explicit ``"materialized"``
        and to the under-determined ``auto`` fallback.
    score_block_bytes:
        Soft budget for the ``(query_chunk, seq_len)`` score block.  Default
        64 MiB.  The batched class applies this budget to the whole
        ``(B, b, T)`` block; the single-head class applies it to its
        ``(b, T)`` block.  Chunk planning enforces a minimum of 4 queries
        for the single-head class and 64 queries per head for the batched
        class, and a maximum of 1024 queries per block, so the actual
        allocation can exceed the budget for long sequences.  The allocated
        bytes are reported in ``stats["actual_score_block_bytes"]``.
    solve_block_bytes:
        Batched class only: budget for one ``(B, b, t)`` design block used by
        the beta/C2 Gram accumulation.  Default 512 MiB.  Ignored by the
        single-head class, which shares the score chunk for this stage.
    query_chunk_size / key_chunk_size:
        Explicit chunk sizes.  ``None`` lets the planner choose.  When set,
        ``query_chunk_size`` is used for both scoring and the batched design
        blocks.
    value_cast_bytes:
        Budget for the fp32 cast of values during ``Y = attention @ V``.
    compensated_scores:
        Use Kahan compensated summation for the per-key score reduction.
    c2_refine_iters:
        Iterative-refinement steps in the normal-equation ``C2`` path.
    nnls_power_iters:
        Power iterations used to estimate the spectral norm for the NNLS step.
    check_finite:
        Validate inputs for NaN/Inf before doing any work.  Disabled by
        default because the scan costs a device synchronisation per tensor;
        enable it when inputs come from an untrusted source or while debugging.
    linear_solver:
        ``"auto"`` / ``"direct"`` (default behaviour: ``torch.linalg`` dense
        solve; may fall back to the CPU on current torch_npu builds) or
        ``"cg"`` (Jacobi-preconditioned conjugate gradient on the Gram system,
        entirely on the input device).  ``"cg"`` requires the normal-equation
        path and ``num_queries >= target_size``.
    cg_max_iters / cg_rtol / cg_atol:
        CG iteration cap and relative/absolute residual tolerances.
    cg_damping:
        Optional diagonal damping relative to the mean Gram diagonal.
    cg_check_every:
        Residual is checked every N iterations to avoid a device sync per
        iteration.
    cg_fallback:
        Fall back to the direct solver on a CG numerical failure (breakdown
        or non-finite iterate).  Simply reaching ``cg_max_iters`` is not
        treated as failure: the best iterate is returned and
        ``converged``/``relative_residual`` are reported in the stats.
    """

    # --- algorithm options -------------------------------------------------
    score_method: str = "rms"
    beta_method: str = "nnls"
    c2_method: str = "lsq"
    nnls_iters: int = 2
    nnls_lower_bound: Optional[float] = DEFAULT_NNLS_LOWER
    nnls_upper_bound: Optional[float] = DEFAULT_NNLS_UPPER
    c2_ridge_lambda: float = 0.0
    c2_solver: str = "lstsq"
    c2_ridge_scale: str = "spectral"
    pooling: Optional[str] = None
    kernel_size: int = 7

    # --- memory-control options -------------------------------------------
    solver_strategy: str = "auto"
    materialize_threshold_bytes: int = 32 * _MIB
    max_materialized_bytes: int = 8 * _GIB
    score_block_bytes: int = DEFAULT_SCORE_BLOCK_BYTES
    solve_block_bytes: int = 512 * _MIB
    query_chunk_size: Optional[int] = None
    key_chunk_size: Optional[int] = DEFAULT_KEY_CHUNK_SIZE
    value_cast_bytes: int = 32 * _MIB
    compensated_scores: bool = True
    c2_refine_iters: int = 1
    nnls_power_iters: int = 8
    check_finite: bool = False

    # --- on-device iterative solver (Jacobi-preconditioned CG) -------------
    linear_solver: str = "auto"
    cg_max_iters: int = 200
    cg_rtol: float = 1e-6
    cg_atol: float = 0.0
    cg_damping: float = 0.0
    cg_check_every: int = 10
    cg_fallback: bool = True

    def __post_init__(self) -> None:
        """Validate configuration options."""
        _validate_choice("score_method", self.score_method, ("mean", "rms", "max"))
        _validate_choice("beta_method", self.beta_method, ("nnls", "zero"))
        _validate_choice("c2_method", self.c2_method, ("lsq", "direct"))
        _validate_non_negative("nnls_iters", self.nnls_iters)
        exp_bounds(self.nnls_lower_bound, self.nnls_upper_bound)
        _validate_non_negative("c2_ridge_lambda", self.c2_ridge_lambda)
        _validate_choice("c2_solver", self.c2_solver, ("lstsq", "pinv", "cholesky", "auto"))
        _validate_choice("c2_ridge_scale", self.c2_ridge_scale, ("spectral", "frobenius", "fixed"))
        _validate_choice("pooling", self.pooling, (None, "avgpool", "maxpool"))
        _validate_positive("kernel_size", self.kernel_size)
        if self.pooling is not None and self.kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be odd when pooling is enabled so that the "
                f"pooled score length is unchanged, got {self.kernel_size}"
            )
        _validate_choice(
            "solver_strategy",
            self.solver_strategy,
            ("auto", "materialized", "normal_eq"),
        )
        for name in (
            "materialize_threshold_bytes",
            "max_materialized_bytes",
            "score_block_bytes",
            "solve_block_bytes",
            "value_cast_bytes",
            "nnls_power_iters",
            "cg_max_iters",
            "cg_check_every",
        ):
            _validate_positive(name, getattr(self, name))
        if self.max_materialized_bytes < self.materialize_threshold_bytes:
            raise ValueError("max_materialized_bytes must be >= materialize_threshold_bytes")
        for name in ("query_chunk_size", "key_chunk_size"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive or None, got {value}")
        _validate_non_negative("c2_refine_iters", self.c2_refine_iters)
        _validate_choice("linear_solver", self.linear_solver, ("auto", "direct", "cg"))
        _validate_positive("cg_rtol", self.cg_rtol)
        _validate_non_negative("cg_atol", self.cg_atol)
        _validate_non_negative("cg_damping", self.cg_damping)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AMHighestAttentionKeys(BaseCompactionAlgorithm):
    """Low-memory ``AM-HighestAttnKeys`` compaction algorithm.

    The class is stateless between calls and safe to reuse across layers,
    heads and batch elements.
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
        self.config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @staticmethod
    def name() -> str:
        return "AM-HighestAttnKeys"

    @torch.no_grad()
    def compact(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
        target_size: int,
        attention_bias: Optional[torch.Tensor] = None,
    ) -> CompactionResult:
        self._validate_inputs(keys, values, queries)
        cfg = self.config

        seq_len, head_dim = keys.shape
        num_queries = queries.shape[0]
        target, target_clamped = resolve_target_size(target_size, seq_len)
        if target_clamped:
            logger.warning(
                "target_size=%d exceeds seq_len=%d; clamping to seq_len",
                int(target_size),
                seq_len,
            )
        device = keys.device

        if cfg.check_finite:
            check_finite("keys", keys)
            check_finite("values", values)
            check_finite("queries", queries)

        bias = prepare_attention_bias(attention_bias, num_queries, seq_len, device=device)

        stats: Dict[str, Any] = {
            "algorithm": self.name(),
            "seq_len": int(seq_len),
            "head_dim": int(head_dim),
            "num_queries": int(num_queries),
            "target_size": int(target),
            "target_size_clamped": target_clamped,
            "config": cfg.to_dict(),
        }

        if target == 0:
            stats["solver_strategy_used"] = "none"
            return CompactionResult(
                keys=keys.new_zeros((0, head_dim)),
                beta=keys.new_zeros((0,)),
                values=values.new_zeros((0, head_dim)),
                indices=torch.empty((0,), dtype=torch.long, device=device),
                stats=stats,
            )

        query_chunk = cfg.query_chunk_size or plan_query_chunk(num_queries, seq_len, cfg.score_block_bytes)
        query_chunk = max(1, min(int(query_chunk), num_queries))
        key_chunk = plan_key_chunk(seq_len, cfg.key_chunk_size)
        stats["query_chunk_size"] = int(query_chunk)
        stats["key_chunk_size"] = int(key_chunk)
        stats["actual_score_block_bytes"] = int(query_chunk * seq_len * 4)

        need_row_stats = cfg.beta_method == "nnls"
        need_values_target = cfg.c2_method == "lsq"
        values_for_y = values
        if need_values_target and values.dtype != torch.float32 and values.numel() * 4 <= cfg.value_cast_bytes:
            values_for_y = values.to(torch.float32)
        cached_values_bytes = values_for_y.numel() * 4 if values_for_y is not values else 0
        materialize = (
            self._should_materialize(
                num_queries=num_queries,
                target=target,
                seq_len=seq_len,
                head_dim=head_dim,
                query_chunk=query_chunk,
                need_row_stats=need_row_stats,
                need_values_target=need_values_target,
                cached_values_bytes=cached_values_bytes,
            )
            if (need_row_stats or need_values_target)
            else None
        )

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

        indices = torch.topk(scores, target, largest=True, sorted=True).indices
        validate_selected_bias(
            bias,
            indices,
            num_queries=num_queries,
            query_chunk_size=query_chunk,
        )
        keys_selected = keys.index_select(0, indices)

        beta32 = self._compute_beta(
            queries=queries,
            keys_selected=keys_selected,
            indices=indices,
            row_max=row_max,
            row_z=row_z,
            bias=bias,
            query_chunk=query_chunk,
            materialize=materialize,
            stats=stats,
        )
        # Store beta in the model dtype; the rounded value is used for C2.
        beta = beta32.to(keys.dtype)

        values_compacted = self._compute_values(
            queries=queries,
            keys_selected=keys_selected,
            beta=beta,
            values=values,
            values_target=values_target,
            indices=indices,
            query_chunk=query_chunk,
            materialize=materialize,
            stats=stats,
        )

        materialized = bool(materialize)
        if cfg.beta_method == "zero" and cfg.c2_method == "direct":
            stats["solver_strategy_used"] = "none"
        else:
            stats["solver_strategy_used"] = "materialized" if materialized else "normal_eq"
        stats["estimated_workspace_bytes"] = self._estimate_workspace_bytes(
            num_queries=num_queries,
            seq_len=seq_len,
            head_dim=head_dim,
            target=target,
            query_chunk=query_chunk,
            materialized=materialized,
            need_row_stats=need_row_stats,
            need_values_target=need_values_target,
            cached_values_bytes=cached_values_bytes,
        )

        result = CompactionResult(
            keys=keys_selected,
            beta=beta,
            values=values_compacted,
            indices=indices.to(torch.long),
            stats=stats,
        )
        result.validate(seq_len, head_dim)
        return result

    # ------------------------------------------------------------------
    # Input validation / sizing
    # ------------------------------------------------------------------
    @classmethod
    def _validate_inputs(
        cls,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
    ) -> None:
        cls._validate_tensor_types(keys, values, queries)
        cls._validate_shapes(keys, values, queries)
        cls._validate_dtypes_and_devices(keys, values, queries)

    @staticmethod
    def _validate_tensor_types(
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
    ) -> None:
        if not isinstance(keys, torch.Tensor):
            raise TypeError(f"keys must be a torch.Tensor, got {type(keys)!r}")
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"values must be a torch.Tensor, got {type(values)!r}")
        if not isinstance(queries, torch.Tensor):
            raise TypeError(f"queries must be a torch.Tensor, got {type(queries)!r}")

    @staticmethod
    def _validate_shapes(
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
    ) -> None:
        if keys.ndim != 2:
            raise ValueError(f"keys must be 2-D, got shape {tuple(keys.shape)}")
        if values.shape != keys.shape:
            raise ValueError(f"values must have the same shape as keys {tuple(keys.shape)}, got {tuple(values.shape)}")
        if queries.ndim != 2:
            raise ValueError(f"queries must be 2-D, got shape {tuple(queries.shape)}")
        if queries.shape[1] != keys.shape[1]:
            raise ValueError(f"queries head_dim ({queries.shape[1]}) must match keys head_dim ({keys.shape[1]})")
        if queries.shape[0] == 0:
            raise ValueError("queries must contain at least one vector")
        if keys.shape[0] == 0:
            raise ValueError("keys/values must contain at least one entry")
        if keys.shape[1] == 0:
            raise ValueError("head_dim must be positive")

    @staticmethod
    def _validate_dtypes_and_devices(
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
    ) -> None:
        if not keys.is_floating_point():
            raise ValueError(f"keys must be a floating-point tensor, got {keys.dtype}")
        if keys.dtype != values.dtype:
            raise ValueError(f"keys/values dtype mismatch: {keys.dtype} vs {values.dtype}")
        if queries.dtype != keys.dtype:
            raise ValueError(f"queries dtype ({queries.dtype}) must match keys dtype ({keys.dtype})")
        if keys.device != values.device or keys.device != queries.device:
            raise ValueError(
                "keys, values and queries must be on the same device, got "
                f"{keys.device}, {values.device}, {queries.device}"
            )

    def _pool(self, scores: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if cfg.pooling is None:
            return scores
        pooled = scores.unsqueeze(0).unsqueeze(0)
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
        return pooled.squeeze(0).squeeze(0)

    # ------------------------------------------------------------------
    # Stage 1: blocked attention statistics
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
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        cfg = self.config
        num_queries, head_dim = queries.shape
        seq_len = keys.shape[0]
        device = keys.device
        inv_sqrt_d = float(head_dim) ** -0.5

        row_max = torch.empty(num_queries, dtype=torch.float32, device=device) if need_row_stats else None
        row_z = torch.empty(num_queries, dtype=torch.float32, device=device) if need_row_stats else None
        values_target = (
            torch.empty((num_queries, head_dim), dtype=torch.float32, device=device) if need_values_target else None
        )

        accumulator = KeyScoreAccumulator(
            cfg.score_method,
            seq_len,
            device=device,
            compensated=cfg.compensated_scores,
        )

        # Reuse one score buffer across query blocks.  This keeps allocator
        # churn (and therefore peak reserved memory) low for long contexts.
        score_buffer = torch.empty((query_chunk, seq_len), dtype=torch.float32, device=device)

        for query_start, query_end in iter_ranges(num_queries, query_chunk):
            block_size = query_end - query_start
            block = score_buffer[:block_size]
            score_block_into(
                block,
                queries[query_start:query_end],
                keys,
                inv_sqrt_d,
                key_chunk_size=key_chunk,
                query_offset=query_start,
                bias=bias,
            )
            row_max_block = block.amax(dim=1)
            block.sub_(row_max_block[:, None]).exp_()
            row_z_block = block.sum(dim=1)
            block.div_(row_z_block[:, None])

            accumulator.update(block)

            if values_target is not None:
                values_target[query_start:query_end] = weighted_values(
                    block, values_for_y, max_cast_bytes=cfg.value_cast_bytes
                )
            if row_max is not None and row_z is not None:
                row_max[query_start:query_end] = row_max_block
                row_z[query_start:query_end] = row_z_block

            del block, row_max_block, row_z_block

        del score_buffer
        scores = accumulator.finalize(num_queries)
        return scores, row_max, row_z, values_target

    def _cg_kwargs(self) -> Dict[str, Any]:
        cfg = self.config
        return {
            "cg_max_iters": cfg.cg_max_iters,
            "cg_rtol": cfg.cg_rtol,
            "cg_atol": cfg.cg_atol,
            "cg_damping": cfg.cg_damping,
            "cg_check_every": cfg.cg_check_every,
            "cg_fallback": cfg.cg_fallback,
        }

    # ------------------------------------------------------------------
    # Stage 2: beta (box-constrained least squares)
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
        materialize: Optional[bool],
        stats: Dict[str, Any],
    ) -> torch.Tensor:
        cfg = self.config
        num_queries, head_dim = queries.shape
        target = keys_selected.shape[0]
        device = queries.device
        inv_sqrt_d = float(head_dim) ** -0.5

        if cfg.beta_method == "zero":
            stats["beta_solve"] = {
                "method": "zero",
                "converged": True,
                "iterations": 0,
                "relative_residual": 0.0,
                "breakdown": False,
                "fallback_used": False,
            }
            return torch.zeros(target, dtype=torch.float32, device=device)

        if row_max is None or row_z is None:
            raise RuntimeError("row_max and row_z are required for beta_method='nnls'")
        if materialize is None:
            raise RuntimeError("solver strategy was not resolved for the beta solve")
        stats["beta_materialized"] = materialize

        if materialize:
            design = torch.empty((num_queries, target), dtype=torch.float32, device=device)
            for query_start, query_end in iter_ranges(num_queries, query_chunk):
                block = scaled_scores(queries[query_start:query_end], keys_selected, inv_sqrt_d)
                block_bias = bias_for_selected(bias, query_start, query_end, indices)
                if block_bias is not None:
                    block.add_(block_bias)
                block.sub_(row_max[query_start:query_end, None]).exp_()
                design[query_start:query_end] = block
                del block
            values = nnls_from_matrix(
                design,
                row_z,
                iterations=cfg.nnls_iters,
                lower_bound=cfg.nnls_lower_bound,
                upper_bound=cfg.nnls_upper_bound,
                power_iters=cfg.nnls_power_iters,
            )
            stats["beta_solve"] = {
                "method": "materialized_lstsq",
                "converged": True,
                "iterations": 0,
                "relative_residual": 0.0,
                "breakdown": False,
                "fallback_used": False,
            }
            del design
        else:
            gram = torch.zeros((target, target), dtype=torch.float32, device=device)
            rhs = torch.zeros(target, dtype=torch.float32, device=device)
            for query_start, query_end in iter_ranges(num_queries, query_chunk):
                block = scaled_scores(queries[query_start:query_end], keys_selected, inv_sqrt_d)
                block_bias = bias_for_selected(bias, query_start, query_end, indices)
                if block_bias is not None:
                    block.add_(block_bias)
                block.sub_(row_max[query_start:query_end, None]).exp_()
                # In-place accumulate to avoid a full (t, t) temporary.
                gram.addmm_(block.T, block, beta=1.0, alpha=1.0)
                rhs += block.T @ row_z[query_start:query_end]
                del block
            values, beta_solve_info = nnls_from_gram(
                gram,
                rhs,
                iterations=cfg.nnls_iters,
                lower_bound=cfg.nnls_lower_bound,
                upper_bound=cfg.nnls_upper_bound,
                power_iters=cfg.nnls_power_iters,
                linear_solver=cfg.linear_solver,
                return_info=True,
                label="beta",
                **self._cg_kwargs(),
            )
            stats["beta_solve"] = beta_solve_info.to_dict()

        if not torch.isfinite(values).all():
            raise RuntimeError(
                "NNLS produced non-finite values; try enabling "
                "solver_strategy='materialized' or increasing the lower bound"
            )
        return torch.log(values.clamp_min(torch.finfo(torch.float32).tiny))

    # ------------------------------------------------------------------
    # Stage 3: C2 (compacted values)
    # ------------------------------------------------------------------
    @staticmethod
    def _c2_design_block(
        queries: torch.Tensor,
        keys_selected: torch.Tensor,
        inv_sqrt_d: float,
        beta_for_scores: torch.Tensor,
        query_start: int,
        query_end: int,
    ) -> torch.Tensor:
        """Return ``softmax(Q_block C1^T / sqrt(d) + beta)``."""
        scores = scaled_scores(queries[query_start:query_end], keys_selected, inv_sqrt_d)
        scores.add_(beta_for_scores[None, :])
        return torch.softmax(scores, dim=1)

    def _materialized_ridge(self, design: torch.Tensor, num_queries: int) -> float:
        """Resolve the configured ridge scale for a materialised design."""
        cfg = self.config
        if not cfg.c2_ridge_lambda:
            return 0.0
        if cfg.c2_ridge_scale == "spectral":
            spectral = spectral_norm_sq_from_matrix(design, iterations=cfg.nnls_power_iters)
            return float(cfg.c2_ridge_lambda) * float(spectral.item())
        if cfg.c2_ridge_scale == "frobenius":
            return float(cfg.c2_ridge_lambda) * float((design * design).sum().item()) / float(num_queries)
        return float(cfg.c2_ridge_lambda)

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
        materialize: Optional[bool],
        stats: Dict[str, Any],
    ) -> torch.Tensor:
        cfg = self.config
        if cfg.c2_method == "direct":
            stats["c2_materialized"] = False
            stats["c2_solve"] = {
                "method": "direct_values",
                "converged": True,
                "iterations": 0,
                "relative_residual": 0.0,
                "breakdown": False,
                "fallback_used": False,
            }
            return values.index_select(0, indices)

        if values_target is None:
            raise RuntimeError("values_target is required for c2_method='lsq'")
        if materialize is None:
            raise RuntimeError("solver strategy was not resolved for the C2 solve")
        num_queries, head_dim = queries.shape
        target = keys_selected.shape[0]
        device = queries.device
        inv_sqrt_d = float(head_dim) ** -0.5
        beta_for_scores = beta.to(torch.float32)

        stats["c2_materialized"] = materialize

        if materialize:
            design = torch.empty((num_queries, target), dtype=torch.float32, device=device)
            for query_start, query_end in iter_ranges(num_queries, query_chunk):
                design[query_start:query_end] = self._c2_design_block(
                    queries,
                    keys_selected,
                    inv_sqrt_d,
                    beta_for_scores,
                    query_start,
                    query_end,
                )

            ridge = self._materialized_ridge(design, num_queries)
            solution = least_squares_from_matrix(
                design,
                values_target,
                ridge=ridge,
                solver=cfg.c2_solver,
                label="C2 least squares",
            )
            stats["c2_solve"] = {
                "method": f"materialized_{cfg.c2_solver}",
                "converged": True,
                "iterations": 0,
                "relative_residual": 0.0,
                "breakdown": False,
                "fallback_used": False,
            }
            del design
            return solution.to(values.dtype)

        # --- normal-equation path --------------------------------------
        gram = torch.zeros((target, target), dtype=torch.float32, device=device)
        rhs = torch.zeros((target, head_dim), dtype=torch.float32, device=device)
        for query_start, query_end in iter_ranges(num_queries, query_chunk):
            block = self._c2_design_block(
                queries,
                keys_selected,
                inv_sqrt_d,
                beta_for_scores,
                query_start,
                query_end,
            )
            gram.addmm_(block.T, block, beta=1.0, alpha=1.0)
            rhs += block.T @ values_target[query_start:query_end]
            del block

        ridge = resolve_ridge(
            cfg.c2_ridge_lambda,
            cfg.c2_ridge_scale,
            gram,
            num_queries,
            power_iters=cfg.nnls_power_iters,
        )
        c2_solve_info = solve_linear_system(
            gram,
            rhs,
            method=cfg.linear_solver,
            ridge=ridge,
            label="C2 normal equations",
            **self._cg_kwargs(),
        )
        solution = c2_solve_info.solution
        c2_solve_stats = c2_solve_info.to_dict()
        c2_solve_stats["refinements"] = []

        # Refinement targets the unregularised normal equations.  With a
        # non-zero ridge the fixed point of the update would drift towards the
        # unregularised solution, so refinement only runs when ridge == 0.
        # CG skips refinement because its initial Krylov solution already
        # matches the observable output accuracy and an inexact correction can
        # be noisy.
        refine_iters = cfg.c2_refine_iters if (ridge == 0.0 and cfg.linear_solver != "cg") else 0
        for _ in range(refine_iters):
            residual_correction = torch.zeros((target, head_dim), dtype=torch.float32, device=device)
            for query_start, query_end in iter_ranges(num_queries, query_chunk):
                block = self._c2_design_block(
                    queries,
                    keys_selected,
                    inv_sqrt_d,
                    beta_for_scores,
                    query_start,
                    query_end,
                )
                residual = values_target[query_start:query_end] - block @ solution
                residual_correction.addmm_(block.T, residual, beta=1.0, alpha=1.0)
                del block, residual
            refine_info = solve_linear_system(
                gram,
                residual_correction,
                method=cfg.linear_solver,
                ridge=ridge,
                label="C2 refinement",
                **self._cg_kwargs(),
            )
            solution = solution + refine_info.solution
            c2_solve_stats["refinements"].append(refine_info.to_dict())

        stats["c2_solve"] = c2_solve_stats
        return solution.to(values.dtype)

    # ------------------------------------------------------------------
    # Strategy / memory helpers
    # ------------------------------------------------------------------
    def _validate_cg_strategy(self, num_queries: int, target: int) -> None:
        cfg = self.config
        if cfg.solver_strategy == "materialized":
            raise ValueError(
                "linear_solver='cg' requires solver_strategy='normal_eq' or "
                "'auto' (the CG path operates on the Gram matrix)."
            )
        if num_queries < target:
            raise ValueError(
                "linear_solver='cg' requires num_queries >= target_size "
                f"(got {num_queries} < {target}); "
                "use linear_solver='direct' for the under-determined case."
            )

    def _check_underdetermined_normal_eq(self, num_queries: int, target: int) -> None:
        cfg = self.config
        if num_queries >= target:
            return
        if cfg.beta_method == "nnls":
            reason = "beta_method='nnls' solves an unregularised beta Gram system"
        elif cfg.c2_method == "lsq" and not cfg.c2_ridge_lambda:
            reason = "c2_method='lsq' without ridge solves an unregularised C2 Gram system"
        else:
            return
        raise ValueError(
            "solver_strategy='normal_eq' requires num_queries >= target_size "
            f"when {reason} (got {num_queries} < {target}); "
            "use 'auto', 'materialized', or enable c2 ridge for C2."
        )

    def _auto_materialize(
        self,
        *,
        num_queries: int,
        target: int,
        required_design: int,
        estimated_workspace: int,
    ) -> bool:
        cfg = self.config
        if num_queries < target:
            if estimated_workspace > cfg.max_materialized_bytes:
                raise MemoryError(
                    "The under-determined case (num_queries < target_size) needs a "
                    "materialised design matrix with estimated peak workspace "
                    f"{estimated_workspace} bytes ({estimated_workspace / _GIB:.2f} GiB), above "
                    f"max_materialized_bytes={cfg.max_materialized_bytes} bytes. "
                    "Reduce target_size or increase the query budget."
                )
            return True
        if required_design > cfg.materialize_threshold_bytes:
            return False
        return estimated_workspace <= cfg.max_materialized_bytes

    def _should_materialize(
        self,
        *,
        num_queries: int,
        target: int,
        seq_len: int,
        head_dim: int,
        query_chunk: int,
        need_row_stats: bool,
        need_values_target: bool,
        cached_values_bytes: int,
    ) -> bool:
        cfg = self.config
        if cfg.linear_solver == "cg":
            self._validate_cg_strategy(num_queries, target)
            return False

        required_design = int(num_queries) * int(target) * 4
        estimated_workspace = self._estimate_workspace_bytes(
            num_queries=num_queries,
            seq_len=seq_len,
            head_dim=head_dim,
            target=target,
            query_chunk=query_chunk,
            materialized=True,
            need_row_stats=need_row_stats,
            need_values_target=need_values_target,
            cached_values_bytes=cached_values_bytes,
        )
        if cfg.solver_strategy == "materialized":
            if estimated_workspace > cfg.max_materialized_bytes:
                raise MemoryError(
                    "solver_strategy='materialized' estimates a peak workspace of "
                    f"{estimated_workspace} bytes ({estimated_workspace / _GIB:.2f} GiB) for this call, above "
                    f"max_materialized_bytes={cfg.max_materialized_bytes} bytes "
                    f"({cfg.max_materialized_bytes / _GIB:.2f} GiB). "
                    "Use solver_strategy='auto' or 'normal_eq'."
                )
            return True
        if cfg.solver_strategy == "normal_eq":
            self._check_underdetermined_normal_eq(num_queries, target)
            return False
        return self._auto_materialize(
            num_queries=num_queries,
            target=target,
            required_design=required_design,
            estimated_workspace=estimated_workspace,
        )

    def _estimate_workspace_bytes(
        self,
        *,
        num_queries: int,
        seq_len: int,
        head_dim: int,
        target: int,
        query_chunk: int,
        materialized: bool,
        need_row_stats: bool,
        need_values_target: bool,
        cached_values_bytes: int = 0,
    ) -> int:
        cfg = self.config
        # Persistent tensors across the scoring and solve stages.
        common = cached_values_bytes
        if need_row_stats:
            common += num_queries * 8
        if need_values_target:
            common += num_queries * head_dim * 4
        # The score block is released before the solve-stage temporaries exist.
        score_phase = query_chunk * seq_len * 4
        score_phase += seq_len * 4 * (2 if cfg.compensated_scores and cfg.score_method != "max" else 1)
        if materialized:
            # Design matrix plus a dense-solver workspace.
            solve_phase = 2 * num_queries * target * 4
        else:
            # Gram matrix plus the dense-solver temporaries.
            solve_phase = 3 * target * target * 4
        total = common + max(score_phase, solve_phase) + target * head_dim * 4
        return int(total)

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover
        """Return a concise representation of the algorithm."""
        return f"{type(self).__name__}(config={self.config!r})"


def am_highest_attention_keys(
    keys: torch.Tensor,
    values: torch.Tensor,
    queries: torch.Tensor,
    target_size: int,
    *,
    attention_bias: Optional[torch.Tensor] = None,
    **config_kwargs: Any,
) -> CompactionResult:
    """Functional wrapper around :class:`AMHighestAttentionKeys`.

    Parameters
    ----------
    keys, values:
        ``(seq_len, head_dim)`` source cache slice.
    queries:
        ``(num_queries, head_dim)`` training queries.
    target_size:
        Number of compacted entries ``t``.
    attention_bias:
        Optional additive bias on the source attention scores.
    **config_kwargs:
        Any :class:`AMHighestAttentionKeysConfig` field, e.g.
        ``score_method="rms"`` or ``solver_strategy="normal_eq"``.

    Returns
    -------
    CompactionResult

    """
    algorithm = AMHighestAttentionKeys(**config_kwargs)
    return algorithm.compact(keys, values, queries, target_size, attention_bias=attention_bias)
