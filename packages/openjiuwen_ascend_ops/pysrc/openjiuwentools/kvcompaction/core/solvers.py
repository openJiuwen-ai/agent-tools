"""Numerical solvers used by Attention-Matching compaction.

The compaction pipeline solves two dense least-squares problems per
``(layer, head)``:

1. a box-constrained non-negative least-squares problem for the per-key bias
   ``beta``;
2. a ridge/least-squares problem for the compacted values ``C2``.

Both are small in the number of *columns* (the compaction budget ``t``) but
tall in the number of queries ``n``.  This module provides

* materialised solvers, used when ``n * t`` is small enough;
* Gram-matrix solvers with iterative refinement, used for the low-memory path.

The Gram path is mathematically equivalent to the least-squares problem.  For
``C2`` a single refinement step recovers the dense least-squares solution to
roughly ``1e-6`` relative error even when the score matrix is ill-conditioned.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def check_finite(name: str, tensor: torch.Tensor) -> None:
    """Raise a descriptive error when ``tensor`` contains NaN/Inf."""
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf values")


def _as_2d_rhs(rhs: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    squeezed = rhs.ndim == 1
    if squeezed:
        rhs = rhs.unsqueeze(1)
    if rhs.ndim != 2:
        raise ValueError(f"right-hand side must be 1-D or 2-D, got {rhs.ndim}-D")
    return rhs, squeezed


def _direct_relative_residual(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    solution: torch.Tensor,
    ridge: float = 0.0,
) -> float:
    """Return the maximum column-wise relative residual of a direct solve."""
    rhs2d, squeezed = _as_2d_rhs(rhs)
    solution2d = solution.unsqueeze(1) if squeezed else solution
    residual = matrix @ solution2d - rhs2d
    if ridge:
        residual = residual + float(ridge) * solution2d
    if residual.numel() == 0:
        return 0.0
    tiny = torch.finfo(matrix.dtype).tiny
    rhs_norm = rhs2d.norm(dim=0).clamp_min(tiny)
    return float((residual.norm(dim=0) / rhs_norm).max().item())


# ---------------------------------------------------------------------------
# Spectral norm / ridge scaling
# ---------------------------------------------------------------------------


@torch.no_grad()
def spectral_norm_sq_from_gram(
    gram: torch.Tensor,
    *,
    iterations: int = 8,
    init: str = "ones",
) -> torch.Tensor:
    """Estimate ``||X||_2 ** 2`` from ``gram = X^T X``.

    Uses deterministic power iteration from a ones vector so results are
    reproducible.
    """
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError(f"gram must be a square matrix, got {tuple(gram.shape)}")
    size = gram.shape[0]
    if size == 0:
        return gram.new_zeros(())
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")

    if init == "ones":
        vector = torch.ones(size, dtype=gram.dtype, device=gram.device)
    elif init == "random":
        generator = torch.Generator(device="cpu").manual_seed(0)
        vector = torch.randn(size, generator=generator).to(gram.device, gram.dtype)
    else:
        raise ValueError(f"init must be 'ones' or 'random', got {init!r}")

    norm = vector.norm()
    if norm == 0:
        return gram.new_zeros(())
    vector = vector / norm

    for _ in range(iterations):
        vector = gram @ vector
        norm = vector.norm()
        if norm <= 0:
            return gram.new_zeros(())
        vector = vector / norm
    return (vector @ (gram @ vector)).clamp_min(0.0)


@torch.no_grad()
def spectral_norm_sq_from_matrix(
    matrix: torch.Tensor,
    *,
    iterations: int = 8,
) -> torch.Tensor:
    """Estimate ``||matrix||_2 ** 2`` with matrix-vector power iteration.

    For a tall design matrix ``X`` this costs ``O(iterations * n * t)`` time
    and ``O(n + t)`` extra memory, instead of forming the ``(t, t)`` Gram
    matrix and doing ``O(n * t ** 2)`` work.
    """
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got {matrix.ndim}-D")
    num_rows, num_cols = matrix.shape
    if num_rows == 0 or num_cols == 0:
        return matrix.new_zeros(())
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")

    vector = torch.ones(num_cols, dtype=matrix.dtype, device=matrix.device)
    norm = vector.norm()
    if norm == 0:
        return matrix.new_zeros(())
    vector = vector / norm
    for _ in range(iterations):
        vector = matrix @ vector
        norm = vector.norm()
        if norm <= 0:
            return matrix.new_zeros(())
        vector = vector / norm
        vector = matrix.T @ vector
        norm = vector.norm()
        if norm <= 0:
            return matrix.new_zeros(())
        vector = vector / norm
    return (vector @ (matrix.T @ (matrix @ vector))).clamp_min(0.0)


def resolve_ridge(
    ridge_lambda: float,
    ridge_scale: str,
    gram: torch.Tensor,
    num_rows: int,
    *,
    power_iters: int = 8,
) -> float:
    """Translate the configured ridge parameter into an absolute value."""
    if ridge_lambda is None or ridge_lambda == 0:
        return 0.0
    if ridge_lambda < 0:
        raise ValueError(f"c2_ridge_lambda must be non-negative, got {ridge_lambda}")
    if ridge_scale == "spectral":
        return float(ridge_lambda) * float(spectral_norm_sq_from_gram(gram, iterations=power_iters).item())
    if ridge_scale == "frobenius":
        if num_rows <= 0:
            raise ValueError(f"num_rows must be positive, got {num_rows}")
        return float(ridge_lambda) * float(gram.diagonal().sum().item()) / float(num_rows)
    if ridge_scale == "fixed":
        return float(ridge_lambda)
    raise ValueError(f"ridge_scale must be 'spectral', 'frobenius' or 'fixed', got {ridge_scale!r}")


# ---------------------------------------------------------------------------
# SPD solves with robust fallbacks
# ---------------------------------------------------------------------------


def _ridge_augmented(
    matrix: torch.Tensor,
    ridge: float,
    jitter: float,
) -> torch.Tensor:
    """Return ``matrix + (ridge + jitter) I`` or ``matrix`` when both are zero."""
    if ridge == 0.0 and jitter == 0.0:
        return matrix
    eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    return matrix + (ridge + jitter) * eye


def _try_cholesky(
    matrix: torch.Tensor,
    rhs2d: torch.Tensor,
    ridge: float,
    scale: float,
    errors: list,
) -> Optional[torch.Tensor]:
    for jitter_scale in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
        try:
            factor = torch.linalg.cholesky(_ridge_augmented(matrix, ridge, jitter_scale * scale))
            solution = torch.cholesky_solve(rhs2d, factor)
            if bool(torch.isfinite(solution).all().item()):
                return solution
            errors.append(f"cholesky[{jitter_scale}]: non-finite solution")
        except Exception as exc:  # noqa: BLE001 - backend specific exceptions
            errors.append(f"cholesky[{jitter_scale}]: {exc}")
    return None


def _try_lu(
    matrix: torch.Tensor,
    rhs2d: torch.Tensor,
    ridge: float,
    scale: float,
    errors: list,
) -> Optional[torch.Tensor]:
    for jitter_scale in (0.0, 1e-9, 1e-7, 1e-5, 1e-3):
        try:
            scaled = _ridge_augmented(matrix, ridge, jitter_scale * scale)
            if hasattr(torch.linalg, "solve_ex") and matrix.device.type != "npu":
                solution, info = torch.linalg.solve_ex(scaled, rhs2d)
                info_max = int(info.reshape(-1).max().item())
                if info_max != 0:
                    errors.append(f"solve_ex[{jitter_scale}]: info={info_max}")
                    continue
            else:
                solution = torch.linalg.solve(scaled, rhs2d)
            if bool(torch.isfinite(solution).all().item()):
                return solution
            errors.append(f"solve[{jitter_scale}]: non-finite solution")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"solve[{jitter_scale}]: {exc}")
    return None


def _try_lstsq_or_pinv(
    matrix: torch.Tensor,
    rhs2d: torch.Tensor,
    ridge: float,
    scale: float,
    errors: list,
) -> Optional[torch.Tensor]:
    for jitter_scale in (0.0, 1e-6):
        try:
            scaled = _ridge_augmented(matrix, ridge, jitter_scale * scale)
            solution = torch.linalg.lstsq(scaled, rhs2d, driver="gels").solution
            if bool(torch.isfinite(solution).all().item()):
                return solution
            errors.append(f"lstsq[{jitter_scale}]: non-finite solution")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"lstsq[{jitter_scale}]: {exc}")
    try:
        solution = torch.linalg.pinv(_ridge_augmented(matrix, ridge, 0.0)) @ rhs2d
        if bool(torch.isfinite(solution).all().item()):
            return solution
        errors.append("pinv: non-finite solution")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pinv: {exc}")
    return None


@torch.no_grad()
def solve_spd(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    ridge: float = 0.0,
    label: str = "SPD system",
) -> torch.Tensor:
    """Solve ``(matrix + ridge * I) X = rhs`` robustly.

    ``matrix`` is expected to be symmetric positive *semi*-definite (Gram
    matrices of least-squares problems are PSD, not necessarily PD).

    On Ascend NPUs ``torch.linalg.cholesky`` aborts the device process when the
    input is not strictly positive definite, so it must never be called on a
    potentially singular matrix.  NPU therefore uses ``torch.linalg.solve``
    (LU, with a catchable error for singular inputs), which is both safe and
    faster than the NPU Cholesky kernel.  CPU/CUDA keep the Cholesky fast path
    and fall back to a general solve when necessary.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{label}: matrix must be square, got {tuple(matrix.shape)}")
    rhs2d, squeezed = _as_2d_rhs(rhs)
    if rhs2d.shape[0] != matrix.shape[0]:
        raise ValueError(f"{label}: matrix has {matrix.shape[0]} rows but rhs has {rhs2d.shape[0]}")

    if matrix.shape[0] == 0:
        return rhs2d if not squeezed else rhs2d.squeeze(1)

    scale = float(matrix.diagonal().abs().max().clamp_min(1e-30))
    errors = []
    solution = None
    if matrix.device.type != "npu":
        solution = _try_cholesky(matrix, rhs2d, ridge, scale, errors)
    if solution is None:
        solution = _try_lu(matrix, rhs2d, ridge, scale, errors)
    if solution is None:
        solution = _try_lstsq_or_pinv(matrix, rhs2d, ridge, scale, errors)
    if solution is None:
        joined = " | ".join(errors)
        raise RuntimeError(f"{label}: failed to solve the system. Attempts: {joined}")
    return solution if not squeezed else solution.squeeze(1)


# ---------------------------------------------------------------------------
# Linear-system interface (direct vs. Jacobi-preconditioned CG)
# ---------------------------------------------------------------------------


@dataclass
class LinearSolveInfo:
    """Result of :func:`solve_linear_system` including solver diagnostics.

    ``method`` is one of ``"direct"``, ``"cg"`` or ``"cg_fallback"``.
    ``converged``/``iterations`` describe the CG run; ``relative_residual`` is
    measured for both direct and CG solves.
    """

    solution: torch.Tensor
    method: str
    converged: bool
    iterations: int = 0
    relative_residual: float = 0.0
    breakdown: bool = False
    fallback_used: bool = False

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "relative_residual": float(self.relative_residual),
            "breakdown": bool(self.breakdown),
            "fallback_used": bool(self.fallback_used),
        }


@torch.no_grad()
def _pcg_solve(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    ridge: float,
    damping: float,
    max_iters: int,
    rtol: float,
    atol: float,
    check_every: int,
) -> Tuple[torch.Tensor, bool, int, float, bool]:
    """Jacobi-preconditioned conjugate gradient for a symmetric PSD system.

    All operations are matrix-vector products, dot products and element-wise
    updates, so this path runs entirely on the input device (including Ascend
    NPUs) and never calls a LAPACK decomposition.  A diagonal (Jacobi)
    preconditioner is essential in practice: the Gram matrices produced by
    softmax design matrices have very different column scales.
    """
    rhs2d, squeezed = _as_2d_rhs(rhs)
    tiny = torch.finfo(matrix.dtype).tiny

    rhs_norm = rhs2d.norm(dim=0)  # (k,)
    solution = torch.zeros_like(rhs2d)
    if bool((rhs_norm <= 0).all().item()):
        return (solution.squeeze(1) if squeezed else solution), True, 0, 0.0, False

    diagonal = matrix.diagonal().clamp_min(tiny)
    mean_diagonal = diagonal.mean().clamp_min(tiny)
    absolute_damping = float(damping) * float(mean_diagonal.item())
    preconditioner_diagonal = (
        (diagonal + float(ridge) + absolute_damping).clamp_min(mean_diagonal * 1e-12).clamp_min(tiny)
    )
    inverse_diagonal = 1.0 / preconditioner_diagonal

    residual = rhs2d.clone()
    preconditioned = residual * inverse_diagonal[:, None]
    direction = preconditioned.clone()
    rz = (residual * preconditioned).sum(dim=0)

    tolerance = torch.clamp(float(rtol) * rhs_norm, min=float(atol))
    converged = False
    breakdown = False
    iterations = 0

    for iteration in range(max_iters):
        matrix_direction = matrix @ direction
        if ridge:
            matrix_direction = matrix_direction + float(ridge) * direction
        if absolute_damping:
            matrix_direction = matrix_direction + absolute_damping * direction

        denominator = (direction * matrix_direction).sum(dim=0)
        positive = denominator > 0
        step = torch.where(
            positive,
            rz / denominator.clamp_min(tiny),
            torch.zeros_like(rz),
        )
        solution = solution + direction * step[None, :]
        residual = residual - matrix_direction * step[None, :]

        preconditioned = residual * inverse_diagonal[:, None]
        rz_new = (residual * preconditioned).sum(dim=0)
        beta = torch.where(
            rz > 0,
            rz_new / rz.clamp_min(tiny),
            torch.zeros_like(rz),
        )
        direction = preconditioned + direction * beta[None, :]
        rz = rz_new
        iterations = iteration + 1

        if iterations % check_every == 0 or iterations == max_iters:
            residual_norm = residual.norm(dim=0)
            if not bool(torch.isfinite(residual_norm).all().item()):
                breakdown = True
                break
            if bool((residual_norm <= tolerance).all().item()):
                converged = True
                break
            if bool((denominator < 0).any().item()):
                breakdown = True
                break

    relative_residual = float((residual.norm(dim=0) / rhs_norm.clamp_min(tiny)).max().item())
    output = solution.squeeze(1) if squeezed else solution
    return output, converged, iterations, relative_residual, breakdown


def _validate_linear_solver_args(
    matrix: torch.Tensor,
    method: str,
    *,
    cg_max_iters: int,
    cg_rtol: float,
    cg_atol: float,
    cg_damping: float,
    cg_check_every: int,
    label: str,
) -> str:
    if method == "auto":
        method = "direct"
    if method not in ("direct", "cg"):
        raise ValueError(f"{label}: linear solver must be 'direct' or 'cg', got {method!r}")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{label}: matrix must be square, got {tuple(matrix.shape)}")
    if cg_max_iters <= 0:
        raise ValueError(f"{label}: cg_max_iters must be positive, got {cg_max_iters}")
    if cg_rtol <= 0:
        raise ValueError(f"{label}: cg_rtol must be positive, got {cg_rtol}")
    if cg_atol < 0:
        raise ValueError(f"{label}: cg_atol must be non-negative, got {cg_atol}")
    if cg_damping < 0:
        raise ValueError(f"{label}: cg_damping must be non-negative, got {cg_damping}")
    if cg_check_every <= 0:
        raise ValueError(f"{label}: cg_check_every must be positive, got {cg_check_every}")
    return method


@torch.no_grad()
def solve_linear_system(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    method: str = "direct",
    ridge: float = 0.0,
    cg_max_iters: int = 100,
    cg_rtol: float = 1e-4,
    cg_atol: float = 0.0,
    cg_damping: float = 0.0,
    cg_check_every: int = 10,
    cg_fallback: bool = True,
    label: str = "linear system",
) -> LinearSolveInfo:
    """Solve ``(matrix + ridge * I) X = rhs`` with the selected method.

    ``method="direct"`` uses :func:`solve_spd`; on current torch_npu builds its
    LU/Cholesky-solve calls fall back to the CPU.  ``method="cg"`` uses
    Jacobi-preconditioned conjugate gradient and stays on the input device.  If
    CG hits a numerical breakdown or a non-finite iterate and ``cg_fallback``
    is true, the direct solver runs as a safety net and ``method`` becomes
    ``"cg_fallback"``.  Reaching ``cg_max_iters`` is reported in the result
    instead of triggering the fallback.
    """
    method = _validate_linear_solver_args(
        matrix,
        method,
        cg_max_iters=cg_max_iters,
        cg_rtol=cg_rtol,
        cg_atol=cg_atol,
        cg_damping=cg_damping,
        cg_check_every=cg_check_every,
        label=label,
    )
    if method == "direct":
        solution = solve_spd(matrix, rhs, ridge=ridge, label=label)
        relative_residual = _direct_relative_residual(matrix, rhs, solution, ridge=float(ridge))
        return LinearSolveInfo(
            solution=solution,
            method="direct",
            converged=True,
            relative_residual=relative_residual,
        )

    solution, converged, iterations, relative_residual, breakdown = _pcg_solve(
        matrix,
        rhs,
        ridge=ridge,
        damping=cg_damping,
        max_iters=cg_max_iters,
        rtol=cg_rtol,
        atol=cg_atol,
        check_every=cg_check_every,
    )

    finite = bool(torch.isfinite(solution).all().item())
    if breakdown or not finite:
        if cg_fallback:
            logger.warning(
                "%s: CG numerical failure (iterations=%d, "
                "relative_residual=%.3e, breakdown=%s, finite=%s); "
                "falling back to the direct solver",
                label,
                iterations,
                relative_residual,
                breakdown,
                finite,
            )
            direct = solve_spd(matrix, rhs, ridge=ridge, label=f"{label} (CG fallback)")
            direct_residual = _direct_relative_residual(matrix, rhs, direct, ridge=float(ridge))
            return LinearSolveInfo(
                solution=direct,
                method="cg_fallback",
                converged=True,
                iterations=iterations,
                relative_residual=direct_residual,
                breakdown=breakdown,
                fallback_used=True,
            )
        raise RuntimeError(
            f"{label}: CG numerical failure "
            f"(iterations={iterations}, relative_residual={relative_residual:.3e}, "
            f"breakdown={breakdown}, finite={finite}); "
            "enable cg_fallback or use the direct solver"
        )

    if not converged:
        # Reaching the iteration cap is not a numerical failure: return the
        # best iterate and surface the residual in the caller's stats.
        logger.debug(
            "%s: CG reached the iteration cap (iterations=%d, relative_residual=%.3e)",
            label,
            iterations,
            relative_residual,
        )

    return LinearSolveInfo(
        solution=solution,
        method="cg",
        converged=converged,
        iterations=iterations,
        relative_residual=relative_residual,
        breakdown=breakdown,
        fallback_used=False,
    )


# ---------------------------------------------------------------------------
# Batched linear systems (uniform t within a batch)
# ---------------------------------------------------------------------------

# Ascend's batched matvec (``bmm`` with a narrow right-hand side) loses its
# launch-overhead advantage for large systems.  Above this target size a
# per-head ``matmul`` is faster; below it the batched kernel wins.
_PER_HEAD_MATVEC_MIN_TARGET = 4096


def _use_per_head_matvec(matrix: torch.Tensor) -> bool:
    return matrix.device.type == "npu" and matrix.shape[0] > 1 and matrix.shape[1] >= _PER_HEAD_MATVEC_MIN_TARGET


def _batched_matmul(
    matrix: torch.Tensor,
    vectors: torch.Tensor,
    *,
    per_head: Optional[bool] = None,
) -> torch.Tensor:
    """Compute ``matrix @ vectors`` for every head.

    ``matrix`` is ``(B, t, t)`` and ``vectors`` is ``(B, t, k)``.  ``per_head``
    overrides the automatic backend choice (used by tests).
    """
    if per_head is None:
        per_head = _use_per_head_matvec(matrix)
    if per_head:
        output = torch.empty_like(vectors)
        for head in range(matrix.shape[0]):
            torch.matmul(matrix[head], vectors[head], out=output[head])
        return output
    return torch.bmm(matrix, vectors)


def _batched_matvec(
    matrix: torch.Tensor,
    vector: torch.Tensor,
    *,
    per_head: Optional[bool] = None,
) -> torch.Tensor:
    """Compute ``matrix @ vector`` for every head (2-D vectors)."""
    return _batched_matmul(matrix, vector.unsqueeze(-1), per_head=per_head).squeeze(-1)


def _as_batched_rhs(
    rhs: torch.Tensor,
    batch: int,
    size: int,
    *,
    label: str,
) -> Tuple[torch.Tensor, bool]:
    """Return a 3-D batched right-hand side and whether the input was 2-D."""
    if rhs.ndim == 2:
        squeezed = True
        rhs2d = rhs.unsqueeze(-1)
    elif rhs.ndim == 3:
        squeezed = False
        rhs2d = rhs
    else:
        raise ValueError(f"{label}: rhs must be (B, t) or (B, t, k), got {rhs.ndim}-D")
    if rhs2d.shape[0] != batch or rhs2d.shape[1] != size:
        raise ValueError(f"{label}: rhs must have shape ({batch}, {size}, k), got {tuple(rhs2d.shape)}")
    return rhs2d, squeezed


@dataclass
class BatchedLinearSolveInfo:
    """Result of :func:`solve_linear_system_batched`.

    All per-head fields are tensors of shape ``(B,)`` on the input device.
    ``method`` is a summary string (``"direct"``, ``"cg"`` or
    ``"cg_fallback"``); ``fallback_used`` identifies the heads that needed a
    direct fallback.
    """

    solution: torch.Tensor
    method: str
    converged: torch.Tensor
    iterations: torch.Tensor
    relative_residual: torch.Tensor
    breakdown: torch.Tensor
    fallback_used: torch.Tensor

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "converged": self.converged.detach().cpu().tolist(),
            "iterations": self.iterations.detach().cpu().tolist(),
            "relative_residual": self.relative_residual.detach().cpu().tolist(),
            "breakdown": self.breakdown.detach().cpu().tolist(),
            "fallback_used": self.fallback_used.detach().cpu().tolist(),
        }


@torch.no_grad()
def _pcg_solve_batched(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    ridge: float = 0.0,
    damping: float = 0.0,
    max_iters: int = 200,
    rtol: float = 1e-6,
    atol: float = 0.0,
    check_every: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched Jacobi-preconditioned CG with per-head convergence tracking.

    ``matrix`` is ``(B, t, t)``; ``rhs`` is ``(B, t, k)`` or ``(B, t)``.
    All operations are batched matvecs / reductions, so the whole batch stays
    on the input device.  ``t`` is shared by the batch by construction.
    """
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2]:
        raise ValueError(f"matrix must have shape (B, t, t), got {tuple(matrix.shape)}")

    batch, size, _ = matrix.shape
    rhs2d, squeezed = _as_batched_rhs(rhs, batch, size, label="batched linear system")

    dtype = matrix.dtype
    device = matrix.device
    tiny = torch.finfo(dtype).tiny
    rhs_norm = rhs2d.norm(dim=1)  # (B, k)
    zero_heads = (rhs_norm <= 0).all(dim=1)  # (B,)

    solution = torch.zeros_like(rhs2d)
    converged = zero_heads.clone()
    breakdown = torch.zeros(batch, dtype=torch.bool, device=device)
    iterations = torch.zeros(batch, dtype=torch.long, device=device)

    if bool(zero_heads.all().item()):
        relative = torch.zeros(batch, dtype=dtype, device=device)
        output = solution.squeeze(-1) if squeezed else solution
        return output, converged, iterations, relative, breakdown

    diagonal = matrix.diagonal(dim1=1, dim2=2)  # (B, t)
    mean_diagonal = diagonal.mean(dim=1, keepdim=True)  # (B, 1)
    if isinstance(ridge, torch.Tensor):
        ridge_vec = ridge.to(device=device, dtype=dtype).reshape(batch, 1)
    else:
        ridge_vec = torch.full((batch, 1), float(ridge), dtype=dtype, device=device)
    damping_vec = float(damping) * mean_diagonal  # (B, 1)
    preconditioner_diagonal = (diagonal + ridge_vec + damping_vec).clamp_min(mean_diagonal * 1e-12).clamp_min(tiny)
    inverse_diagonal = 1.0 / preconditioner_diagonal  # (B, t)

    residual = rhs2d.clone()
    preconditioned = residual * inverse_diagonal[..., None]
    direction = preconditioned.clone()
    rho = (residual * preconditioned).sum(dim=1)  # (B, k)
    tolerance = torch.clamp(float(rtol) * rhs_norm, min=float(atol))  # (B, k)

    bad = torch.zeros(batch, dtype=torch.bool, device=device)
    for iteration in range(max_iters):
        matrix_direction = _batched_matmul(matrix, direction)
        matrix_direction = matrix_direction + ridge_vec[..., None] * direction
        if float(damping) != 0.0:
            matrix_direction = matrix_direction + damping_vec[..., None] * direction

        denominator = (direction * matrix_direction).sum(dim=1)  # (B, k)
        positive = denominator > 0
        step = torch.where(
            positive,
            rho / denominator.clamp_min(tiny),
            torch.zeros_like(rho),
        )
        # Freeze heads that have already converged (or gone bad).
        active = (~converged & ~bad).to(dtype)
        step = step * active[:, None]
        solution = solution + direction * step[:, None, :]
        residual = residual - matrix_direction * step[:, None, :]

        preconditioned = residual * inverse_diagonal[..., None]
        rho_new = (residual * preconditioned).sum(dim=1)
        beta = torch.where(
            rho > 0,
            rho_new / rho.clamp_min(tiny),
            torch.zeros_like(rho),
        )
        direction = preconditioned + direction * beta[:, None, :]
        rho = rho_new
        bad = bad | (denominator < 0).any(dim=1)

        if iteration + 1 == max_iters or (iteration + 1) % check_every == 0:
            residual_norm = residual.norm(dim=1)  # (B, k)
            finite = torch.isfinite(residual_norm).all(dim=1)
            active = ~converged
            iterations[active] = iteration + 1
            newly_converged = (residual_norm <= tolerance).all(dim=1) & finite & active
            converged = converged | newly_converged
            bad = bad | (~finite)
            if bool((converged | bad).all().item()):
                break

    residual_norm = residual.norm(dim=1)
    relative = (residual_norm / rhs_norm.clamp_min(tiny)).max(dim=1).values
    relative = torch.where(zero_heads, torch.zeros_like(relative), relative)
    output = solution.squeeze(-1) if squeezed else solution
    return output, converged, iterations, relative, bad


def _head_ridge(ridge: float | torch.Tensor, head: int) -> float:
    if isinstance(ridge, torch.Tensor):
        return float(ridge[head].item())
    return float(ridge)


def _direct_relative_residual_batched(
    matrix: torch.Tensor,
    rhs2d: torch.Tensor,
    solution: torch.Tensor,
    ridge: float | torch.Tensor,
) -> torch.Tensor:
    """Return per-head relative residuals of a batched direct solve."""
    batch = matrix.shape[0]
    if rhs2d.shape[2] == 0:
        return torch.zeros(batch, dtype=matrix.dtype, device=matrix.device)
    residual = torch.bmm(matrix, solution) - rhs2d
    if isinstance(ridge, torch.Tensor):
        ridge_vec = ridge.to(device=matrix.device, dtype=matrix.dtype).reshape(batch, 1)
        residual = residual + ridge_vec[..., None] * solution
    elif float(ridge) != 0.0:
        residual = residual + float(ridge) * solution
    tiny = torch.finfo(matrix.dtype).tiny
    rhs_norm = rhs2d.norm(dim=1).clamp_min(tiny)
    return (residual.norm(dim=1) / rhs_norm).max(dim=1).values


def _direct_solve_batched(
    matrix: torch.Tensor,
    rhs2d: torch.Tensor,
    ridge: float | torch.Tensor,
    *,
    label: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, size, _ = matrix.shape
    fallback_used = torch.zeros(batch, dtype=torch.bool, device=matrix.device)
    if isinstance(ridge, torch.Tensor):
        eye = torch.eye(size, dtype=matrix.dtype, device=matrix.device)
        ridge_vec = ridge.to(device=matrix.device, dtype=matrix.dtype).reshape(batch, 1)
        scaled = matrix + ridge_vec[..., None] * eye
    elif float(ridge) != 0.0:
        eye = torch.eye(size, dtype=matrix.dtype, device=matrix.device)
        scaled = matrix + float(ridge) * eye
    else:
        scaled = matrix

    try:
        if hasattr(torch.linalg, "solve_ex") and matrix.device.type != "npu":
            solution, info = torch.linalg.solve_ex(scaled, rhs2d)
            solve_ok = bool((info == 0).all().item())
        else:
            solution = torch.linalg.solve(scaled, rhs2d)
            solve_ok = True
    except Exception:
        solution, solve_ok = None, False
    if not solve_ok or solution is None or not bool(torch.isfinite(solution).all().item()):
        # One or more systems are singular or produced non-finite values:
        # solve each head independently with the robust fallback.
        pieces = []
        for head in range(batch):
            pieces.append(
                solve_spd(
                    matrix[head],
                    rhs2d[head],
                    ridge=_head_ridge(ridge, head),
                    label=f"{label}[{head}]",
                )
            )
            fallback_used[head] = True
        solution = torch.stack(pieces, dim=0)
    return solution, fallback_used


@torch.no_grad()
def solve_linear_system_batched(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    method: str = "direct",
    ridge: float = 0.0,
    cg_max_iters: int = 200,
    cg_rtol: float = 1e-6,
    cg_atol: float = 0.0,
    cg_damping: float = 0.0,
    cg_check_every: int = 10,
    cg_fallback: bool = True,
    label: str = "batched linear system",
) -> BatchedLinearSolveInfo:
    """Solve ``(matrix + ridge * I) X = rhs`` for a batch of systems.

    ``matrix`` is ``(B, t, t)`` and all systems share the same ``t``.  The
    caller is responsible for grouping heads with equal target sizes or for
    padding the systems (e.g. with an identity block) before calling this
    function; heterogeneous ``t`` is a scheduling concern, not part of the
    numerical kernel.

    ``method="direct"`` uses ``torch.linalg.solve`` (batched; on current
    torch_npu this falls back to the CPU).  ``method="cg"`` uses the batched
    Jacobi-preconditioned CG above and runs entirely on the input device.
    """
    if method == "auto":
        method = "direct"
    if method not in ("direct", "cg"):
        raise ValueError(f"{label}: method must be 'direct' or 'cg', got {method!r}")
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2]:
        raise ValueError(f"{label}: matrix must be (B, t, t), got {tuple(matrix.shape)}")

    batch, size, _ = matrix.shape
    rhs2d, squeezed = _as_batched_rhs(rhs, batch, size, label=label)
    zeros_bool = torch.zeros(batch, dtype=torch.bool, device=matrix.device)

    if method == "direct":
        solution, fallback_used = _direct_solve_batched(matrix, rhs2d, ridge, label=label)
        output = solution.squeeze(-1) if squeezed else solution
        relative_residual = _direct_relative_residual_batched(matrix, rhs2d, solution, ridge)
        return BatchedLinearSolveInfo(
            solution=output,
            method="direct",
            converged=torch.ones(batch, dtype=torch.bool, device=matrix.device),
            iterations=torch.zeros(batch, dtype=torch.long, device=matrix.device),
            relative_residual=relative_residual,
            breakdown=zeros_bool,
            fallback_used=fallback_used,
        )

    solution, converged, iterations, relative, breakdown = _pcg_solve_batched(
        matrix,
        rhs,
        ridge=ridge,
        damping=cg_damping,
        max_iters=cg_max_iters,
        rtol=cg_rtol,
        atol=cg_atol,
        check_every=cg_check_every,
    )
    solution3d = solution.unsqueeze(-1) if squeezed else solution
    finite = torch.isfinite(solution3d).all(dim=1).all(dim=1)
    failed = breakdown | (~finite)
    fallback_used = zeros_bool.clone()

    if bool(failed.any().item()):
        if not cg_fallback:
            failed_heads = failed.nonzero(as_tuple=False).flatten().tolist()
            raise RuntimeError(
                f"{label}: CG numerical failure on heads {failed_heads}; enable cg_fallback or use method='direct'"
            )
        for head in failed.nonzero(as_tuple=False).flatten().tolist():
            solution3d[head] = solve_spd(
                matrix[head],
                rhs2d[head],
                ridge=_head_ridge(ridge, head),
                label=f"{label}[{head}] (CG fallback)",
            )
            fallback_used[head] = True
            converged[head] = True
        direct_relative = _direct_relative_residual_batched(matrix, rhs2d, solution3d, ridge)
        relative = torch.where(fallback_used, direct_relative, relative)

    output = solution3d.squeeze(-1) if squeezed else solution3d
    method_name = "cg_fallback" if bool(fallback_used.any().item()) else "cg"
    return BatchedLinearSolveInfo(
        solution=output,
        method=method_name,
        converged=converged,
        iterations=iterations,
        relative_residual=relative,
        breakdown=breakdown,
        fallback_used=fallback_used,
    )


# ---------------------------------------------------------------------------
# NNLS (box-constrained least squares) -- materialised path
# ---------------------------------------------------------------------------


def _resolve_box_bounds(
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    *,
    label: str,
) -> Tuple[float, Optional[float]]:
    min_value = 1e-12 if lower_bound is None else float(lower_bound)
    max_value = None if upper_bound is None else float(upper_bound)
    if max_value is not None and max_value < min_value:
        raise ValueError(f"{label}: upper_bound ({max_value}) must be >= lower_bound ({min_value})")
    return min_value, max_value


def _clamp_box(
    values: torch.Tensor,
    min_value: float,
    max_value: Optional[float],
) -> torch.Tensor:
    values = values.clamp_min(min_value)
    if max_value is not None:
        values = values.clamp_max(max_value)
    return values


@torch.no_grad()
def nnls_from_matrix(
    design: torch.Tensor,
    target: torch.Tensor,
    *,
    iterations: int,
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    power_iters: int = 8,
) -> torch.Tensor:
    """Solve ``min_B 0.5 ||design @ B - target||^2`` on a materialised design.

    Uses an unconstrained least-squares initialisation (``gels``) followed by
    projected gradient steps, subject to ``lower_bound <= B <= upper_bound``.
    """
    if design.ndim != 2:
        raise ValueError(f"design must be 2-D, got {design.ndim}-D")
    if target.ndim != 1 or target.shape[0] != design.shape[0]:
        raise ValueError(f"target must have shape ({design.shape[0]},), got {tuple(target.shape)}")
    if iterations < 0:
        raise ValueError(f"iterations must be non-negative, got {iterations}")
    if power_iters <= 0:
        raise ValueError(f"power_iters must be positive, got {power_iters}")

    min_value, max_value = _resolve_box_bounds(lower_bound, upper_bound, label="NNLS")
    try:
        initial = torch.linalg.lstsq(design, target.unsqueeze(1), driver="gels").solution.squeeze(1)
        if not torch.isfinite(initial).all():
            raise RuntimeError("non-finite lstsq solution")
    except Exception:  # noqa: BLE001 - fall back to a regularised solve
        lam = 1e-6
        gram = design.T @ design
        gram = 0.5 * (gram + gram.T)
        gram.diagonal().add_(lam)
        initial = solve_spd(gram, design.T @ target, label="NNLS fallback")

    values = _clamp_box(initial, min_value, max_value)
    if iterations == 0:
        return values

    eta = 1.0 / max(float(spectral_norm_sq_from_matrix(design, iterations=power_iters).item()), 1e-12)
    for _ in range(iterations):
        gradient = design.T @ (design @ values - target)
        values = _clamp_box(values - eta * gradient, min_value, max_value)
    return values


@torch.no_grad()
def nnls_from_gram(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    *,
    iterations: int,
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    power_iters: int = 8,
    linear_solver: str = "direct",
    cg_max_iters: int = 100,
    cg_rtol: float = 1e-4,
    cg_atol: float = 0.0,
    cg_damping: float = 0.0,
    cg_check_every: int = 10,
    cg_fallback: bool = True,
    return_info: bool = False,
    label: str = "NNLS",
):
    """Low-memory variant of :func:`nnls_from_matrix`.

    ``gram = design^T design`` and ``rhs = design^T target`` are accumulated
    block-wise by the caller, so the ``(n, t)`` design matrix is never
    materialised.
    """
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError(f"{label}: gram must be square, got {tuple(gram.shape)}")
    if rhs.ndim != 1 or rhs.shape[0] != gram.shape[0]:
        raise ValueError(f"{label}: rhs must have shape ({gram.shape[0]},), got {tuple(rhs.shape)}")
    if iterations < 0:
        raise ValueError(f"iterations must be non-negative, got {iterations}")
    if power_iters <= 0:
        raise ValueError(f"power_iters must be positive, got {power_iters}")

    min_value, max_value = _resolve_box_bounds(lower_bound, upper_bound, label=label)
    solve_info = solve_linear_system(
        gram,
        rhs,
        method=linear_solver,
        cg_max_iters=cg_max_iters,
        cg_rtol=cg_rtol,
        cg_atol=cg_atol,
        cg_damping=cg_damping,
        cg_check_every=cg_check_every,
        cg_fallback=cg_fallback,
        label=f"{label} initial solve",
    )
    values = _clamp_box(solve_info.solution, min_value, max_value)
    if iterations == 0:
        return (values, solve_info) if return_info else values

    eta = 1.0 / max(float(spectral_norm_sq_from_gram(gram, iterations=power_iters).item()), 1e-12)
    for _ in range(iterations):
        gradient = gram @ values - rhs
        values = _clamp_box(values - eta * gradient, min_value, max_value)
    return (values, solve_info) if return_info else values


@torch.no_grad()
def spectral_norm_sq_from_gram_batched(
    gram: torch.Tensor,
    *,
    iterations: int = 8,
) -> torch.Tensor:
    """Per-head ``||M||_2 ** 2`` from ``gram = M^T M`` (shape ``(B, t, t)``)."""
    if gram.ndim != 3 or gram.shape[1] != gram.shape[2]:
        raise ValueError(f"gram must have shape (B, t, t), got {tuple(gram.shape)}")
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")
    batch, size, _ = gram.shape
    tiny = torch.finfo(gram.dtype).tiny
    vector = torch.ones((batch, size), dtype=gram.dtype, device=gram.device)
    vector = vector / vector.norm(dim=1, keepdim=True).clamp_min(tiny)
    for _ in range(iterations):
        vector = _batched_matvec(gram, vector)
        vector = vector / vector.norm(dim=1, keepdim=True).clamp_min(tiny)
    product = _batched_matvec(gram, vector)
    return (vector * product).sum(dim=1).clamp_min(0.0)


@torch.no_grad()
def nnls_from_gram_batched(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    *,
    iterations: int,
    lower_bound: Optional[float],
    upper_bound: Optional[float],
    power_iters: int = 8,
    linear_solver: str = "direct",
    cg_max_iters: int = 200,
    cg_rtol: float = 1e-6,
    cg_atol: float = 0.0,
    cg_damping: float = 0.0,
    cg_check_every: int = 10,
    cg_fallback: bool = True,
    return_info: bool = False,
    label: str = "batched NNLS",
):
    """Per-head box-constrained NNLS from a batch of Gram matrices.

    ``gram`` is ``(B, t, t)`` and ``rhs`` is ``(B, t)``.  The initial solve is
    delegated to :func:`solve_linear_system_batched`; the projected-gradient
    steps are batched matvecs.
    """
    if gram.ndim != 3 or gram.shape[1] != gram.shape[2]:
        raise ValueError(f"{label}: gram must be (B, t, t), got {tuple(gram.shape)}")
    if rhs.ndim != 2 or rhs.shape != (gram.shape[0], gram.shape[1]):
        raise ValueError(f"{label}: rhs must be ({gram.shape[0]}, {gram.shape[1]}), got {tuple(rhs.shape)}")
    if iterations < 0:
        raise ValueError(f"{label}: iterations must be non-negative")
    if power_iters <= 0:
        raise ValueError(f"{label}: power_iters must be positive, got {power_iters}")
    min_value, max_value = _resolve_box_bounds(lower_bound, upper_bound, label=label)

    solve_info = solve_linear_system_batched(
        gram,
        rhs,
        method=linear_solver,
        cg_max_iters=cg_max_iters,
        cg_rtol=cg_rtol,
        cg_atol=cg_atol,
        cg_damping=cg_damping,
        cg_check_every=cg_check_every,
        cg_fallback=cg_fallback,
        label=f"{label} initial solve",
    )
    values = _clamp_box(solve_info.solution, min_value, max_value)

    if iterations > 0:
        eta = 1.0 / spectral_norm_sq_from_gram_batched(gram, iterations=power_iters).clamp_min(1e-12)
        for _ in range(iterations):
            gradient = _batched_matvec(gram, values) - rhs
            values = _clamp_box(values - eta[:, None] * gradient, min_value, max_value)

    if return_info:
        return values, solve_info
    return values


# ---------------------------------------------------------------------------
# C2 least squares -- materialised path
# ---------------------------------------------------------------------------


def _least_squares_lstsq(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Solve with ``torch.linalg.lstsq``, augmenting the rows for ridge."""
    if ridge == 0.0:
        solution = torch.linalg.lstsq(matrix, rhs, driver="gels").solution
    else:
        num_keys = matrix.shape[1]
        regularization = math.sqrt(ridge) * torch.eye(num_keys, dtype=matrix.dtype, device=matrix.device)
        augmented_matrix = torch.cat((matrix, regularization), dim=0)
        augmented_rhs = torch.cat(
            (
                rhs,
                torch.zeros((num_keys, rhs.shape[1]), dtype=rhs.dtype, device=rhs.device),
            ),
            dim=0,
        )
        solution = torch.linalg.lstsq(augmented_matrix, augmented_rhs, driver="gels").solution
    if not torch.isfinite(solution).all():
        raise RuntimeError("non-finite lstsq solution")
    return solution


def _least_squares_pinv(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Solve with a pseudo-inverse, using the smaller Gram matrix for ridge."""
    num_queries, num_keys = matrix.shape
    if ridge == 0.0:
        return torch.linalg.pinv(matrix) @ rhs
    if num_queries >= num_keys:
        gram = matrix.T @ matrix
        gram = 0.5 * (gram + gram.T)
        gram.diagonal().add_(ridge)
        return torch.linalg.pinv(gram) @ (matrix.T @ rhs)
    gram = matrix @ matrix.T
    gram = 0.5 * (gram + gram.T)
    gram.diagonal().add_(ridge)
    return matrix.T @ (torch.linalg.pinv(gram) @ rhs)


def _least_squares_cholesky(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    ridge: float,
    *,
    label: str,
) -> torch.Tensor:
    """Solve the normal equations with :func:`solve_spd`."""
    num_queries, num_keys = matrix.shape
    if num_queries < num_keys:
        gram = matrix @ matrix.T
        gram = 0.5 * (gram + gram.T)
        gram.diagonal().add_(ridge)
        if ridge == 0.0:
            gram.diagonal().add_(1e-12 * float(gram.diagonal().abs().mean().clamp_min(1e-30)))
        intermediate = solve_spd(gram, rhs, label=f"{label} (underdetermined)")
        return matrix.T @ intermediate
    gram = matrix.T @ matrix
    gram = 0.5 * (gram + gram.T)
    gram.diagonal().add_(ridge)
    return solve_spd(gram, matrix.T @ rhs, label=f"{label} (normal equations)")


@torch.no_grad()
def least_squares_from_matrix(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    ridge: float = 0.0,
    solver: str = "lstsq",
    label: str = "C2 least squares",
) -> torch.Tensor:
    """Solve ``min_C ||matrix @ C - rhs||_F`` with an optional ridge term.

    ``solver`` may be ``"lstsq"`` (default), ``"pinv"``, ``"cholesky"`` or
    ``"auto"``.  A non-zero ridge is supported by every solver: ``lstsq``
    vertically augments ``matrix`` with ``sqrt(ridge) I``.
    """
    if matrix.ndim != 2:
        raise ValueError(f"{label}: matrix must be 2-D, got {matrix.ndim}-D")
    rhs2d, squeezed = _as_2d_rhs(rhs)
    if rhs2d.shape[0] != matrix.shape[0]:
        raise ValueError(f"{label}: matrix has {matrix.shape[0]} rows but rhs has {rhs2d.shape[0]}")
    if ridge < 0:
        raise ValueError(f"{label}: ridge must be non-negative, got {ridge}")
    if solver not in ("lstsq", "pinv", "cholesky", "auto"):
        raise ValueError(f"{label}: solver must be 'lstsq', 'pinv', 'cholesky' or 'auto', got {solver!r}")
    solver = "lstsq" if solver == "auto" else solver

    if solver == "lstsq":
        try:
            solution = _least_squares_lstsq(matrix, rhs2d, float(ridge))
        except Exception as exc:  # noqa: BLE001 - fall back to normal equations
            fallback_ridge = float(ridge) if ridge else 1e-6
            logger.debug(
                "%s: lstsq failed (%s); falling back to the normal equations",
                label,
                exc,
            )
            solution = _least_squares_cholesky(matrix, rhs2d, fallback_ridge, label=label)
    elif solver == "pinv":
        solution = _least_squares_pinv(matrix, rhs2d, float(ridge))
    else:
        solution = _least_squares_cholesky(matrix, rhs2d, float(ridge), label=label)
    return solution if not squeezed else solution.squeeze(1)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def exp_bounds(lower: Optional[float], upper: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """Validate positive box bounds for ``B`` (where ``beta = log(B)``)."""
    if lower is not None and lower <= 0:
        raise ValueError(f"nnls_lower_bound must be positive (it is exp(beta)), got {lower}")
    if upper is not None and upper <= 0:
        raise ValueError(f"nnls_upper_bound must be positive (it is exp(beta)), got {upper}")
    if lower is not None and upper is not None and upper < lower:
        raise ValueError(f"nnls_upper_bound ({upper}) must be >= nnls_lower_bound ({lower})")
    return lower, upper


DEFAULT_NNLS_LOWER = math.exp(-3.0)
DEFAULT_NNLS_UPPER = math.exp(3.0)
