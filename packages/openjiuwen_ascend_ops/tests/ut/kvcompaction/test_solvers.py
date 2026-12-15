"""Unit tests for the numerical solver helpers and value accumulation."""

from __future__ import annotations

import pytest
import torch

from openjiuwentools.kvcompaction.core.attention import weighted_values_batched
from openjiuwentools.kvcompaction.core.solvers import (
    nnls_from_gram_batched,
    nnls_from_matrix,
    solve_linear_system,
    solve_linear_system_batched,
    spectral_norm_sq_from_gram,
    spectral_norm_sq_from_gram_batched,
)


def _spd_batch(batch: int = 3, size: int = 16, cols: int = 4):
    generator = torch.Generator().manual_seed(0)
    factor = torch.randn(batch, size + 8, size, generator=generator)
    matrix = torch.bmm(factor.transpose(1, 2), factor) + torch.eye(size)[None] * size
    truth = torch.randn(batch, size, cols, generator=generator)
    return matrix, torch.bmm(matrix, truth), truth


@pytest.mark.parametrize("num_queries,target", [(12, 4), (4, 4)])
def test_nnls_from_matrix_fallback_uses_normal_equation_rhs(monkeypatch, num_queries, target):
    generator = torch.Generator().manual_seed(0)
    design = torch.randn(num_queries, target, generator=generator)
    rhs = torch.rand(num_queries, generator=generator)
    expected = torch.linalg.lstsq(design, rhs.unsqueeze(1), driver="gels").solution.squeeze(1)

    def _raise(*args, **kwargs):
        raise RuntimeError("forced lstsq failure")

    monkeypatch.setattr(torch.linalg, "lstsq", _raise)
    result = nnls_from_matrix(
        design,
        rhs,
        iterations=0,
        lower_bound=None,
        upper_bound=None,
    )
    assert torch.allclose(result, expected.clamp_min(1e-12), atol=1e-3, rtol=1e-3)


def test_direct_solvers_report_finite_residuals():
    matrix, rhs, _ = _spd_batch()
    single = solve_linear_system(matrix[0], rhs[0], method="direct")
    batched = solve_linear_system_batched(matrix, rhs, method="direct")
    assert torch.isfinite(torch.tensor(single.relative_residual))
    assert single.relative_residual < 1e-4
    assert torch.isfinite(batched.relative_residual).all()
    assert (batched.relative_residual < 1e-4).all()


def test_batched_direct_rejects_non_finite_solution():
    matrix = torch.eye(2).unsqueeze(0)
    rhs = torch.tensor([[[float("nan"), 1.0], [0.0, 1.0]]])
    with pytest.raises(RuntimeError):
        solve_linear_system_batched(matrix, rhs, method="direct")


def test_batched_spectral_norm_matches_single():
    matrix = torch.randn(8, 4, generator=torch.Generator().manual_seed(0))
    gram = matrix.T @ matrix
    single = spectral_norm_sq_from_gram(gram, iterations=8)
    batched = spectral_norm_sq_from_gram_batched(gram.unsqueeze(0), iterations=8)
    assert torch.allclose(single, batched[0], atol=1e-5, rtol=1e-5)


def test_weighted_values_batched_large_values_keep_fp32_accumulation():
    generator = torch.Generator().manual_seed(0)
    weights = torch.softmax(torch.randn(2, 16, 64, generator=generator), dim=-1)
    values = (torch.randn(2, 64, 16, generator=generator) * 10.0).to(torch.bfloat16)
    expected = torch.bmm(weights, values.float())
    actual = weighted_values_batched(weights, values, max_cast_bytes=1024)
    relative = (actual - expected).norm() / expected.norm()
    assert relative < 1e-4


def test_nnls_from_gram_batched_rejects_nonpositive_power_iters():
    gram = torch.eye(4).unsqueeze(0)
    rhs = torch.ones(1, 4)
    with pytest.raises(ValueError):
        nnls_from_gram_batched(
            gram,
            rhs,
            iterations=0,
            lower_bound=None,
            upper_bound=None,
            power_iters=0,
        )
