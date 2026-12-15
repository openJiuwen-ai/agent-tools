"""Tests for the batched linear solver (uniform ``t`` within a batch)."""

from __future__ import annotations

import pytest
import torch

from openjiuwentools.kvcompaction.core.solvers import (
    _batched_matmul,
    solve_linear_system,
    solve_linear_system_batched,
)


def _spd_batch(batch=4, size=48, rank=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    factor = torch.randn(batch, rank, size, generator=generator)
    matrix = torch.bmm(factor.transpose(1, 2), factor)
    matrix = matrix + torch.eye(size)[None] * size
    truth = torch.randn(batch, size, 8, generator=generator)
    rhs = torch.bmm(matrix, truth)
    return matrix, rhs, truth


def test_batched_cg_matches_sequential():
    matrix, rhs, truth = _spd_batch()
    batched = solve_linear_system_batched(
        matrix,
        rhs,
        method="cg",
        cg_max_iters=200,
        cg_rtol=1e-8,
        cg_fallback=False,
    )
    sequential = [
        solve_linear_system(
            matrix[head],
            rhs[head],
            method="cg",
            cg_max_iters=200,
            cg_rtol=1e-8,
            cg_fallback=False,
        )
        for head in range(matrix.shape[0])
    ]
    stacked = torch.stack([item.solution for item in sequential], dim=0)
    sequential_iterations = torch.tensor([item.iterations for item in sequential])

    assert batched.converged.all()
    assert torch.allclose(batched.solution, stacked, atol=1e-6, rtol=1e-6)
    assert (batched.solution - truth).norm() / truth.norm() < 1e-5
    assert batched.iterations.shape == (matrix.shape[0],)
    assert (batched.iterations > 0).all()
    assert torch.equal(batched.iterations.cpu(), sequential_iterations)
    assert batched.to_dict()["method"] == "cg"


def test_batched_cg_reports_convergence_iterations():
    matrix, rhs, _ = _spd_batch()
    batched = solve_linear_system_batched(
        matrix,
        rhs,
        method="cg",
        cg_max_iters=200,
        cg_rtol=1e-10,
        cg_fallback=False,
    )
    sequential = [
        solve_linear_system(
            matrix[head],
            rhs[head],
            method="cg",
            cg_max_iters=200,
            cg_rtol=1e-10,
            cg_fallback=False,
        )
        for head in range(matrix.shape[0])
    ]

    assert batched.converged.all()
    assert (batched.iterations > 10).all()
    assert torch.equal(
        batched.iterations.cpu(),
        torch.tensor([item.iterations for item in sequential]),
    )


def test_batched_direct_matches_sequential():
    matrix, rhs, truth = _spd_batch()
    batched = solve_linear_system_batched(matrix, rhs, method="direct")
    sequential = [solve_linear_system(matrix[head], rhs[head], method="direct") for head in range(matrix.shape[0])]
    stacked = torch.stack([item.solution for item in sequential], dim=0)

    assert torch.allclose(batched.solution, stacked, atol=1e-5, rtol=1e-5)
    assert batched.converged.all()
    assert not batched.fallback_used.any()


def test_batched_zero_rhs_head():
    matrix, rhs, _ = _spd_batch()
    rhs = rhs.clone()
    rhs[1].zero_()
    result = solve_linear_system_batched(matrix, rhs, method="cg", cg_fallback=False)
    assert result.converged[1].item()
    assert torch.equal(result.solution[1], torch.zeros_like(result.solution[1]))


def test_batched_rhs_can_be_vector():
    matrix, rhs, _ = _spd_batch()
    vector_rhs = rhs[:, :, 0].contiguous()  # (B, t)
    result = solve_linear_system_batched(matrix, vector_rhs, method="cg", cg_fallback=False)
    assert result.solution.shape == vector_rhs.shape


def test_batched_direct_recovers_from_singular_batch():
    matrix, rhs, _ = _spd_batch()
    matrix = matrix.clone()
    matrix[0, -1, :] = matrix[0, 0, :]
    matrix[0, :, -1] = matrix[0, :, 0]
    result = solve_linear_system_batched(matrix, rhs, method="direct")
    assert torch.isfinite(result.solution).all()
    assert bool(result.fallback_used.any())


def test_batched_matmul_backends_match():
    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(3, 16, 16, generator=generator)
    vectors = torch.randn(3, 16, 5, generator=generator)
    expected = torch.bmm(matrix, vectors)
    per_head = _batched_matmul(matrix, vectors, per_head=True)
    assert torch.allclose(expected, per_head, atol=1e-5, rtol=1e-5)


def test_batched_invalid_shapes():
    matrix, rhs, _ = _spd_batch()
    with pytest.raises(ValueError):
        solve_linear_system_batched(matrix[0], rhs[0])  # 2-D matrix
    with pytest.raises(ValueError):
        solve_linear_system_batched(matrix, rhs[:, :10])  # wrong t
    with pytest.raises(ValueError):
        solve_linear_system_batched(matrix, rhs, method="gmres")


@pytest.mark.npu
@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU not available",
)
def test_batched_cg_on_npu():
    generator = torch.Generator().manual_seed(0)
    batch, size, rank, cols = 2, 64, 80, 8
    factor = torch.randn(batch, rank, size, generator=generator).to("npu:0")
    matrix = torch.bmm(factor.transpose(1, 2), factor) + torch.eye(size, device="npu:0")[None] * size
    truth = torch.randn(batch, size, cols, generator=generator).to("npu:0")
    rhs = torch.bmm(matrix, truth)

    result = solve_linear_system_batched(
        matrix,
        rhs,
        method="cg",
        cg_max_iters=100,
        cg_rtol=1e-8,
        cg_fallback=False,
    )
    assert result.converged.all()
    assert (result.solution - truth).norm() / truth.norm() < 1e-4
