"""Unit tests for :class:`openjiuwentools.kvcompaction.AMHighestAttentionKeys`."""

from __future__ import annotations

import math

import pytest
import torch

from openjiuwentools.kvcompaction import (
    AMHighestAttentionKeys,
    AMHighestAttentionKeysConfig,
    BatchedAMHighestAttentionKeys,
)
from openjiuwentools.kvcompaction.algorithms.base import CompactionResult
from openjiuwentools.kvcompaction.core.attention import (
    blockwise_compacted_attention,
    blockwise_softmax_attention,
    scaled_scores,
)
from openjiuwentools.kvcompaction.core.solvers import solve_spd

from ._dense_oracle import DenseAMOracle as Oracle


@pytest.fixture(autouse=True)
def _deterministic_seed():
    """Seed the RNG deterministically for reproducible tests."""
    torch.manual_seed(0)


ORACLE_KWARGS = {
    "nnls_iters": 2,
    "nnls_lower_bound": math.exp(-3),
    "nnls_upper_bound": math.exp(3),
    "score_method": "rms",
    "c2_method": "lsq",
    "beta_method": "nnls",
}


def _make_data(seq_len=300, num_queries=160, head_dim=16, seed=0, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(seq_len, head_dim, generator=generator) * 0.5
    values = torch.randn(seq_len, head_dim, generator=generator)
    queries = torch.randn(num_queries, head_dim, generator=generator)
    return keys.to(dtype), values.to(dtype), queries.to(dtype)


def _attention_error(
    keys,
    values,
    queries,
    result: CompactionResult,
    *,
    query_chunk=32,
):
    original = blockwise_softmax_attention(queries, keys, values, query_chunk_size=query_chunk, key_chunk_size=64)
    compacted = blockwise_compacted_attention(
        queries,
        result.keys,
        result.beta,
        result.values,
        query_chunk_size=query_chunk,
    )
    return ((compacted - original).norm(dim=1) / original.norm(dim=1).clamp_min(1e-12)).mean().item()


# ---------------------------------------------------------------------------
# Dense oracle parity
# ---------------------------------------------------------------------------


def test_matches_dense_oracle_materialized():
    keys, values, queries = _make_data()
    target = 32
    oracle = Oracle(**ORACLE_KWARGS).compute_compacted_cache(keys, values, queries, target)
    result = AMHighestAttentionKeys(solver_strategy="materialized").compact(keys, values, queries, target)

    c1_oracle, beta_oracle, c2_oracle, indices_oracle = oracle
    assert torch.equal(result.indices, torch.tensor(indices_oracle))
    assert torch.equal(result.keys, c1_oracle)
    assert torch.allclose(result.beta, beta_oracle, atol=1e-5, rtol=0)
    assert (result.values - c2_oracle).norm() / c2_oracle.norm() < 1e-4


def test_matches_dense_oracle_normal_equations():
    keys, values, queries = _make_data()
    target = 32
    oracle = Oracle(**ORACLE_KWARGS).compute_compacted_cache(keys, values, queries, target)
    result = AMHighestAttentionKeys(solver_strategy="normal_eq").compact(keys, values, queries, target)

    _, beta_oracle, c2_oracle, indices_oracle = oracle
    assert torch.equal(result.indices, torch.tensor(indices_oracle))
    assert torch.allclose(result.beta, beta_oracle, atol=5e-3, rtol=0)
    assert (result.values - c2_oracle).norm() / c2_oracle.norm() < 5e-3
    assert len(result.stats["c2_solve"]["refinements"]) == 1


@pytest.mark.parametrize(
    "oracle_kwargs, config_kwargs",
    [
        (
            {"score_method": "mean", "beta_method": "nnls", "c2_method": "lsq"},
            {"score_method": "mean"},
        ),
        (
            {"score_method": "max", "beta_method": "nnls", "c2_method": "lsq"},
            {"score_method": "max"},
        ),
        (
            {"score_method": "rms", "beta_method": "zero", "c2_method": "direct"},
            {"beta_method": "zero", "c2_method": "direct"},
        ),
        (
            {"score_method": "rms", "beta_method": "nnls", "c2_method": "lsq", "pooling": "avgpool", "kernel_size": 5},
            {"pooling": "avgpool", "kernel_size": 5},
        ),
        (
            {"score_method": "rms", "beta_method": "nnls", "c2_method": "lsq", "pooling": "maxpool", "kernel_size": 5},
            {"pooling": "maxpool", "kernel_size": 5},
        ),
    ],
)
def test_variants_match_dense_oracle(oracle_kwargs, config_kwargs):
    keys, values, queries = _make_data()
    target = 32
    oracle = Oracle(**{**ORACLE_KWARGS, **oracle_kwargs}).compute_compacted_cache(keys, values, queries, target)
    result = AMHighestAttentionKeys(**config_kwargs).compact(keys, values, queries, target)

    _, beta_oracle, c2_oracle, indices_oracle = oracle
    assert torch.equal(result.indices, torch.tensor(indices_oracle))
    assert torch.allclose(result.beta, beta_oracle, atol=5e-3, rtol=0)
    assert (result.values - c2_oracle).norm() / c2_oracle.norm() < 5e-3


@pytest.mark.parametrize("bias_kind", ["per_key", "broadcast_key", "per_query", "per_query_scalar"])
def test_attention_bias_matches_dense_oracle(bias_kind):
    keys, values, queries = _make_data()
    target = 32
    seq_len = keys.shape[0]
    num_queries = queries.shape[0]
    if bias_kind == "per_key":
        bias = torch.randn(seq_len) * 0.1
    elif bias_kind == "broadcast_key":
        bias = torch.randn(1, seq_len) * 0.1
    elif bias_kind == "per_query":
        bias = torch.randn(num_queries, seq_len) * 0.1
    else:
        bias = torch.randn(num_queries, 1) * 0.1

    oracle = Oracle(**ORACLE_KWARGS).compute_compacted_cache(keys, values, queries, target, attention_bias=bias)
    result = AMHighestAttentionKeys().compact(keys, values, queries, target, attention_bias=bias)

    _, beta_oracle, c2_oracle, indices_oracle = oracle
    assert torch.equal(result.indices, torch.tensor(indices_oracle))
    assert torch.allclose(result.beta, beta_oracle, atol=5e-3, rtol=0)
    assert (result.values - c2_oracle).norm() / c2_oracle.norm() < 5e-3


@pytest.mark.parametrize("solver_strategy", ["materialized", "normal_eq"])
def test_ridge_matches_dense_oracle(solver_strategy):
    keys, values, queries = _make_data()
    target = 32
    oracle = Oracle(
        **ORACLE_KWARGS,
        c2_ridge_lambda=1e-3,
        c2_solver="cholesky",
        c2_ridge_scale="spectral",
    ).compute_compacted_cache(keys, values, queries, target)
    result = AMHighestAttentionKeys(
        c2_ridge_lambda=1e-3,
        c2_solver="cholesky",
        c2_ridge_scale="spectral",
        solver_strategy=solver_strategy,
    ).compact(keys, values, queries, target)

    _, _, c2_oracle, indices_oracle = oracle
    assert torch.equal(result.indices, torch.tensor(indices_oracle))
    assert (result.values - c2_oracle).norm() / c2_oracle.norm() < 5e-3


def test_scalar_bias_with_key_chunking_matches_dense_oracle():
    keys, values, queries = _make_data()
    target = 32
    bias = torch.randn(1, 1) * 0.1
    oracle = Oracle(**ORACLE_KWARGS).compute_compacted_cache(keys, values, queries, target, attention_bias=bias)
    result = AMHighestAttentionKeys(key_chunk_size=13).compact(keys, values, queries, target, attention_bias=bias)

    _, beta_oracle, c2_oracle, indices_oracle = oracle
    assert torch.equal(result.indices, torch.tensor(indices_oracle))
    assert torch.allclose(result.beta, beta_oracle, atol=5e-3, rtol=0)
    assert (result.values - c2_oracle).norm() / c2_oracle.norm() < 5e-3


@pytest.mark.parametrize("solver_strategy", ["auto", "materialized", "normal_eq"])
def test_ridge_with_default_lstsq_solver(solver_strategy):
    keys, values, queries = _make_data()
    target = 32
    oracle = Oracle(
        **ORACLE_KWARGS,
        c2_ridge_lambda=1e-3,
    ).compute_compacted_cache(keys, values, queries, target)
    result = AMHighestAttentionKeys(
        c2_ridge_lambda=1e-3,
        solver_strategy=solver_strategy,
    ).compact(keys, values, queries, target)

    _, beta_oracle, c2_oracle, indices_oracle = oracle
    assert torch.equal(result.indices, torch.tensor(indices_oracle))
    assert torch.allclose(result.beta, beta_oracle, atol=5e-3, rtol=0)
    assert (result.values - c2_oracle).norm() / c2_oracle.norm() < 5e-3


def test_compacted_cache_wrapper_and_result_helpers():
    keys, values, queries = _make_data()
    target = 24
    algo = AMHighestAttentionKeys()
    result = algo.compact(keys, values, queries, target, attention_bias=None)
    result.validate(keys.shape[0], keys.shape[1], check_indices=True)
    assert result.target_size == target
    assert len(result.indices_list()) == target
    assert all(0 <= index < keys.shape[0] for index in result.indices_list())

    c1, beta, c2, indices = algo.compute_compacted_cache(keys, values, queries, target)
    assert torch.equal(c1, result.keys)
    assert torch.equal(beta, result.beta)
    assert torch.equal(c2, result.values)
    assert indices == result.indices_list()


# ---------------------------------------------------------------------------
# On-device conjugate-gradient solver
# ---------------------------------------------------------------------------


def test_cg_matches_direct():
    keys, values, queries = _make_data(seq_len=400, num_queries=200, head_dim=16)
    target = 64
    direct = AMHighestAttentionKeys(solver_strategy="normal_eq", linear_solver="direct").compact(
        keys, values, queries, target
    )
    cg = AMHighestAttentionKeys(
        solver_strategy="normal_eq",
        linear_solver="cg",
        cg_max_iters=200,
        cg_rtol=1e-6,
        cg_fallback=False,
    ).compact(keys, values, queries, target)

    assert torch.equal(direct.indices, cg.indices)
    assert torch.allclose(direct.beta, cg.beta, atol=0.1, rtol=0)
    assert (direct.values - cg.values).norm() / direct.values.norm() < 5e-2
    assert _attention_error(keys, values, queries, direct) < 0.5
    assert _attention_error(keys, values, queries, cg) < 0.5
    assert cg.stats["beta_solve"]["method"] == "cg"
    assert cg.stats["c2_solve"]["method"] == "cg"


def test_cg_requires_normal_eq_path():
    keys, values, queries = _make_data(seq_len=64, num_queries=32)
    with pytest.raises(ValueError, match="linear_solver='cg'"):
        AMHighestAttentionKeys(linear_solver="cg", solver_strategy="materialized").compact(keys, values, queries, 8)


def test_cg_requires_enough_queries():
    keys, values, queries = _make_data(seq_len=64, num_queries=8)
    with pytest.raises(ValueError, match="num_queries >= target_size"):
        AMHighestAttentionKeys(linear_solver="cg").compact(keys, values, queries, 32)


def test_cg_iteration_cap_is_reported_not_fatal():
    keys, values, queries = _make_data(seq_len=128, num_queries=64)
    result = AMHighestAttentionKeys(
        solver_strategy="normal_eq",
        linear_solver="cg",
        cg_max_iters=1,
        cg_rtol=1e-12,
        cg_fallback=False,
    ).compact(keys, values, queries, 16)
    assert result.keys.shape == (16, keys.shape[1])
    assert "converged" in result.stats["beta_solve"]
    assert "converged" in result.stats["c2_solve"]


# ---------------------------------------------------------------------------
# Invariance and edge cases
# ---------------------------------------------------------------------------


def test_chunk_size_invariance():
    keys, values, queries = _make_data(seq_len=512, num_queries=200, head_dim=16)
    target = 48
    baseline = AMHighestAttentionKeys(query_chunk_size=200, key_chunk_size=512).compact(keys, values, queries, target)
    chunked = AMHighestAttentionKeys(query_chunk_size=7, key_chunk_size=13).compact(keys, values, queries, target)

    assert torch.equal(baseline.indices, chunked.indices)
    assert torch.allclose(baseline.beta, chunked.beta, atol=1e-4, rtol=0)
    assert (baseline.values - chunked.values).norm() / baseline.values.norm() < 1e-4


def test_zero_target_size():
    keys, values, queries = _make_data(seq_len=64, num_queries=32)
    result = AMHighestAttentionKeys().compact(keys, values, queries, 0)
    assert result.keys.shape == (0, keys.shape[1])
    assert result.values.shape == (0, keys.shape[1])
    assert result.beta.shape == (0,)
    assert result.indices.shape == (0,)
    assert result.stats["solver_strategy_used"] == "none"


def test_target_size_clamped_to_sequence_length():
    keys, values, queries = _make_data(seq_len=64, num_queries=32)
    result = AMHighestAttentionKeys().compact(keys, values, queries, 100)
    assert result.target_size == keys.shape[0]
    assert result.stats["target_size_clamped"] is True


def test_underdetermined_falls_back_to_materialized():
    keys, values, queries = _make_data(seq_len=64, num_queries=8)
    result = AMHighestAttentionKeys().compact(keys, values, queries, 32)
    assert result.stats["solver_strategy_used"] == "materialized"


def test_underdetermined_normal_eq_rejected():
    keys, values, queries = _make_data(seq_len=64, num_queries=8)
    with pytest.raises(ValueError, match="requires num_queries"):
        AMHighestAttentionKeys(solver_strategy="normal_eq").compact(keys, values, queries, 32)


def test_non_contiguous_views():
    keys, values, queries = _make_data(seq_len=64, num_queries=32)
    keys4 = keys.unsqueeze(1).repeat(1, 3, 1)[:, 1, :]
    values4 = values.unsqueeze(1).repeat(1, 3, 1)[:, 1, :]
    queries4 = queries.unsqueeze(1).repeat(1, 3, 1)[:, 1, :]
    assert not keys4.is_contiguous()

    result = AMHighestAttentionKeys().compact(keys4, values4, queries4, 16)
    assert result.keys.shape == (16, keys.shape[1])
    result.validate(keys.shape[0], keys.shape[1])


def test_compaction_quality_on_random_data():
    keys, values, queries = _make_data(seq_len=1024, num_queries=512, head_dim=32)
    target = 128
    algo = AMHighestAttentionKeys()
    result = algo.compact(keys, values, queries, target)
    error = _attention_error(keys, values, queries, result)
    # The synthetic target is only used as a sanity bound, not a quality claim.
    assert math.isfinite(error)
    assert error < 0.5


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_invalid_inputs_raise():
    keys, values, queries = _make_data(seq_len=32, num_queries=16)
    algo = AMHighestAttentionKeys()

    with pytest.raises(ValueError):
        algo.compact(keys, values, queries, -1)
    with pytest.raises(ValueError):
        algo.compact(keys, values, queries, 3.5)
    with pytest.raises(TypeError):
        algo.compact(keys, values, queries, "4")
    with pytest.raises(ValueError):
        algo.compact(keys, values[:, :4], queries, 4)
    with pytest.raises(ValueError):
        algo.compact(keys, values, queries[:, :4], 4)
    with pytest.raises(ValueError):
        algo.compact(keys, values, queries.to(torch.float64), 4)
    with pytest.raises(ValueError):
        algo.compact(keys, values, queries, 4, attention_bias=torch.randn(3))
    with pytest.raises(ValueError):
        AMHighestAttentionKeysConfig(score_method="median")
    with pytest.raises(ValueError):
        AMHighestAttentionKeysConfig(pooling="avgpool", kernel_size=4)
    with pytest.raises(ValueError):
        AMHighestAttentionKeysConfig(linear_solver="gmres")
    with pytest.raises(ValueError):
        AMHighestAttentionKeysConfig(cg_max_iters=0)
    with pytest.raises(ValueError):
        AMHighestAttentionKeysConfig(cg_rtol=0)
    with pytest.raises(ValueError):
        AMHighestAttentionKeysConfig(cg_damping=-1.0)
    with pytest.raises(TypeError):
        AMHighestAttentionKeys(unknown_option=True)


def test_target_size_accepts_integral_float():
    keys, values, queries = _make_data(seq_len=64, num_queries=32)
    result = AMHighestAttentionKeys().compact(keys, values, queries, 16.0)
    assert result.target_size == 16
    assert result.stats["target_size_clamped"] is False


def test_bool_target_non_floating_and_zero_head_dim_rejected():
    keys, values, queries = _make_data(seq_len=32, num_queries=16)
    algo = AMHighestAttentionKeys()
    with pytest.raises(TypeError):
        algo.compact(keys, values, queries, True)
    with pytest.raises(ValueError):
        algo.compact(keys.to(torch.int32), values.to(torch.int32), queries.to(torch.int32), 4)
    empty_dim = torch.randn(32, 0)
    with pytest.raises(ValueError):
        algo.compact(empty_dim, empty_dim, torch.randn(16, 0), 4)


def test_result_validate_rejects_bad_rank_and_index_dtype():
    keys, values, queries = _make_data(seq_len=32, num_queries=16)
    result = AMHighestAttentionKeys().compact(keys, values, queries, 8)
    bad_rank = CompactionResult(
        keys=torch.tensor(1.0),
        beta=result.beta,
        values=result.values,
        indices=result.indices,
    )
    with pytest.raises(ValueError, match="2-D"):
        bad_rank.validate(keys.shape[0], keys.shape[1])
    float_indices = CompactionResult(
        keys=result.keys,
        beta=result.beta,
        values=result.values,
        indices=result.indices.to(torch.float32),
    )
    with pytest.raises(ValueError, match="int64"):
        float_indices.validate(keys.shape[0], keys.shape[1], check_indices=True)


# ---------------------------------------------------------------------------
# Accelerator-specific regression tests
# ---------------------------------------------------------------------------


@pytest.mark.npu
@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU not available",
)
def test_singular_solve_does_not_abort_npu():
    """NPU Cholesky aborts on non-PD input; solve_spd must stay safe."""
    size = 128
    matrix = torch.randn(size, size, device="npu:0")
    matrix = matrix @ matrix.T
    matrix[-1, :] = matrix[0, :]
    matrix[:, -1] = matrix[0, :]
    rhs = torch.randn(size, 8, device="npu:0")

    solution = solve_spd(matrix, rhs, label="singular regression")
    assert solution.shape == rhs.shape
    assert torch.isfinite(solution).all()


@pytest.mark.npu
@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU not available",
)
def test_compact_on_npu():
    generator = torch.Generator().manual_seed(0)
    keys = (torch.randn(512, 32, generator=generator) * 0.5).to("npu:0", torch.bfloat16)
    values = torch.randn(512, 32, generator=generator).to("npu:0", torch.bfloat16)
    queries = torch.randn(256, 32, generator=generator).to("npu:0", torch.bfloat16)

    result = AMHighestAttentionKeys().compact(keys, values, queries, 64)
    assert result.keys.shape == (64, 32)
    assert result.keys.dtype == torch.bfloat16
    assert result.beta.dtype == torch.bfloat16
    result.validate(512, 32)


def test_attention_bias_rejects_masked_rows_and_nonfinite_values():
    keys, values, queries = _make_data(seq_len=64, num_queries=16)
    algo = AMHighestAttentionKeys()
    bad_biases = [
        torch.full((16, 64), float("-inf")),
        torch.cat((torch.full((1, 64), float("-inf")), torch.zeros(15, 64)), dim=0),
        torch.full((1, 64), float("-inf")),
        torch.full((16, 1), float("-inf")),
        torch.full((1, 1), float("-inf")),
        torch.full((16, 64), float("nan")),
        torch.full((16, 64), float("inf")),
    ]
    for bias in bad_biases:
        with pytest.raises(ValueError, match="attention_bias"):
            algo.compact(keys, values, queries, 8, attention_bias=bias)

    # Non-masked -inf entries are valid and must keep the remaining keys usable.
    valid_bias = torch.zeros(16, 64)
    valid_bias[:, -4:] = float("-inf")
    result = algo.compact(keys, values, queries, 8, attention_bias=valid_bias)
    assert torch.isfinite(result.beta).all()
    assert torch.isfinite(result.values).all()


def test_fp16_scores_do_not_overflow():
    head_dim = 32
    queries = torch.full((16, head_dim), 230.0, dtype=torch.float16)
    keys = torch.full((64, head_dim), 230.0, dtype=torch.float16)
    scores = scaled_scores(queries, keys, head_dim**-0.5)
    expected = 230.0 * 230.0 * head_dim * (head_dim**-0.5)
    assert torch.isfinite(scores).all()
    assert torch.allclose(scores, torch.full_like(scores, expected), rtol=1e-5)

    generator = torch.Generator().manual_seed(0)
    keys = (torch.randn(64, head_dim, generator=generator) * 230.0).to(torch.float16)
    values = torch.randn(64, head_dim, generator=generator).to(torch.float16)
    queries = (torch.randn(16, head_dim, generator=generator) * 230.0).to(torch.float16)
    result = AMHighestAttentionKeys(query_chunk_size=7, key_chunk_size=13).compact(keys, values, queries, 8)
    assert torch.isfinite(result.beta).all()
    assert torch.isfinite(result.values).all()


def test_avgpool_excludes_padding_from_average():
    # Position 0 wins the edge average when padding is excluded; position 2
    # only wins if trailing zero padding is counted in the denominator.
    profile = torch.tensor([0.8, 1e-6, 1e-6, 1e-6, 0.05, 0.05])
    keys = torch.zeros(6, 4)
    values = torch.zeros(6, 4)
    queries = torch.zeros(1, 4)
    result = AMHighestAttentionKeys(
        score_method="mean",
        beta_method="zero",
        c2_method="direct",
        pooling="avgpool",
        kernel_size=5,
    ).compact(keys, values, queries, 1, attention_bias=torch.log(profile))
    assert result.indices.tolist() == [0]


def test_underdetermined_normal_eq_with_c2_ridge_matches_batched():
    keys, values, queries = _make_data(seq_len=64, num_queries=8, head_dim=16)
    kwargs = {
        "solver_strategy": "normal_eq",
        "beta_method": "zero",
        "c2_ridge_lambda": 1e-3,
    }
    single = AMHighestAttentionKeys(**kwargs).compact(keys, values, queries, 32)
    batched = BatchedAMHighestAttentionKeys(**kwargs).compact(
        keys.unsqueeze(0), values.unsqueeze(0), queries.unsqueeze(0), 32
    )
    assert single.stats["solver_strategy_used"] == "normal_eq"
    assert torch.isfinite(single.values).all()
    assert torch.equal(single.indices, batched.indices[0])
    assert torch.allclose(single.values, batched.values[0], atol=1e-4, rtol=1e-4)


def test_materialized_guard_checks_estimated_workspace():
    keys, values, queries = _make_data(seq_len=64, num_queries=128, head_dim=128)
    config = AMHighestAttentionKeys(
        solver_strategy="materialized",
        materialize_threshold_bytes=32768,
        max_materialized_bytes=40000,
    )
    with pytest.raises(MemoryError, match="peak workspace"):
        config.compact(keys, values, queries, 64)


def test_pooling_mask_spreading_rejected_for_masked_selection():
    seq_len = 5
    keys = torch.zeros(seq_len, 4)
    values = torch.zeros(seq_len, 4)
    queries = torch.zeros(1, 4)
    bias = torch.tensor([float("-inf"), -20.0, 0.0, -20.0, float("-inf")])
    algo = AMHighestAttentionKeys(
        score_method="mean",
        beta_method="zero",
        c2_method="direct",
        pooling="avgpool",
        kernel_size=5,
    )
    with pytest.raises(ValueError, match="masks every selected key"):
        algo.compact(keys, values, queries, 1, attention_bias=bias)


def test_score_block_stats_reports_actual_bytes():
    keys, values, queries = _make_data(seq_len=4096, num_queries=8, head_dim=8)
    result = AMHighestAttentionKeys(
        score_block_bytes=1024,
        beta_method="zero",
        c2_method="direct",
    ).compact(keys, values, queries, 4)
    assert result.stats["query_chunk_size"] == 4
    assert result.stats["actual_score_block_bytes"] == 4 * 4096 * 4
