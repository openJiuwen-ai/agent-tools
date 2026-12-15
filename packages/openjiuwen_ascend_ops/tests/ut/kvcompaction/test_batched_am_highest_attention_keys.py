"""Tests for the batched (multi-head) AM-HighestAttnKeys implementation."""

from __future__ import annotations

import pytest
import torch

from openjiuwentools.kvcompaction import (
    AMHighestAttentionKeys,
    AMHighestAttentionKeysConfig,
    BatchedAMHighestAttentionKeys,
    BatchedCompactionResult,
)
from openjiuwentools.kvcompaction.algorithms.batched_am_highest_attention_keys import (
    _accumulate_gram,
)
from openjiuwentools.kvcompaction.core.attention import (
    blockwise_compacted_attention_batched,
    blockwise_softmax_attention_batched,
    scaled_scores_batched,
)


def _data(batch=3, seq_len=256, num_queries=128, head_dim=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(batch, seq_len, head_dim, generator=generator) * 0.5
    values = torch.randn(batch, seq_len, head_dim, generator=generator)
    queries = torch.randn(batch, num_queries, head_dim, generator=generator)
    return keys, values, queries


def _per_head(keys, values, queries, target, **config):
    algorithm = AMHighestAttentionKeys(solver_strategy="normal_eq", **config)
    results = [algorithm.compact(keys[i], values[i], queries[i], target) for i in range(keys.shape[0])]
    return (
        torch.stack([result.keys for result in results]),
        torch.stack([result.beta for result in results]),
        torch.stack([result.values for result in results]),
        torch.stack([result.indices for result in results]),
    )


def _align(expected_indices, indices, tensor):
    """Align a per-head tensor to ``indices`` using the expected order."""
    out = []
    for head in range(indices.shape[0]):
        order = expected_indices[head].tolist()
        position = {int(value): pos for pos, value in enumerate(order)}
        order = torch.tensor([position[int(value)] for value in indices[head].tolist()], dtype=torch.long)
        out.append(tensor[head].index_select(0, order))
    return torch.stack(out)


@pytest.mark.parametrize("linear_solver", ["direct", "cg"])
def test_batched_matches_per_head(linear_solver):
    keys, values, queries = _data()
    target = 32
    batched = BatchedAMHighestAttentionKeys(
        solver_strategy="normal_eq",
        linear_solver=linear_solver,
        cg_max_iters=200,
        cg_rtol=1e-8,
        cg_fallback=False,
    ).compact(keys, values, queries, target)
    c1_expected, beta_expected, c2_expected, idx_expected = _per_head(
        keys,
        values,
        queries,
        target,
        linear_solver=linear_solver,
        cg_max_iters=200,
        cg_rtol=1e-8,
        cg_fallback=False,
    )

    overlap = [
        len(set(batched.indices[i].tolist()) & set(idx_expected[i].tolist())) / target for i in range(keys.shape[0])
    ]
    assert all(value == 1.0 for value in overlap)
    beta_aligned = _align(idx_expected, batched.indices, beta_expected)
    c2_aligned = _align(idx_expected, batched.indices, c2_expected)
    assert (
        batched.keys - torch.gather(keys, 1, batched.indices.unsqueeze(-1).expand(-1, -1, keys.shape[2]))
    ).abs().max() == 0
    assert (batched.beta - beta_aligned).abs().max() < 0.1
    assert (batched.values - c2_aligned).norm() / c2_aligned.norm() < 0.05

    # End-to-end output comparison.
    original = blockwise_softmax_attention_batched(queries, keys, values, query_chunk_size=32, key_chunk_size=64)
    compacted = blockwise_compacted_attention_batched(
        queries, batched.keys, batched.beta, batched.values, query_chunk_size=32
    )
    relative = (compacted - original).norm(dim=(1, 2)) / original.norm(dim=(1, 2)).clamp_min(1e-12)
    assert relative.max() < 0.5


@pytest.mark.parametrize(
    "config_kwargs",
    [
        {"score_method": "mean"},
        {"score_method": "max"},
        {"beta_method": "zero", "c2_method": "direct"},
        {"pooling": "avgpool", "kernel_size": 5},
        {"pooling": "maxpool", "kernel_size": 5},
        {"c2_ridge_lambda": 1e-3},
    ],
)
def test_batched_variants_match_per_head(config_kwargs):
    keys, values, queries = _data()
    target = 32
    batched = BatchedAMHighestAttentionKeys(linear_solver="direct", **config_kwargs).compact(
        keys, values, queries, target
    )
    c1_expected, beta_expected, c2_expected, idx_expected = _per_head(
        keys, values, queries, target, linear_solver="direct", **config_kwargs
    )
    for head in range(keys.shape[0]):
        assert set(batched.indices[head].tolist()) == set(idx_expected[head].tolist())
    beta_aligned = _align(idx_expected, batched.indices, beta_expected)
    c2_aligned = _align(idx_expected, batched.indices, c2_expected)
    assert (
        batched.keys - torch.gather(keys, 1, batched.indices.unsqueeze(-1).expand(-1, -1, keys.shape[2]))
    ).abs().max() == 0
    assert (batched.beta - beta_aligned).abs().max() < 0.1
    assert (batched.values - c2_aligned).norm() / c2_aligned.norm() < 0.05


@pytest.mark.parametrize("bias_kind", ["per_key", "broadcast_key", "per_query", "per_query_scalar"])
def test_batched_attention_bias(bias_kind):
    keys, values, queries = _data()
    batch, seq_len = keys.shape[0], keys.shape[1]
    num_queries = queries.shape[1]
    if bias_kind == "per_key":
        bias = torch.randn(batch, seq_len) * 0.1
        per_head_bias = [bias[i] for i in range(batch)]
    elif bias_kind == "broadcast_key":
        bias = torch.randn(batch, 1, seq_len) * 0.1
        per_head_bias = [bias[i] for i in range(batch)]
    elif bias_kind == "per_query":
        bias = torch.randn(batch, num_queries, seq_len) * 0.1
        per_head_bias = [bias[i] for i in range(batch)]
    else:
        bias = torch.randn(batch, num_queries, 1) * 0.1
        per_head_bias = [bias[i] for i in range(batch)]

    batched = BatchedAMHighestAttentionKeys().compact(keys, values, queries, 32, attention_bias=bias)
    algorithm = AMHighestAttentionKeys()
    results = [
        algorithm.compact(keys[i], values[i], queries[i], 32, attention_bias=per_head_bias[i]) for i in range(batch)
    ]
    idx_expected = torch.stack([result.indices for result in results])
    for head in range(batch):
        assert set(batched.indices[head].tolist()) == set(idx_expected[head].tolist())


def test_batched_scalar_attention_bias():
    keys, values, queries = _data()
    batch = keys.shape[0]
    bias = torch.randn(batch, 1, 1) * 0.1
    batched = BatchedAMHighestAttentionKeys(key_chunk_size=13).compact(keys, values, queries, 32, attention_bias=bias)
    results = [
        AMHighestAttentionKeys(key_chunk_size=13).compact(
            keys[head], values[head], queries[head], 32, attention_bias=bias[head]
        )
        for head in range(batch)
    ]
    for head, result in enumerate(results):
        assert set(batched.indices[head].tolist()) == set(result.indices.tolist())


def test_gram_accumulation_backends_match():
    generator = torch.Generator().manual_seed(0)
    block = torch.randn(3, 7, 11, generator=generator)
    expected = torch.zeros(3, 11, 11)
    _accumulate_gram(expected, block, per_head=False)
    per_head = torch.zeros_like(expected)
    _accumulate_gram(per_head, block, per_head=True)
    assert torch.allclose(expected, per_head, atol=1e-5, rtol=1e-5)


def test_batched_score_budget_is_total():
    keys, values, queries = _data(batch=3, seq_len=1024, num_queries=128)
    config = AMHighestAttentionKeysConfig(
        score_block_bytes=2 * 1024 * 1024,
        solve_block_bytes=2 * 1024 * 1024,
    )
    result = BatchedAMHighestAttentionKeys(config).compact(keys, values, queries, 32)
    assert result.stats["effective_score_block_bytes"] == 2 * 1024 * 1024
    assert result.stats["effective_solve_block_bytes"] == 2 * 1024 * 1024
    assert result.stats["query_chunk_size"] == 128
    assert result.stats["solve_chunk_size"] == 128


def test_batched_score_chunk_has_minimum_width():
    keys, values, queries = _data(batch=2, seq_len=4096, num_queries=128)
    config = AMHighestAttentionKeysConfig(score_block_bytes=1024)
    result = BatchedAMHighestAttentionKeys(config).compact(keys, values, queries, 32)
    assert result.stats["query_chunk_size"] == 64
    assert result.stats["actual_score_block_bytes"] == 2 * 64 * 4096 * 4


def test_batched_zero_beta_direct_values():
    keys, values, queries = _data()
    result = BatchedAMHighestAttentionKeys(beta_method="zero", c2_method="direct").compact(keys, values, queries, 32)
    expected = torch.gather(values, 1, result.indices.unsqueeze(-1).expand(-1, -1, values.shape[2]))
    assert torch.equal(result.values, expected)
    assert torch.equal(result.beta, torch.zeros_like(result.beta))
    assert result.stats["solver_strategy_used"] == "none"


def test_batched_edge_cases():
    keys, values, queries = _data(seq_len=64, num_queries=64)
    algorithm = BatchedAMHighestAttentionKeys()

    empty = algorithm.compact(keys, values, queries, 0)
    assert empty.keys.shape == (keys.shape[0], 0, keys.shape[2])
    assert empty.beta.shape == (keys.shape[0], 0)
    assert empty.indices.shape == (keys.shape[0], 0)

    clamped = algorithm.compact(keys, values, queries, 100)
    assert clamped.keys.shape == (keys.shape[0], 64, keys.shape[2])
    assert clamped.stats["target_size_clamped"] is True


def test_batched_compute_compacted_cache_and_cg_validation():
    keys, values, queries = _data(seq_len=64, num_queries=8)
    algorithm = BatchedAMHighestAttentionKeys(linear_solver="cg")
    with pytest.raises(ValueError, match="num_queries >= target_size"):
        algorithm.compact(keys, values, queries, 32)

    keys, values, queries = _data()
    algorithm = BatchedAMHighestAttentionKeys()
    result = algorithm.compact(keys, values, queries, 32)
    c1, beta, c2, indices = algorithm.compute_compacted_cache(keys, values, queries, 32)
    assert torch.equal(c1, result.keys)
    assert torch.equal(beta, result.beta)
    assert torch.equal(c2, result.values)
    assert torch.equal(indices, result.indices)


def test_batched_underdetermined_gram_path_is_rejected():
    keys, values, queries = _data(seq_len=64, num_queries=8)
    with pytest.raises(ValueError, match="requires num_queries >= target_size"):
        BatchedAMHighestAttentionKeys().compact(keys, values, queries, 32)
    direct = BatchedAMHighestAttentionKeys(beta_method="zero", c2_method="direct").compact(keys, values, queries, 32)
    assert direct.keys.shape == (keys.shape[0], 32, keys.shape[2])
    ridged = BatchedAMHighestAttentionKeys(beta_method="zero", c2_ridge_lambda=1e-3).compact(keys, values, queries, 32)
    assert torch.isfinite(ridged.values).all()


def test_batched_rejects_heterogeneous_policy():
    keys, values, queries = _data()
    with pytest.raises(TypeError):
        BatchedAMHighestAttentionKeys().compact(keys, values, queries, torch.tensor([8, 8, 8]))
    with pytest.raises(ValueError):
        BatchedAMHighestAttentionKeys(solver_strategy="materialized")


def test_batched_additional_input_validation():
    keys, values, queries = _data(seq_len=32, num_queries=16)
    algorithm = BatchedAMHighestAttentionKeys()
    with pytest.raises(TypeError):
        algorithm.compact(keys, values, queries, True)
    with pytest.raises(ValueError):
        algorithm.compact(keys.to(torch.int32), values.to(torch.int32), queries.to(torch.int32), 4)
    empty_dim = torch.randn(keys.shape[0], 32, 0)
    with pytest.raises(ValueError):
        algorithm.compact(empty_dim, empty_dim, torch.randn(keys.shape[0], 16, 0), 4)


def test_batched_result_validate_rejects_float_indices():
    keys, values, queries = _data(seq_len=32, num_queries=16)
    result = BatchedAMHighestAttentionKeys().compact(keys, values, queries, 8)
    bad = BatchedCompactionResult(
        keys=result.keys,
        beta=result.beta,
        values=result.values,
        indices=result.indices.to(torch.float32),
    )
    with pytest.raises(ValueError, match="int64"):
        bad.validate(keys.shape[1], keys.shape[2], check_indices=True)


def test_batched_invalid_shapes():
    keys, values, queries = _data()
    algorithm = BatchedAMHighestAttentionKeys()
    with pytest.raises(ValueError):
        algorithm.compact(keys[0], values[0], queries[0], 8)
    with pytest.raises(ValueError):
        algorithm.compact(keys, values, queries[:2], 8)
    with pytest.raises(ValueError):
        algorithm.compact(keys, values[:, :100], queries, 8)


@pytest.mark.npu
@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU not available",
)
def test_batched_on_npu():
    generator = torch.Generator().manual_seed(0)
    batch, seq_len, num_queries, target, head_dim = 2, 512, 256, 64, 32
    keys = (torch.randn(batch, seq_len, head_dim, generator=generator) * 0.5).to("npu:0", torch.bfloat16)
    values = torch.randn(batch, seq_len, head_dim, generator=generator).to("npu:0", torch.bfloat16)
    queries = torch.randn(batch, num_queries, head_dim, generator=generator).to("npu:0", torch.bfloat16)
    result = BatchedAMHighestAttentionKeys(solver_strategy="normal_eq", linear_solver="cg", cg_fallback=False).compact(
        keys, values, queries, target
    )
    assert result.keys.shape == (batch, target, head_dim)
    assert result.beta.shape == (batch, target)
    assert result.keys.dtype == torch.bfloat16
    result.validate(seq_len, head_dim)


def test_batched_attention_bias_rejects_masked_rows_and_nonfinite_values():
    keys, values, queries = _data(seq_len=64, num_queries=16)
    batch = keys.shape[0]
    algo = BatchedAMHighestAttentionKeys()
    bad_biases = [
        torch.full((batch, 64), float("-inf")),
        torch.stack([torch.full((16, 64), float("-inf")), torch.zeros(16, 64)]),
        torch.full((batch, 16, 1), float("-inf")),
        torch.full((batch, 1, 1), float("-inf")),
        torch.full((batch, 16, 64), float("nan")),
        torch.full((batch, 16, 64), float("inf")),
    ]
    for bias in bad_biases:
        with pytest.raises(ValueError, match="attention_bias"):
            algo.compact(keys, values, queries, 8, attention_bias=bias)


def test_batched_fp16_scores_do_not_overflow():
    batch, head_dim = 2, 32
    queries = torch.full((batch, 16, head_dim), 230.0, dtype=torch.float16)
    keys = torch.full((batch, 64, head_dim), 230.0, dtype=torch.float16)
    scores = scaled_scores_batched(queries, keys, head_dim**-0.5)
    expected = 230.0 * 230.0 * head_dim * (head_dim**-0.5)
    assert torch.isfinite(scores).all()
    assert torch.allclose(scores, torch.full_like(scores, expected), rtol=1e-5)

    generator = torch.Generator().manual_seed(0)
    keys = (torch.randn(batch, 64, head_dim, generator=generator) * 230.0).to(torch.float16)
    values = torch.randn(batch, 64, head_dim, generator=generator).to(torch.float16)
    queries = (torch.randn(batch, 16, head_dim, generator=generator) * 230.0).to(torch.float16)
    result = BatchedAMHighestAttentionKeys().compact(keys, values, queries, 8)
    assert torch.isfinite(result.beta).all()
    assert torch.isfinite(result.values).all()


def test_batched_avgpool_excludes_padding_from_average():
    # Position 0 wins the edge average when padding is excluded; position 2
    # only wins if trailing zero padding is counted in the denominator.
    profile = torch.tensor([[0.8, 1e-6, 1e-6, 1e-6, 0.05, 0.05]])
    keys = torch.zeros(1, 6, 4)
    values = torch.zeros(1, 6, 4)
    queries = torch.zeros(1, 1, 4)
    result = BatchedAMHighestAttentionKeys(
        score_method="mean",
        beta_method="zero",
        c2_method="direct",
        pooling="avgpool",
        kernel_size=5,
    ).compact(keys, values, queries, 1, attention_bias=torch.log(profile))
    assert result.indices.tolist() == [[0]]


def test_batched_pooling_mask_spreading_rejected_for_masked_selection():
    seq_len = 5
    keys = torch.zeros(1, seq_len, 4)
    values = torch.zeros(1, seq_len, 4)
    queries = torch.zeros(1, 1, 4)
    bias = torch.tensor([[float("-inf"), -20.0, 0.0, -20.0, float("-inf")]])
    algo = BatchedAMHighestAttentionKeys(
        score_method="mean",
        beta_method="zero",
        c2_method="direct",
        pooling="avgpool",
        kernel_size=5,
    )
    with pytest.raises(ValueError, match="masks every selected key"):
        algo.compact(keys, values, queries, 1, attention_bias=bias)
