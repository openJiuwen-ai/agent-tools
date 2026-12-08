"""Security regression tests for bounded prefix tracking cache in WorkloadWeightedAlgorithm."""

from __future__ import annotations

from unittest.mock import MagicMock

from openjiuwentools.infer_router.routing.load_balance import (
    PrefixUpdateParams,
    WorkloadWeightedAlgorithm,
)


def _make_algo(max_prefix_entries: int = 8) -> WorkloadWeightedAlgorithm:
    return WorkloadWeightedAlgorithm(
        kv_cache_manager=MagicMock(),
        worker_manager=None,
        max_prefix_entries=max_prefix_entries,
    )


def test_prefix_tracking_and_meta_stay_bounded_under_high_cardinality_ids():
    algo = _make_algo(max_prefix_entries=16)
    for i in range(100):
        algo.update_prefix(
            PrefixUpdateParams(
                prefix_id=f"prefix-{i}",
                worker_id="worker-1",
                initial_reuse_budget=3,
                decode_cost=2.0,
                prefill_cost=1.0,
                iat_factor=1.0,
            )
        )

    assert len(algo.prefix_tracking) == 16
    assert len(algo.prefix_meta) == 16
    assert set(algo.prefix_tracking.keys()) == set(algo.prefix_meta.keys())
    # Oldest entries evicted, newest retained
    assert "prefix-0" not in algo.prefix_tracking
    assert "prefix-83" not in algo.prefix_tracking
    assert "prefix-84" in algo.prefix_tracking
    assert "prefix-99" in algo.prefix_tracking


def test_get_prefix_refreshes_lru_order():
    algo = _make_algo(max_prefix_entries=3)
    for pid in ("a", "b", "c"):
        algo.update_prefix(
            PrefixUpdateParams(
                prefix_id=pid,
                worker_id="w1",
                initial_reuse_budget=2,
            )
        )

    # Touch "a" so "b" becomes the least-recently-used entry
    worker, budget = algo.get_prefix("a")
    assert worker == "w1"
    assert budget == 1

    algo.update_prefix(
        PrefixUpdateParams(
            prefix_id="d",
            worker_id="w2",
            initial_reuse_budget=2,
        )
    )

    assert set(algo.prefix_tracking.keys()) == {"a", "c", "d"}
    assert set(algo.prefix_meta.keys()) == {"a", "c", "d"}
    assert "b" not in algo.prefix_tracking
    assert "b" not in algo.prefix_meta
