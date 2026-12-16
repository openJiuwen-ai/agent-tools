"""Unit tests for infer-router check_config (stdlib + optional yaml)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "openjiuwentools"
    / "infer_router"
    / "check_config.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("infer_router_check_config", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cc():
    return _load_module()


def _settings(**overrides):
    data = {
        "host": "0.0.0.0",
        "port": 8000,
        "worker_discovery_type": "config",
        "worker_config_path": "workers.json",
        "admission_mode": "static",
        "kv_event_mode": "inner_event",
        "load_balancing_algorithm": "weighted",
        "etcd_hosts": ["localhost"],
        "etcd_port": 2379,
        "etcd_password": "super-secret",
    }
    data.update(overrides)
    return data


def _workers(*urls):
    items = []
    for i, url in enumerate(urls, start=1):
        items.append(
            {
                "worker_id": f"w{i}",
                "model": "qwen",
                "url": url,
                "worker_type": "combined",
                "total_tokens": 1024,
            }
        )
    return {"workers": items}


def test_redact_password(cc):
    redacted = cc.redact_settings(_settings())
    assert redacted["etcd_password"] == "***"
    assert redacted["port"] == 8000


def test_ok_workers_file(tmp_path: Path, cc):
    workers = tmp_path / "workers.json"
    workers.write_text(json.dumps(_workers("http://127.0.0.1:8001")), encoding="utf-8")
    report = cc.check_config(_settings(worker_config_path=str(workers)))
    assert report.exit_code() == 0
    assert report.worker_count == 1
    text = cc.format_report(report)
    assert "OK" in text
    assert "etcd_password" in text or "redacted" in text


def test_missing_workers_file(tmp_path: Path, cc):
    report = cc.check_config(_settings(worker_config_path=str(tmp_path / "missing.json")))
    assert report.exit_code() == 1
    assert any("not found" in item.message for item in report.errors)


def test_invalid_enums(cc):
    report = cc.check_config(
        _settings(
            worker_discovery_type="k8s",
            admission_mode="maybe",
            load_balancing_algorithm="random",
            port=70000,
        )
    )
    paths = {item.path for item in report.errors}
    assert "worker_discovery_type" in paths
    assert "admission_mode" in paths
    assert "load_balancing_algorithm" in paths
    assert "port" in paths
    # invalid discovery type should not require a local worker file
    assert "worker_config_path" not in paths


def test_bad_worker_entries(tmp_path: Path, cc):
    workers = tmp_path / "workers.json"
    payload = {
        "workers": [
            {"worker_id": "dup", "model": "qwen", "url": "not-a-url", "worker_type": "gpu"},
            {"worker_id": "dup", "model": "qwen", "url": "http://127.0.0.1:9"},
        ]
    }
    workers.write_text(json.dumps(payload), encoding="utf-8")
    report = cc.check_config(_settings(worker_config_path=str(workers)))
    paths = {item.path for item in report.errors}
    assert any(p.endswith(".url") for p in paths)
    assert any(p.endswith(".worker_type") for p in paths)
    assert any("duplicate" in item.message for item in report.errors)


def test_etcd_requires_hosts(cc):
    report = cc.check_config(
        _settings(worker_discovery_type="etcd", etcd_hosts=[], worker_config_path="unused.json")
    )
    assert any(item.path == "etcd_hosts" for item in report.errors)
    # etcd mode should not require a local worker file
    assert not any(item.path == "worker_config_path" for item in report.errors)


def test_empty_workers_list(tmp_path: Path, cc):
    workers = tmp_path / "workers.json"
    workers.write_text(json.dumps({"workers": []}), encoding="utf-8")
    report = cc.check_config(_settings(worker_config_path=str(workers)))
    assert report.exit_code() == 1
    assert any("empty" in item.message for item in report.errors)


def test_missing_settings_file_is_error(tmp_path: Path, cc):
    missing = tmp_path / "no-such-router.yaml"
    report = cc.check_config(_settings(), config_path=str(missing))
    assert report.exit_code() == 1
    assert any(item.path == "config" and "not found" in item.message for item in report.errors)


def test_prefix_aware_algorithm_is_allowed(tmp_path: Path, cc):
    workers = tmp_path / "workers.json"
    workers.write_text(json.dumps(_workers("http://127.0.0.1:8001")), encoding="utf-8")
    report = cc.check_config(
        _settings(
            worker_config_path=str(workers),
            load_balancing_algorithm="prefix_aware",
            prefill_load_balancing_algorithm="latency_predict",
        )
    )
    assert report.exit_code() == 0


def test_non_string_worker_id_is_error(tmp_path: Path, cc):
    workers = tmp_path / "workers.json"
    payload = {
        "workers": [
            {
                "worker_id": {"name": "w1"},
                "model": "qwen",
                "url": "http://127.0.0.1:8001",
            }
        ]
    }
    workers.write_text(json.dumps(payload), encoding="utf-8")
    report = cc.check_config(_settings(worker_config_path=str(workers)))
    assert report.exit_code() == 1
    assert any("must be a string" in item.message for item in report.errors)


def test_run_check_writes_report(tmp_path: Path, cc, capsys):
    workers = tmp_path / "workers.json"
    workers.write_text(json.dumps(_workers("http://127.0.0.1:8001")), encoding="utf-8")
    code = cc.run_check(_settings(worker_config_path=str(workers)))
    assert code == 0
    out = capsys.readouterr().out
    assert "OK" in out
    assert "1 entries" in out

