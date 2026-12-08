"""Validate infer-router settings and the worker inventory without starting uvicorn."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_stdout_log = logging.getLogger(__name__ + ".stdout")
_stderr_log = logging.getLogger(__name__ + ".stderr")


def _ensure_cli_loggers() -> None:
    if not _stdout_log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        _stdout_log.addHandler(handler)
        _stdout_log.setLevel(logging.INFO)
        _stdout_log.propagate = False
    if not _stderr_log.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        _stderr_log.addHandler(handler)
        _stderr_log.setLevel(logging.INFO)
        _stderr_log.propagate = False


WORKER_TYPES = {"prefill", "decode", "combined"}
DISCOVERY_TYPES = {"config", "etcd"}
ADMISSION_MODES = {"static", "dynamic"}
PD_ADMISSION_MODES = {"auto", "fixed"}
KV_EVENT_MODES = {"inner_event", "worker_event"}
LOAD_BALANCE_ALGOS = {"weighted", "round_robin", "prefix_aware", "latency_predict"}
REDACT_KEYS = {
    "etcd_password",
    "api_key",
    "password",
    "secret",
    "token",
    "authorization",
}


@dataclass
class Issue:
    level: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"level": self.level, "path": self.path, "message": self.message}


@dataclass
class CheckReport:
    config_path: str | None
    worker_config_path: str | None
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    redacted_settings: dict[str, Any] = field(default_factory=dict)
    worker_count: int = 0

    def add_error(self, path: str, message: str) -> None:
        self.errors.append(Issue("error", path, message))

    def add_warning(self, path: str, message: str) -> None:
        self.warnings.append(Issue("warning", path, message))

    def exit_code(self) -> int:
        return 1 if self.errors else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": not self.errors,
            "config_path": self.config_path,
            "worker_config_path": self.worker_config_path,
            "worker_count": self.worker_count,
            "errors": [item.to_dict() for item in self.errors],
            "warnings": [item.to_dict() for item in self.warnings],
            "settings": self.redacted_settings,
        }


def settings_to_dict(settings: Any) -> dict[str, Any]:
    if settings is None:
        return {}
    if isinstance(settings, dict):
        return dict(settings)
    if hasattr(settings, "model_dump"):
        return settings.model_dump()
    if hasattr(settings, "dict"):
        return settings.dict()
    if hasattr(settings, "__dict__"):
        return {
            key: value
            for key, value in vars(settings).items()
            if not key.startswith("_")
        }
    raise TypeError(f"unsupported settings type: {type(settings)!r}")


def redact_settings(data: dict[str, Any]) -> dict[str, Any]:
    redacted: dict[str, Any] = {}
    for key, value in data.items():
        key_l = str(key).lower()
        if any(token in key_l for token in REDACT_KEYS):
            redacted[key] = "***" if value not in (None, "") else value
        elif isinstance(value, dict):
            redacted[key] = redact_settings(value)
        else:
            redacted[key] = value
    return redacted


def _is_port(value: Any) -> bool:
    try:
        port = int(value)
    except (TypeError, ValueError):
        return False
    return 1 <= port <= 65535


def _url_ok(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_settings(settings: dict[str, Any], report: CheckReport) -> None:
    discovery = str(settings.get("worker_discovery_type") or "config").strip()
    if discovery not in DISCOVERY_TYPES:
        report.add_error(
            "worker_discovery_type",
            f"unsupported worker_discovery_type {discovery!r}, expected one of {sorted(DISCOVERY_TYPES)}",
        )

    admission = str(settings.get("admission_mode") or "static").strip()
    if admission not in ADMISSION_MODES:
        report.add_error(
            "admission_mode",
            f"unsupported admission_mode {admission!r}, expected one of {sorted(ADMISSION_MODES)}",
        )

    kv_mode = str(settings.get("kv_event_mode") or "inner_event").strip()
    if kv_mode not in KV_EVENT_MODES:
        report.add_error(
            "kv_event_mode",
            f"unsupported kv_event_mode {kv_mode!r}, expected one of {sorted(KV_EVENT_MODES)}",
        )

    for field_name in (
        "load_balancing_algorithm",
        "prefill_load_balancing_algorithm",
        "decode_load_balancing_algorithm",
    ):
        raw = settings.get(field_name)
        if raw in (None, ""):
            continue
        algo = str(raw).strip()
        if algo not in LOAD_BALANCE_ALGOS:
            report.add_error(
                field_name,
                "unsupported "
                f"{field_name} {algo!r}, expected one of {sorted(LOAD_BALANCE_ALGOS)}",
            )

    for field_name in ("router_pd_prefill_admission_mode", "router_pd_decode_admission_mode"):
        raw = settings.get(field_name)
        if raw in (None, ""):
            continue
        mode = str(raw).strip()
        if mode not in PD_ADMISSION_MODES:
            report.add_error(
                field_name,
                f"unsupported {field_name} {mode!r}, expected one of {sorted(PD_ADMISSION_MODES)}",
            )

    port = settings.get("port")
    if port is not None and not _is_port(port):
        report.add_error("port", f"port must be in 1..65535, got {port!r}")

    etcd_port = settings.get("etcd_port")
    if etcd_port is not None and not _is_port(etcd_port):
        report.add_error("etcd_port", f"etcd_port must be in 1..65535, got {etcd_port!r}")

    if discovery == "etcd":
        hosts = settings.get("etcd_hosts") or []
        if not hosts:
            report.add_error("etcd_hosts", "worker_discovery_type is etcd but etcd_hosts is empty")


def _load_worker_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to read a YAML worker file") from exc
        data = yaml.safe_load(text)
    else:
        raise ValueError(f"unsupported worker file format: {suffix}")
    if not isinstance(data, dict):
        raise ValueError("worker file must be a mapping with a 'workers' list")
    return data


def validate_workers(data: dict[str, Any], report: CheckReport, *, source: str) -> None:
    workers = data.get("workers")
    if workers is None:
        report.add_error(source, "missing 'workers' list")
        return
    if not isinstance(workers, list):
        report.add_error(source, "'workers' must be a list")
        return
    if not workers:
        report.add_error(source, "workers list is empty")
        return

    report.worker_count = len(workers)
    seen_ids: set[str] = set()
    for index, worker in enumerate(workers):
        prefix = f"{source}[{index}]"
        if not isinstance(worker, dict):
            report.add_error(prefix, "worker entry must be a mapping")
            continue
        worker_id = worker.get("worker_id")
        if not isinstance(worker_id, str):
            report.add_error(
                f"{prefix}.worker_id",
                f"worker_id must be a string, got {type(worker_id).__name__}",
            )
        elif not worker_id:
            report.add_error(f"{prefix}.worker_id", "missing worker_id")
        elif worker_id in seen_ids:
            report.add_error(
                f"{prefix}.worker_id",
                f"duplicate worker_id {worker_id!r}",
            )
        else:
            seen_ids.add(worker_id)
        if not worker.get("model"):
            report.add_error(f"{prefix}.model", "missing model")
        url = worker.get("url")
        if not url:
            report.add_error(f"{prefix}.url", "missing url")
        elif not isinstance(url, str) or not _url_ok(url):
            report.add_error(f"{prefix}.url", f"invalid url {url!r}")
        worker_type = str(worker.get("worker_type", "combined")).lower()
        if worker_type not in WORKER_TYPES:
            report.add_error(
                f"{prefix}.worker_type",
                f"unsupported worker_type {worker_type!r}, expected one of {sorted(WORKER_TYPES)}",
            )
        total_tokens = worker.get("total_tokens", worker.get("available_memory"))
        if total_tokens is not None:
            try:
                if int(total_tokens) < 0:
                    report.add_warning(
                        f"{prefix}.total_tokens",
                        f"total_tokens is negative: {total_tokens}",
                    )
            except (TypeError, ValueError):
                report.add_error(
                    f"{prefix}.total_tokens",
                    f"total_tokens must be an integer, got {total_tokens!r}",
                )


def check_config(
    settings: Any,
    *,
    config_path: str | None = None,
    worker_config_path: str | None = None,
) -> CheckReport:
    data = settings_to_dict(settings)
    report = CheckReport(config_path=config_path, worker_config_path=None)
    if config_path is not None and not Path(config_path).is_file():
        report.add_error("config", f"settings file not found: {config_path}")
    report.redacted_settings = redact_settings(data)
    validate_settings(data, report)

    discovery = str(data.get("worker_discovery_type") or "config").strip()
    worker_path = worker_config_path or data.get("worker_config_path") or "workers.json"
    report.worker_config_path = str(worker_path)
    if discovery == "config":
        path = Path(worker_path)
        if not path.is_file():
            report.add_error(
                "worker_config_path",
                f"worker inventory file not found: {path}",
            )
        else:
            try:
                payload = _load_worker_file(path)
            except Exception as exc:
                report.add_error("worker_config_path", f"failed to read {path}: {exc}")
            else:
                try:
                    validate_workers(payload, report, source=str(path))
                except Exception as exc:
                    report.add_error(
                        "worker_config_path",
                        f"failed to validate workers in {path}: {exc}",
                    )
    return report


def format_report(report: CheckReport) -> str:
    lines = [
        f"config: {report.config_path or '(defaults / environment)'}",
        f"workers: {report.worker_config_path or '-'} ({report.worker_count} entries)",
        f"result: {'OK' if not report.errors else 'FAILED'} "
        f"({len(report.errors)} errors, {len(report.warnings)} warnings)",
    ]
    for item in report.errors:
        lines.append(f"error  {item.path}: {item.message}")
    for item in report.warnings:
        lines.append(f"warning  {item.path}: {item.message}")
    sensitive = [k for k, v in report.redacted_settings.items() if v == "***"]
    if sensitive:
        lines.append("redacted: " + ", ".join(sorted(sensitive)))
    return "\n".join(lines)


def run_check(settings: Any, *, config_path: str | None = None) -> int:
    report = check_config(settings, config_path=config_path)
    _ensure_cli_loggers()
    _stdout_log.info(format_report(report))
    return report.exit_code()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Check infer-router settings and worker inventory without starting the server."
    )
    parser.add_argument("--config", default=None, help="YAML/JSON settings file")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    settings: Any
    try:
        from openjiuwentools.infer_router.config.config import create_settings

        settings = create_settings(args.config)
    except Exception as exc:
        # Fallback: if the package stack is unavailable, still validate a worker file
        # when the caller only cares about inventory errors after settings load fails.
        _ensure_cli_loggers()
        _stderr_log.error("error  config: failed to load settings: %s", exc)
        return 1

    report = check_config(settings, config_path=args.config)
    _ensure_cli_loggers()
    if args.json:
        _stdout_log.info(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str))
    else:
        _stdout_log.info(format_report(report))
    return report.exit_code()


if __name__ == "__main__":
    raise SystemExit(main())
