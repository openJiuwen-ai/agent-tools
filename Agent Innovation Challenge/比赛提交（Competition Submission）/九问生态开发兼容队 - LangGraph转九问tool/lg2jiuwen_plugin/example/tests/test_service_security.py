# -*- coding: utf-8 -*-
"""lg2jiuwen_plugin 路径校验、子进程执行与 API Key 校验单元测试"""

import importlib
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
from fastapi import HTTPException

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PLUGIN_ROOT / "src"


def _load_service_module(monkeypatch):
    """在缺少 openjiuwen 运行时依赖时注入最小桩模块后导入 service"""
    monkeypatch.syspath_prepend(str(SRC_DIR))
    if "openjiuwen" not in sys.modules:
        ow = types.ModuleType("openjiuwen")
        ow.__path__ = []
        ow_core = types.ModuleType("openjiuwen.core")
        ow_core.__path__ = []
        ow_rt = types.ModuleType("openjiuwen.core.runtime")
        ow_rt.__path__ = []
        ow_wf = types.ModuleType("openjiuwen.core.runtime.workflow")
        ow_wf.WorkflowRuntime = type("WorkflowRuntime", (), {})
        for name, mod in {
            "openjiuwen": ow,
            "openjiuwen.core": ow_core,
            "openjiuwen.core.runtime": ow_rt,
            "openjiuwen.core.runtime.workflow": ow_wf,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

    if "lg2jiuwen_tool.workflow" not in sys.modules:
        wf_pkg = types.ModuleType("lg2jiuwen_tool.workflow")
        wf_pkg.__path__ = []

        def _stub_build_migration_workflow(llm=None):
            return None

        def _stub_build_simple_migration_workflow():
            return None

        mig_wf = types.ModuleType("lg2jiuwen_tool.workflow.migration_workflow")
        mig_wf.build_migration_workflow = _stub_build_migration_workflow
        mig_wf.build_simple_migration_workflow = _stub_build_simple_migration_workflow
        monkeypatch.setitem(sys.modules, "lg2jiuwen_tool.workflow", wf_pkg)
        monkeypatch.setitem(sys.modules, "lg2jiuwen_tool.workflow.migration_workflow", mig_wf)

    sys.modules.pop("lg2jiuwen_tool.service", None)
    return importlib.import_module("lg2jiuwen_tool.service")


def _load_restful_router(monkeypatch):
    """在隔离 sys.modules 下导入 src.restful_tool_router"""
    monkeypatch.syspath_prepend(str(PLUGIN_ROOT))
    if "src.routers.lg2jiuwen_router" not in sys.modules:
        routers_pkg = types.ModuleType("src.routers")
        routers_pkg.__path__ = []
        lg_router_mod = types.ModuleType("src.routers.lg2jiuwen_router")
        from fastapi import APIRouter

        lg_router_mod.lg2jiuwen_router = types.SimpleNamespace(router=APIRouter())
        monkeypatch.setitem(sys.modules, "src.routers", routers_pkg)
        monkeypatch.setitem(sys.modules, "src.routers.lg2jiuwen_router", lg_router_mod)

    sys.modules.pop("src.restful_tool_router", None)
    return importlib.import_module("src.restful_tool_router")


def test_get_file_content_rejects_absolute_paths(tmp_path, monkeypatch):
    service = _load_service_module(monkeypatch)
    monkeypatch.setenv("BASE_DIR", str(tmp_path))
    (tmp_path / "ok.txt").write_text("hello", encoding="utf-8")

    assert service.get_file_content("ok.txt") == "hello"

    for bad_path in ("/etc/passwd", "\\Windows\\System32", "C:\\Windows\\win.ini", "../secret.txt"):
        with pytest.raises(ValueError):
            service.get_file_content(bad_path)


def test_run_executes_without_shell_and_blocks_injection(tmp_path, monkeypatch):
    service = _load_service_module(monkeypatch)
    monkeypatch.setenv("BASE_DIR", str(tmp_path))

    script = tmp_path / "sub dir" / "hello.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('ok-from-script')", encoding="utf-8")

    with mock.patch.object(service.subprocess, "run", wraps=service.subprocess.run) as spy_run:
        output = service.run("sub dir/hello.py")

    assert "ok-from-script" in output
    spy_run.assert_called_once()
    args, kwargs = spy_run.call_args
    assert isinstance(args[0], list)
    assert args[0][1] == str(script.resolve())
    assert kwargs["shell"] is False

    # 含 shell 元字符的文件名不会触发命令注入（直接按文件路径校验并拒绝）
    with pytest.raises(ValueError):
        service.run("sub dir/hello.py && echo pwned")


def test_run_raises_on_nonzero_exit(tmp_path, monkeypatch):
    service = _load_service_module(monkeypatch)
    monkeypatch.setenv("BASE_DIR", str(tmp_path))

    script = tmp_path / "fail.py"
    script.write_text("import sys; sys.stderr.write('boom'); sys.exit(2)", encoding="utf-8")

    with pytest.raises(RuntimeError, match="exit 2"):
        service.run("fail.py")


@pytest.mark.asyncio
async def test_verify_plugin_api_key_constant_time(monkeypatch):
    router_mod = _load_restful_router(monkeypatch)
    monkeypatch.setenv("PLUGIN_API_KEY", "secret-token-123")

    await router_mod.verify_plugin_api_key(x_api_key="secret-token-123", authorization=None)
    await router_mod.verify_plugin_api_key(x_api_key=None, authorization="Bearer secret-token-123")

    with pytest.raises(HTTPException) as exc_info:
        await router_mod.verify_plugin_api_key(x_api_key="wrong", authorization=None)
    assert exc_info.value.status_code == 401
