# -*- coding: utf-8 -*-
"""calculator 结果规模上限单元测试

同时覆盖两份重复实现（行为必须一致）：
- example/langgraph/react_agent/tools/calculator.py
- example/jiuwen_react_agent/agent/tools.py

第三方依赖（langchain_core / openjiuwen / 相对导入 config）以桩模块替代，
仅测试纯算术求值逻辑，不触发网络。
"""
import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
CALC_LANGGRAPH = EXAMPLE_DIR / "langgraph" / "react_agent" / "tools" / "calculator.py"
CALC_JIUWEN = EXAMPLE_DIR / "jiuwen_react_agent" / "agent" / "tools.py"


def _install_stubs():
    # langchain_core.tools.tool：恒等装饰器
    if "langchain_core" not in sys.modules:
        lc = types.ModuleType("langchain_core")
        lc.__path__ = []
        lc_tools = types.ModuleType("langchain_core.tools")

        def _tool(func=None, **kwargs):
            if callable(func):
                return func

            def deco(f):
                return f

            return deco

        lc_tools.tool = _tool
        lc.tools = lc_tools
        sys.modules["langchain_core"] = lc
        sys.modules["langchain_core.tools"] = lc_tools

    # openjiuwen.core.utils.tool.{param,tool}：Param 记录参数，tool 恒等装饰
    if "openjiuwen" not in sys.modules:
        ow = types.ModuleType("openjiuwen")
        ow.__path__ = []
        ow_core = types.ModuleType("openjiuwen.core")
        ow_core.__path__ = []
        ow_utils = types.ModuleType("openjiuwen.core.utils")
        ow_utils.__path__ = []
        ow_tool_pkg = types.ModuleType("openjiuwen.core.utils.tool")
        ow_tool_pkg.__path__ = []
        ow_param = types.ModuleType("openjiuwen.core.utils.tool.param")

        class Param:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        ow_param.Param = Param
        ow_tool_mod = types.ModuleType("openjiuwen.core.utils.tool.tool")

        def _tool2(func=None, **kwargs):
            if callable(func):
                return func

            def deco(f):
                return f

            return deco

        ow_tool_mod.tool = _tool2
        for name, mod in [
            ("openjiuwen", ow), ("openjiuwen.core", ow_core),
            ("openjiuwen.core.utils", ow_utils),
            ("openjiuwen.core.utils.tool", ow_tool_pkg),
            ("openjiuwen.core.utils.tool.param", ow_param),
            ("openjiuwen.core.utils.tool.tool", ow_tool_mod),
        ]:
            sys.modules[name] = mod

    # jiuwen_react_agent.agent.config：仅含 weather 所需常量
    if "lg2stub" not in sys.modules:
        pkg_agent = types.ModuleType("lg2stub")
        pkg_agent.__path__ = []
        sub_agent = types.ModuleType("lg2stub.agent")
        sub_agent.__path__ = [str(CALC_JIUWEN.parent)]
        cfg = types.ModuleType("lg2stub.agent.config")
        cfg.SENIVERSE_API_KEY = "stub-key"
        for name, mod in [
            ("lg2stub", pkg_agent), ("lg2stub.agent", sub_agent),
            ("lg2stub.agent.config", cfg),
        ]:
            sys.modules[name] = mod


def _load(name: str, path: Path):
    _install_stubs()
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mods():
    return [
        _load("lg2stub_langgraph_calculator", CALC_LANGGRAPH),
        # 名字带包前缀，使 tools.py 的 `from .config import *` 命中桩包
        _load("lg2stub.agent.tools", CALC_JIUWEN),
    ]


def _eval(mod, expression: str):
    return mod._safe_calculate(ast.parse(expression, mode="eval"))


class TestResultSizeLimit:
    def test_nested_power_small_samples_ok(self, mods):
        for mod in mods:
            assert _eval(mod, "((2**10)**2)") == 1048576
            assert _eval(mod, "2**10") == 1024
            assert _eval(mod, "9**1000") == 9 ** 1000  # 指数边界内正常
            assert _eval(mod, "((2**20)**20)**20") == 2 ** 8000  # 8001 bit，仍在上限内

    def test_nested_power_over_limit_fails_fast(self, mods):
        for mod in mods:
            # 9**999 通过校验后，(9**999)**999 结果远超上限，必须快速失败
            with pytest.raises(ValueError, match="result is too large"):
                _eval(mod, "(9**999)**999")
            # 中间层超限即拦截
            with pytest.raises(ValueError, match="result is too large"):
                _eval(mod, "((2**20)**20)**21")
            # 指数在限内但结果规模超限同样拦截（2**9900 为 9901 bit > 8192）
            with pytest.raises(ValueError, match="result is too large"):
                _eval(mod, "(2**100)**99")

    def test_float_non_finite_rejected(self, mods):
        for mod in mods:
            with pytest.raises(ValueError, match="not finite"):
                _eval(mod, "1e308*10")
            with pytest.raises(ValueError, match="not finite"):
                _eval(mod, "1e999")  # 字面量即 inf

    def test_existing_limits_kept(self, mods):
        for mod in mods:
            with pytest.raises(ValueError, match="exponent is too large"):
                _eval(mod, "2**1001")
            with pytest.raises(ValueError, match="too deeply nested"):
                _eval(mod, "1+" * 200 + "1")
            with pytest.raises(ValueError, match="unsupported syntax"):
                _eval(mod, "1 .__class__")

    def test_tool_level_behavior(self, mods):
        for mod in mods:
            calc = mod.calculator
            assert calc("((2**10)**2)") == "1048576"
            assert calc("(9**999)**999") == "计算失败：result is too large"
            assert calc("1e308*10") == "计算失败：result is not finite"
            long_expr = "1" + "0" * 500
            assert "计算失败" in calc(long_expr)

    def test_both_implementations_consistent(self, mods):
        a, b = mods
        for expr in (
            "1+2*3", "((2**10)**2)", "9**1000", "-(3**5)",
            "10/4", "10//3", "10%3",
        ):
            assert _eval(a, expr) == _eval(b, expr), expr
        for expr in ("(9**999)**999", "1e308*10", "2**1001"):
            with pytest.raises(ValueError):
                _eval(a, expr)
            with pytest.raises(ValueError):
                _eval(b, expr)
