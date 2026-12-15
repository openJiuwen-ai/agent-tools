"""
工具函数
"""

import ast
import math
import operator

import httpx
from openjiuwen.core.utils.tool.param import Param
from openjiuwen.core.utils.tool.tool import tool

from .config import *

# 表达式限制：长度、嵌套深度、幂运算指数上限、每步结果规模上限
_MAX_EXPRESSION_LENGTH = 500
_MAX_AST_DEPTH = 100
_MAX_EXPONENT = 1000
_MAX_RESULT_BITS = 8192

# 节点白名单：仅允许数字常量与四则运算（拒绝属性访问/下标/调用/字符串等）
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _check_result_size(value):
    """限制每步运算结果的规模，防止嵌套幂等运算耗尽 CPU/内存"""
    if isinstance(value, int):
        if value.bit_length() > _MAX_RESULT_BITS:
            raise ValueError("result is too large")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("result is not finite")
    return value


def safe_calculate(node, depth: int = 0):
    """基于 AST 白名单的安全算术求值（不使用 eval）"""
    if depth > _MAX_AST_DEPTH:
        raise ValueError("expression is too deeply nested")
    if isinstance(node, ast.Expression):
        return safe_calculate(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        # 拒绝 bool/字符串/字节/复数等非算术常量
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"unsupported constant type: {type(node.value).__name__}")
        return _check_result_size(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = safe_calculate(node.left, depth + 1)
        right = safe_calculate(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent is too large")
        return _check_result_size(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _check_result_size(_UNARY_OPS[type(node.op)](safe_calculate(node.operand, depth + 1)))
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


_safe_calculate = safe_calculate


def _evaluate_expression(expression: str) -> str:
    """安全解析并计算表达式，异常时返回与旧实现一致的错误文案"""
    try:
        if not isinstance(expression, str) or len(expression) > _MAX_EXPRESSION_LENGTH:
            raise ValueError("expression is too long or not a string")
        tree = ast.parse(expression, mode="eval")
        result = safe_calculate(tree)
        return str(result)
    except Exception as e:
        return f'计算失败：{e}'


@tool(
    name="calculator",
    description="用于数学加减乘除计算",
    params=[
        Param(name="expression", description="expression", type="string", required=True)
    ]
)
def calculator(expression: str) -> str:
    """用于数学加减乘除计算"""
    return _evaluate_expression(expression)

@tool(
    name="weather",
    description="按城市+自然语言日期查天气（使用心知天气API）",
    params=[
        Param(name="params", description="params", type="string", required=True)
    ]
)
def weather(params: str) -> str:
    """按城市+自然语言日期查天气（使用心知天气API）"""
    try:
        city = params.split(' ')[0]
        date = params.split(' ')[1]
        day_index = {'今天': 0, '明天': 1, '后天': 2}.get(date, 0)
    except IndexError:
        return f'参数错误：params={params}, 缺失日期或城市'
    url = (
        f'https://api.seniverse.com/v3/weather/daily.json?'
        f'key={SENIVERSE_API_KEY}&location={city}&language=zh-Hans'
        f'&unit=c&start={day_index}&days=1'
    )
    try:
        resp = httpx.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        result = data['results'][0]
        location = result['location']['name']
        daily = result['daily'][0]
        return (
            f"{location} {daily['date']}: {daily['low']}~{daily['high']}°C, "
            f"白天{daily['text_day']}, 夜间{daily['text_night']}"
        )
    except httpx.HTTPStatusError as e:
        return f'天气服务异常：HTTP {e.response.status_code}'
    except (KeyError, IndexError) as e:
        return f'天气数据解析异常：{e}'
    except Exception as e:
        return f'天气服务异常：{e}'

# 工具映射
tool_map = {'Calculator': calculator, 'Weather': weather}


def invoke_tool(tool_name: str, arg: str) -> str:
    """
    调用工具的辅助函数

    openJiuwen 的 @tool 装饰器返回 LocalFunction，
    需要通过 .invoke(inputs={param_name: arg}) 调用。
    此函数自动处理参数名映射。
    """
    tool_func = tool_map.get(tool_name)
    if tool_func is None:
        return f"未知工具: {tool_name}"
    # 获取工具的第一个参数名
    if hasattr(tool_func, "params") and tool_func.params:
        param_name = tool_func.params[0].name
    else:
        param_name = "input"
    return tool_func.invoke(inputs={param_name: arg})
