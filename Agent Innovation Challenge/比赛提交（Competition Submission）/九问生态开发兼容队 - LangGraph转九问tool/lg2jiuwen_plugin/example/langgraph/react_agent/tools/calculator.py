"""
示例工具：计算器
"""

import ast
import operator

from langchain_core.tools import tool

# 表达式限制：长度、嵌套深度、幂运算指数上限
_MAX_EXPRESSION_LENGTH = 500
_MAX_AST_DEPTH = 100
_MAX_EXPONENT = 1000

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


def _safe_calculate(node, depth: int = 0):
    """基于 AST 白名单的安全算术求值（不使用 eval）"""
    if depth > _MAX_AST_DEPTH:
        raise ValueError("expression is too deeply nested")
    if isinstance(node, ast.Expression):
        return _safe_calculate(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        # 拒绝 bool/字符串/字节/复数等非算术常量
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"unsupported constant type: {type(node.value).__name__}")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_calculate(node.left, depth + 1)
        right = _safe_calculate(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent is too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_calculate(node.operand, depth + 1))
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """用于数学加减乘除计算"""
    try:
        if not isinstance(expression, str) or len(expression) > _MAX_EXPRESSION_LENGTH:
            raise ValueError("expression is too long or not a string")
        tree = ast.parse(expression, mode="eval")
        result = _safe_calculate(tree)
        return str(result)
    except Exception as e:
        return f"计算失败：{e}"
