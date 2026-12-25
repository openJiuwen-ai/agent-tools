# 数学计算Tool

## 简介

数学计算Tool是一个基于Python的Agent工具组件，支持基础运算、方程求解、统计分析、矩阵运算和微积分计算。

## 使用方法

```python
from math_calculator import MathCalculatorTool

tool = MathCalculatorTool()

# 基础运算
result = tool.calculate(calc_type="basic", expression="2 + 3 * 4")

# 方程求解
result = tool.calculate(calc_type="equation", expression="x^2 - 5x + 6 = 0")

# 统计分析
result = tool.calculate(calc_type="stats", expression="[1,2,3,4,5,6,7,8,9,10]")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "result": 14,
    "expression": "2 + 3 * 4"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```