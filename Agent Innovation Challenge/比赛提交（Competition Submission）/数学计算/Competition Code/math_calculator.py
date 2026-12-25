import json
import math
import re
import time
from datetime import datetime
from typing import Dict, Any, Optional, List


class MathCalculatorTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

    def _safe_eval_basic(self, expression: str) -> float:
        allowed = re.match(r'^[\d\s+\-*/().%^]+$', expression)
        if not allowed:
            raise ValueError("表达式包含不允许的字符")

        expr = expression.replace('^', '**')
        result = eval(expr, {"__builtins__": {}}, {"math": math})
        return result

    def _solve_quadratic(self, a: float, b: float, c: float) -> Dict:
        discriminant = b**2 - 4*a*c
        if discriminant < 0:
            real_part = round(-b / (2*a), 4)
            imag_part = round(math.sqrt(-discriminant) / (2*a), 4)
            return {"solutions": [f"{real_part} + {imag_part}i", f"{real_part} - {imag_part}i"],
                    "type": "complex", "discriminant": discriminant}
        elif discriminant == 0:
            x = round(-b / (2*a), 4)
            return {"solutions": [x], "type": "real_double", "discriminant": 0}
        else:
            x1 = round((-b + math.sqrt(discriminant)) / (2*a), 4)
            x2 = round((-b - math.sqrt(discriminant)) / (2*a), 4)
            return {"solutions": [x1, x2], "type": "real_distinct", "discriminant": discriminant}

    def _solve_linear(self, a: float, b: float) -> Dict:
        if a == 0:
            if b == 0:
                return {"solutions": ["无穷多解"], "type": "infinite"}
            return {"solutions": [], "type": "no_solution"}
        x = round(-b / a, 4)
        return {"solutions": [x], "type": "unique"}

    def _parse_equation(self, expression: str) -> Dict:
        expression = expression.replace(' ', '')
        if '=' not in expression:
            return {"error": "方程必须包含等号"}

        left, right = expression.split('=', 1)
        if '^2' in left:
            match = re.match(r'([+-]?\d*\.?\d*)x\^2([+-]?\d*\.?\d*)x([+-]?\d*\.?\d*)', left)
            if match:
                a = float(match.group(1) or '1') if match.group(1) not in ['', '+', '-'] else float(match.group(1) + '1')
                b = float(match.group(2) or '0')
                c = float(match.group(3) or '0') - float(right or '0')
                return self._solve_quadratic(a, b, c)
        elif 'x' in left:
            match = re.match(r'([+-]?\d*\.?\d*)x([+-]?\d*\.?\d*)', left)
            if match:
                a = float(match.group(1) or '1') if match.group(1) not in ['', '+', '-'] else float(match.group(1) + '1')
                b = float(match.group(2) or '0') - float(right or '0')
                return self._solve_linear(a, b)

        return {"error": "无法解析方程格式"}

    def _calculate_stats(self, data: List[float]) -> Dict:
        n = len(data)
        if n == 0:
            return {"error": "数据不能为空"}

        mean = sum(data) / n
        sorted_data = sorted(data)
        if n % 2 == 0:
            median = (sorted_data[n//2-1] + sorted_data[n//2]) / 2
        else:
            median = sorted_data[n//2]

        variance = sum((x - mean)**2 for x in data) / n
        std_dev = math.sqrt(variance)

        data_range = max(data) - min(data)

        n_sum = sum(data)
        n_sum_sq = sum(x**2 for x in data)
        if n * n_sum_sq - n_sum**2 != 0:
            skewness = (n * sum(x**3 for x in data) - 3 * n_sum * n_sum_sq + 2 * n_sum**3) / \
                       (n * (n * n_sum_sq - n_sum**2)**1.5)
        else:
            skewness = 0

        return {"count": n, "mean": round(mean, 4), "median": round(median, 4),
                "variance": round(variance, 4), "std_dev": round(std_dev, 4),
                "min": min(data), "max": max(data), "range": round(data_range, 4),
                "sum": round(sum(data), 4), "skewness": round(skewness, 4),
                "summary": f"共{n}个数据点, 均值={round(mean,4)}, 标准差={round(std_dev,4)}"}

    def _matrix_operation(self, expression: str) -> Dict:
        matrix_match = re.match(r'\[\[([^\]]+)\]\]\s*(\*|\+|\-)\s*\[\[([^\]]+)\]\]', expression)
        if matrix_match:
            m1_str = matrix_match.group(1)
            op = matrix_match.group(2)
            m2_str = matrix_match.group(3)

            m1 = [[float(x) for x in row.split(',')] for row in m1_str.split(';')]
            m2 = [[float(x) for x in row.split(',')] for row in m2_str.split(';')]

            if op == '+':
                result = [[m1[i][j] + m2[i][j] for j in range(len(m1[0]))] for i in range(len(m1))]
            elif op == '-':
                result = [[m1[i][j] - m2[i][j] for j in range(len(m1[0]))] for i in range(len(m1))]
            elif op == '*':
                result = [[sum(m1[i][k] * m2[k][j] for k in range(len(m2))) for j in range(len(m2[0]))] for i in range(len(m1))]

            return {"operation": op, "matrix1": m1, "matrix2": m2, "result": result,
                    "summary": f"矩阵{op}运算完成"}

        det_match = re.match(r'det\(\[\[([^\]]+)\]\]\)', expression)
        if det_match:
            m_str = det_match.group(1)
            m = [[float(x) for x in row.split(',')] for row in m_str.split(';')]
            if len(m) == 2 and len(m[0]) == 2:
                det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
                return {"operation": "determinant", "matrix": m, "result": det,
                        "summary": f"2x2矩阵行列式 = {det}"}

        return {"error": "无法解析矩阵表达式"}

    def _calculus_operation(self, expression: str) -> Dict:
        deriv_match = re.match(r'd/d([a-z])\s*\((.+)\)', expression)
        if deriv_match:
            var = deriv_match.group(1)
            expr = deriv_match.group(2)
            if re.match(r'^[\d.]+$', expr):
                return {"operation": "derivative", "expression": expr, "result": 0,
                        "summary": f"d/d{var}({expr}) = 0"}
            elif re.match(r'^x$', expr):
                return {"operation": "derivative", "expression": expr, "result": 1,
                        "summary": f"d/d{var}({expr}) = 1"}
            elif re.match(r'^x\^(\d+)$', expr):
                power = int(re.match(r'^x\^(\d+)$', expr).group(1))
                return {"operation": "derivative", "expression": expr, "result": f"{power}*x^{power-1}",
                        "summary": f"d/d{var}({expr}) = {power}*x^{power-1}"}

        integ_match = re.match(r'integral\((.+)\)\s*d([a-z])', expression)
        if integ_match:
            expr = integ_match.group(1)
            var = integ_match.group(2)
            if re.match(r'^[\d.]+$', expr):
                val = float(expr)
                return {"operation": "integral", "expression": expr, "result": f"{val}*{var} + C",
                        "summary": f"∫({expr})d{var} = {val}*{var} + C"}
            elif re.match(r'^x$', expr):
                return {"operation": "integral", "expression": expr, "result": f"0.5*{var}^2 + C",
                        "summary": f"∫({expr})d{var} = 0.5*{var}^2 + C"}

        return {"error": "无法解析微积分表达式"}

    def calculate(self, calc_type: str, expression: str,
                  variables: Optional[Dict] = None) -> Dict[str, Any]:
        if calc_type not in ["basic", "equation", "stats", "matrix", "calculus"]:
            return {"success": False, "error": f"不支持的计算类型: {calc_type}", "timestamp": datetime.now().isoformat()}

        if not expression:
            return {"success": False, "error": "表达式不能为空", "timestamp": datetime.now().isoformat()}

        cache_key = f"{calc_type}_{expression}_{json.dumps(variables)}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if calc_type == "basic":
                result = self._safe_eval_basic(expression)
                data = {"result": result, "expression": expression,
                        "summary": f"{expression} = {result}"}
            elif calc_type == "equation":
                data = self._parse_equation(expression)
                if "solutions" in data:
                    data["equation"] = expression
                    data["summary"] = f"方程{expression}的解: {data['solutions']}"
            elif calc_type == "stats":
                numbers = json.loads(expression) if expression.startswith('[') else [float(x) for x in expression.split(',')]
                data = self._calculate_stats(numbers)
            elif calc_type == "matrix":
                data = self._matrix_operation(expression)
            else:
                data = self._calculus_operation(expression)

            if "error" in data:
                return {"success": False, "error": data["error"], "timestamp": datetime.now().isoformat()}

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = MathCalculatorTool()

    print("=== 基础运算 ===")
    result = tool.calculate(calc_type="basic", expression="2 + 3 * 4")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 方程求解 ===")
    result = tool.calculate(calc_type="equation", expression="x^2 - 5x + 6 = 0")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 统计分析 ===")
    result = tool.calculate(calc_type="stats", expression="[1,2,3,4,5,6,7,8,9,10]")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 微积分 ===")
    result = tool.calculate(calc_type="calculus", expression="d/dx(x^3)")
    print(json.dumps(result, ensure_ascii=False, indent=2))