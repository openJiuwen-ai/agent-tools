import json
import re
import time
from datetime import datetime
from typing import Dict, Any, List


class CodeAnalyzerTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

        self.security_patterns = {
            "python": [
                (r'eval\s*\(', "critical", "使用eval()可能导致代码注入攻击"),
                (r'exec\s*\(', "critical", "使用exec()可能导致代码注入攻击"),
                (r'os\.system\s*\(', "critical", "使用os.system()可能导致命令注入"),
                (r'subprocess\.call\s*\(.*shell=True', "critical", "subprocess使用shell=True可能导致命令注入"),
                (r'password\s*=\s*["\']', "warning", "硬编码密码"),
                (r'secret\s*=\s*["\']', "warning", "硬编码密钥"),
                (r'pickle\.loads', "warning", "pickle反序列化可能不安全"),
                (r'input\s*\(\s*\)', "info", "使用input()读取用户输入，注意验证"),
            ],
            "java": [
                (r'Runtime\.getRuntime\(\)\.exec', "critical", "Runtime.exec可能导致命令注入"),
                (r'Class\.forName', "warning", "反射调用需确保类名来源可信"),
                (r'PreparedStatement.*\+', "critical", "SQL拼接可能导致注入"),
            ],
            "javascript": [
                (r'eval\s*\(', "critical", "使用eval()可能导致代码注入"),
                (r'document\.write', "warning", "document.write可能导致XSS"),
                (r'innerHTML\s*=', "warning", "直接设置innerHTML可能导致XSS"),
            ]
        }

        self.style_rules = {
            "python": {
                "max_line_length": 120,
                "indent_size": 4,
                "naming_convention": "snake_case",
                "require_docstring": True
            },
            "java": {
                "max_line_length": 120,
                "indent_size": 4,
                "naming_convention": "camelCase",
                "require_docstring": False
            },
            "javascript": {
                "max_line_length": 100,
                "indent_size": 2,
                "naming_convention": "camelCase",
                "require_docstring": False
            }
        }

    def _analyze_quality(self, code: str, language: str) -> Dict:
        lines = code.split('\n')
        issues = []
        score = 100

        for i, line in enumerate(lines, 1):
            if len(line.strip()) > 120:
                issues.append({"severity": "warning", "line": i, "message": f"行长度超过120字符"})
                score -= 2

            if re.search(r'\bpass\b\s*$', line.strip()) and language == "python":
                issues.append({"severity": "info", "line": i, "message": "空函数体使用pass"})
                score -= 1

            if re.search(r'#\s*TODO|#\s*FIXME|#\s*HACK', line):
                issues.append({"severity": "info", "line": i, "message": "存在TODO/FIXME标记"})
                score -= 1

        if not any(re.search(r'^(def|class)\s', line) for line in lines):
            issues.append({"severity": "info", "message": "未检测到函数或类定义"})

        magic_numbers = re.findall(r'\b\d{3,}\b', code)
        if magic_numbers:
            issues.append({"severity": "warning", "message": f"发现{len(magic_numbers)}个魔法数字"})

        empty_functions = len(re.findall(r'def\s+\w+\s*\([^)]*\)\s*:\s*pass', code))
        if empty_functions:
            issues.append({"severity": "warning", "message": f"发现{empty_functions}个空函数"})

        score = max(score, 0)
        return {"score": score, "issues": issues, "total_lines": len(lines),
                "summary": f"代码质量评分: {score}/100, 发现{len(issues)}个问题"}

    def _analyze_security(self, code: str, language: str) -> Dict:
        patterns = self.security_patterns.get(language, self.security_patterns.get("python", []))
        issues = []
        lines = code.split('\n')

        for pattern, severity, message in patterns:
            for i, line in enumerate(lines, 1):
                if re.search(pattern, line):
                    issues.append({"severity": severity, "line": i, "message": message,
                                  "pattern": pattern})

        critical_count = sum(1 for i in issues if i["severity"] == "critical")
        warning_count = sum(1 for i in issues if i["severity"] == "warning")

        risk_level = "低"
        if critical_count > 0:
            risk_level = "高"
        elif warning_count > 0:
            risk_level = "中"

        return {"risk_level": risk_level, "issues": issues,
                "critical_count": critical_count, "warning_count": warning_count,
                "summary": f"安全风险等级: {risk_level}, {critical_count}个严重问题, {warning_count}个警告"}

    def _analyze_style(self, code: str, language: str) -> Dict:
        rules = self.style_rules.get(language, self.style_rules["python"])
        lines = code.split('\n')
        issues = []

        for i, line in enumerate(lines, 1):
            if len(line) > rules["max_line_length"]:
                issues.append({"severity": "warning", "line": i,
                              "message": f"行长度{len(line)}超过限制{rules['max_line_length']}"})

            if re.search(r'\t', line) and rules["indent_size"] == 4:
                issues.append({"severity": "info", "line": i, "message": "使用Tab缩进，建议使用空格"})

        if language == "python":
            camel_case_funcs = re.findall(r'def\s+([a-z]+[A-Z]\w*)\s*\(', code)
            if camel_case_funcs:
                issues.append({"severity": "warning",
                              "message": f"函数名应使用snake_case: {camel_case_funcs}"})

        comment_lines = sum(1 for line in lines if line.strip().startswith('#') or line.strip().startswith('//'))
        comment_ratio = comment_lines / max(len(lines), 1)
        if comment_ratio < 0.1:
            issues.append({"severity": "info", "message": f"注释率{comment_ratio:.1%}偏低，建议增加注释"})

        return {"style_score": max(100 - len(issues) * 5, 0), "issues": issues,
                "comment_ratio": round(comment_ratio, 3),
                "summary": f"风格评分: {max(100 - len(issues) * 5, 0)}/100, 注释率: {comment_ratio:.1%}"}

    def _analyze_complexity(self, code: str, language: str) -> Dict:
        lines = code.split('\n')
        complexity_keywords = ['if', 'elif', 'else', 'for', 'while', 'try', 'except', 'with', 'and', 'or']
        total_complexity = 1

        for line in lines:
            for kw in complexity_keywords:
                total_complexity += len(re.findall(r'\b' + kw + r'\b', line))

        max_nesting = 0
        current_nesting = 0
        for line in lines:
            if re.search(r'(if|for|while|def|class|try|with)\s', line):
                current_nesting += 1
                max_nesting = max(max_nesting, current_nesting)
            if line.strip() == '' or (not line.startswith(' ') and not line.startswith('\t')):
                current_nesting = 0

        functions = re.findall(r'def\s+(\w+)\s*\(', code)
        function_count = len(functions)

        complexity_level = "低"
        if total_complexity > 15:
            complexity_level = "高"
        elif total_complexity > 8:
            complexity_level = "中"

        return {"cyclomatic_complexity": total_complexity, "max_nesting_depth": max_nesting,
                "function_count": function_count, "complexity_level": complexity_level,
                "summary": f"圈复杂度: {total_complexity}, 最大嵌套深度: {max_nesting}, 等级: {complexity_level}"}

    def _analyze_dependency(self, code: str, language: str) -> Dict:
        import_patterns = {
            "python": r'^(?:import\s+(\w+)|from\s+(\w+)\s+import)',
            "java": r'^import\s+([\w.]+);',
            "javascript": r'(?:require\s*\(\s*["\']([\w.]+)["\']\)|import\s+.*from\s+["\']([\w.]+)["\'])',
            "go": r'^import\s+["\']([\w.]+)["\']'
        }

        pattern = import_patterns.get(language, import_patterns["python"])
        imports = []
        for match in re.finditer(pattern, code, re.MULTILINE):
            pkg = match.group(1) or match.group(2)
            if pkg:
                imports.append(pkg)

        std_libs = {"os", "sys", "json", "re", "time", "datetime", "typing", "collections",
                     "math", "random", "pathlib", "io", "abc", "functools", "itertools"}
        third_party = [imp for imp in imports if imp not in std_libs]
        std_imports = [imp for imp in imports if imp in std_libs]

        return {"total_imports": len(imports), "standard_imports": std_imports,
                "third_party_imports": third_party,
                "summary": f"共{len(imports)}个依赖, {len(std_imports)}个标准库, {len(third_party)}个第三方库"}

    def analyze(self, code: str, language: str, analysis_type: str) -> Dict[str, Any]:
        if not code:
            return {"success": False, "error": "代码内容不能为空", "timestamp": datetime.now().isoformat()}

        if language not in ["python", "java", "javascript", "go", "cpp"]:
            return {"success": False, "error": f"不支持的语言: {language}", "timestamp": datetime.now().isoformat()}

        if analysis_type not in ["quality", "security", "style", "dependency", "complexity"]:
            return {"success": False, "error": f"不支持的分析类型: {analysis_type}", "timestamp": datetime.now().isoformat()}

        cache_key = f"{hash(code)}_{language}_{analysis_type}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if analysis_type == "quality":
                data = self._analyze_quality(code, language)
            elif analysis_type == "security":
                data = self._analyze_security(code, language)
            elif analysis_type == "style":
                data = self._analyze_style(code, language)
            elif analysis_type == "complexity":
                data = self._analyze_complexity(code, language)
            else:
                data = self._analyze_dependency(code, language)

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = CodeAnalyzerTool()

    test_code = '''
import os
def calculate_sum(a, b):
    """计算两个数的和"""
    return a + b

def unsafe_function():
    password = "admin123"
    os.system("ls -la")
    eval(input("请输入: "))
'''

    print("=== 代码质量分析 ===")
    result = tool.analyze(code=test_code, language="python", analysis_type="quality")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 安全漏洞检测 ===")
    result = tool.analyze(code=test_code, language="python", analysis_type="security")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 复杂度分析 ===")
    result = tool.analyze(code=test_code, language="python", analysis_type="complexity")
    print(json.dumps(result, ensure_ascii=False, indent=2))