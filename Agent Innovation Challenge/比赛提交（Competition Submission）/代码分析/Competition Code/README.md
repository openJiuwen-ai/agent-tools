# 代码分析Tool

## 简介

代码分析Tool是一个基于Python的Agent工具组件，支持对源代码进行质量审查、安全漏洞检测、风格检查、依赖分析和复杂度评估。

## 使用方法

```python
from code_analyzer import CodeAnalyzerTool

tool = CodeAnalyzerTool()

# 代码质量分析
result = tool.analyze(code="def foo(): pass", language="python", analysis_type="quality")

# 安全漏洞检测
result = tool.analyze(code="eval(input())", language="python", analysis_type="security")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "score": 85,
    "issues": [{"severity": "warning", "message": "...", "line": 1}],
    "summary": "代码质量良好，有2个警告"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```