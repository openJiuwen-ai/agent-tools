# 多语言翻译Tool

## 简介

多语言翻译Tool是一个基于Python的Agent工具组件，支持多语言文本翻译、自动语言检测和领域术语适配。

## 安装依赖

```bash
pip install requests
```

## 使用方法

```python
from translation import TranslationTool

tool = TranslationTool()

# 自动检测源语言翻译
result = tool.translate(text="今天天气很好", target_lang="en")

# 指定源语言和领域
result = tool.translate(text="API gateway", source_lang="en", target_lang="zh", domain="tech")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "source_text": "今天天气很好",
    "source_lang": "zh",
    "target_lang": "en",
    "translated_text": "The weather is very good today",
    "confidence": 0.95
  },
  "timestamp": "2026-06-01T10:30:00"
}
```