# 文本摘要Tool

## 简介

文本摘要Tool是一个基于Python的Agent工具组件，支持摘要提取、关键词识别、情感分析和阅读难度评估。

## 使用方法

```python
from text_summarizer import TextSummarizerTool

tool = TextSummarizerTool()

# 摘要提取
result = tool.execute(summarize_type="summary", text="长文本内容...", max_length=200)

# 关键词提取
result = tool.execute(summarize_type="keywords", text="文本内容...")

# 情感分析
result = tool.execute(summarize_type="sentiment", text="这个产品非常好用！")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "summary": "...",
    "keywords": ["关键词1", "关键词2"],
    "sentiment": "positive"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```