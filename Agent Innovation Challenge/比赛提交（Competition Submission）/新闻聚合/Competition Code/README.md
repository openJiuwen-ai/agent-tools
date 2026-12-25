# 新闻聚合Tool

## 简介

新闻聚合Tool是一个基于Python的Agent工具组件，支持从多源获取新闻、分类浏览、关键词搜索、摘要生成和多源对比。

## 使用方法

```python
from news_aggregator import NewsAggregatorTool

tool = NewsAggregatorTool()

# 获取最新新闻
result = tool.execute(query_type="latest", limit=5)

# 按类别浏览
result = tool.execute(query_type="category", category="tech")

# 关键词搜索
result = tool.execute(query_type="search", keyword="人工智能")

# 新闻摘要
result = tool.execute(query_type="summary", keyword="芯片")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "news_list": [{"title": "...", "source": "...", "category": "..."}],
    "total": 5
  },
  "timestamp": "2026-06-01T10:30:00"
}
```