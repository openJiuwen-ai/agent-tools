# 地图查询Tool

## 简介

地图查询Tool是一个基于Python的Agent工具组件，支持地点搜索、路线规划、距离计算和周边查询。

## 使用方法

```python
from map_query import MapQueryTool

tool = MapQueryTool()

# 地点搜索
result = tool.execute(query_type="search", location="天安门")

# 路线规划
result = tool.execute(query_type="route", location="北京西站", destination="天安门")

# 周边查询
result = tool.execute(query_type="nearby", location="天安门", category="restaurant", radius=1000)
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "results": [{"name": "...", "address": "...", "distance": 500}],
    "total": 3
  },
  "timestamp": "2026-06-01T10:30:00"
}
```