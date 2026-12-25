# 数据库查询Tool

## 简介

数据库查询Tool是一个基于Python的Agent工具组件，支持SQL查询、数据统计、表结构分析和数据导出。

## 使用方法

```python
from database_query import DatabaseQueryTool

tool = DatabaseQueryTool()

# 执行查询
result = tool.execute(query_type="query", sql="SELECT * FROM users LIMIT 10")

# 数据统计
result = tool.execute(query_type="stats", table_name="orders")

# 表结构分析
result = tool.execute(query_type="schema", table_name="users")

# 数据导出
result = tool.execute(query_type="export", sql="SELECT * FROM users", export_format="csv")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "rows": [{"id": 1, "name": "张三"}],
    "row_count": 1,
    "columns": ["id", "name"]
  },
  "timestamp": "2026-06-01T10:30:00"
}
```