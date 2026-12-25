# 股票查询Tool

## 简介

股票查询Tool是一个基于Python的Agent工具组件，用于查询实时股票行情、历史走势和基本面数据。

## 安装依赖

```bash
pip install requests
```

## 使用方法

```python
from stock_query import StockQueryTool

tool = StockQueryTool()

# 查询实时行情
result = tool.query(stock_code="600519", query_type="realtime")

# 查询历史数据
result = tool.query(stock_code="600519", query_type="history", 
                     date_range={"start_date": "2026-01-01", "end_date": "2026-06-01"})

# 查询基本面数据
result = tool.query(stock_code="600519", query_type="fundamental")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "stock_name": "贵州茅台",
    "stock_code": "600519",
    "current_price": 1680.50,
    "change_percent": 2.35,
    "volume": 12345678
  },
  "timestamp": "2026-06-01T10:30:00"
}
```