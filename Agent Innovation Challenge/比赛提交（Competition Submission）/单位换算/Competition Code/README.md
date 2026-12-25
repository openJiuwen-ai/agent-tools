# 单位换算Tool

## 简介

单位换算Tool是一个基于Python的Agent工具组件，支持长度、重量、温度、面积、体积、速度和数据存储等7大类度量单位的换算。

## 使用方法

```python
from unit_converter import UnitConverterTool

tool = UnitConverterTool()

# 长度换算
result = tool.convert(category="length", value=100, from_unit="km", to_unit="mile")

# 温度换算
result = tool.convert(category="temperature", value=25, from_unit="celsius", to_unit="fahrenheit")

# 数据存储换算
result = tool.convert(category="data", value=1024, from_unit="MB", to_unit="GB")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "original_value": 100,
    "original_unit": "km",
    "converted_value": 62.14,
    "converted_unit": "mile"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```