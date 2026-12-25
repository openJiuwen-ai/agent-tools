# 文件格式转换Tool

## 简介

文件格式转换Tool是一个基于Python的Agent工具组件，支持文档、数据、图像、编码和压缩格式之间的转换。

## 使用方法

```python
from file_converter import FileConverterTool

tool = FileConverterTool()

# JSON转CSV
result = tool.convert(convert_type="data", source_format="json", target_format="csv",
                       content='[{"name":"张三","age":28}]')

# Markdown转HTML
result = tool.convert(convert_type="document", source_format="md", target_format="html",
                       content="# 标题\n正文内容")

# Base64编码
result = tool.convert(convert_type="encoding", source_format="text", target_format="base64",
                       content="Hello World")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "converted_content": "...",
    "source_format": "json",
    "target_format": "csv"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```