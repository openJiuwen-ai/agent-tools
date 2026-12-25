# 二维码生成Tool

## 简介

二维码生成Tool是一个基于Python的Agent工具组件，支持生成和解析二维码，包括URL、vCard、WiFi等特殊格式。

## 使用方法

```python
from qr_code import QRCodeTool

tool = QRCodeTool()

# 生成URL二维码
result = tool.execute(qr_type="generate", content="https://example.com")

# 生成vCard二维码
result = tool.execute(qr_type="vcard", content="张三;13800138000;zhangsan@example.com")

# 生成WiFi二维码
result = tool.execute(qr_type="wifi", content="MyWiFi;password123;WPA")

# 批量生成
result = tool.execute(qr_type="batch", content="https://a.com|https://b.com|https://c.com")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "qr_content": "https://example.com",
    "qr_matrix_size": 21,
    "error_correction": "M"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```