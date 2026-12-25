# 密码生成与验证Tool

## 简介

密码生成与验证Tool是一个基于Python的Agent工具组件，支持密码生成、强度验证、泄露检测和策略管理。

## 使用方法

```python
from password_tool import PasswordTool

tool = PasswordTool()

# 生成密码
result = tool.execute(action="generate", options={"length": 16})

# 验证密码强度
result = tool.execute(action="validate", password="MyP@ssw0rd123")

# 改进建议
result = tool.execute(action="suggest", password="abc123")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "generated_password": "Kx9$mP2!vQ7n",
    "strength_score": 85,
    "strength_level": "强"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```