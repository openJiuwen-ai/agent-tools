# 健康指标计算Tool

## 简介

健康指标计算Tool是一个基于Python的Agent工具组件，支持BMI、基础代谢率、体脂率、卡路里需求和运动强度等健康指标计算。

## 使用方法

```python
from health_metrics import HealthMetricsTool

tool = HealthMetricsTool()

# BMI计算
result = tool.calculate(metric_type="bmi", height=175, weight=70)

# 基础代谢率
result = tool.calculate(metric_type="bmr", height=175, weight=70, age=25, gender="male")

# 卡路里需求
result = tool.calculate(metric_type="calorie", height=175, weight=70, age=25, gender="male", activity_level="moderate")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "bmi": 22.86,
    "category": "正常",
    "recommendation": "体重在健康范围内"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```