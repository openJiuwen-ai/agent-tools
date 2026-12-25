# 日程管理Tool

## 简介

日程管理Tool是一个基于Python的Agent工具组件，用于创建、查询、提醒和管理日程安排，支持冲突检测与日程优化。

## 安装依赖

无需额外依赖，仅使用Python标准库。

## 使用方法

```python
from schedule_manager import ScheduleManagerTool

tool = ScheduleManagerTool()

# 创建日程
result = tool.query(query_type="create", event_name="项目评审会议",
                     start_time="2026-12-24 14:00", end_time="2026-12-24 16:00",
                     priority="high", participants=["张三", "李四"])

# 查询日程
result = tool.query(query_type="query", start_time="2026-12-24 00:00",
                     end_time="2026-12-24 23:59")

# 设置提醒
result = tool.query(query_type="remind", event_name="项目评审会议",
                     start_time="2026-12-24 14:00")

# 冲突检测
result = tool.query(query_type="conflict", event_name="部门周会",
                     start_time="2026-12-24 15:00", end_time="2026-12-24 17:00")

# 日程优化
result = tool.query(query_type="optimize", start_time="2026-12-24 00:00",
                     end_time="2026-12-24 23:59")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "event_id": "evt_001",
    "event_name": "项目评审会议",
    "start_time": "2026-12-24 14:00",
    "end_time": "2026-12-24 16:00",
    "priority": "high",
    "participants": ["张三", "李四"]
  },
  "timestamp": "2026-12-24T10:30:00"
}
```