import json
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List


class ScheduleManagerTool:
    def __init__(self):
        self.schedules: Dict[str, Dict] = {}
        self.reminders: Dict[str, Dict] = {}
        self.event_counter = 0

    def _generate_event_id(self) -> str:
        self.event_counter += 1
        return f"evt_{self.event_counter:03d}"

    def _parse_time(self, time_str: str) -> datetime:
        return datetime.strptime(time_str, "%Y-%m-%d %H:%M")

    def _format_time(self, dt: datetime) -> str:
        return dt.strftime("%Y-%m-%d %H:%M")

    def _validate_time_range(self, start_time: str, end_time: str) -> bool:
        try:
            start = self._parse_time(start_time)
            end = self._parse_time(end_time)
            return end > start
        except ValueError:
            return False

    def _check_conflict(self, start_time: str, end_time: str,
                        exclude_id: Optional[str] = None) -> List[Dict]:
        new_start = self._parse_time(start_time)
        new_end = self._parse_time(end_time)
        conflicts = []
        for event_id, event in self.schedules.items():
            if exclude_id and event_id == exclude_id:
                continue
            existing_start = self._parse_time(event["start_time"])
            existing_end = self._parse_time(event["end_time"])
            if new_start < existing_end and new_end > existing_start:
                conflicts.append({
                    "event_id": event_id,
                    "event_name": event["event_name"],
                    "start_time": event["start_time"],
                    "end_time": event["end_time"],
                    "priority": event["priority"]
                })
        return conflicts

    def _mock_create(self, event_name: str, start_time: str, end_time: str,
                     priority: str, participants: List[str]) -> Dict[str, Any]:
        event_id = self._generate_event_id()
        event = {
            "event_id": event_id,
            "event_name": event_name,
            "start_time": start_time,
            "end_time": end_time,
            "priority": priority,
            "participants": participants,
            "created_at": datetime.now().isoformat()
        }
        self.schedules[event_id] = event
        conflicts = self._check_conflict(start_time, end_time, exclude_id=event_id)
        result = {"event": event}
        if conflicts:
            result["conflicts"] = conflicts
            result["suggestion"] = "检测到时间冲突，建议调整日程时间或优先级"
        return result

    def _mock_query(self, start_time: Optional[str] = None,
                    end_time: Optional[str] = None) -> Dict[str, Any]:
        events = list(self.schedules.values())
        if start_time and end_time:
            query_start = self._parse_time(start_time)
            query_end = self._parse_time(end_time)
            filtered = []
            for event in events:
                event_start = self._parse_time(event["start_time"])
                event_end = self._parse_time(event["end_time"])
                if event_start >= query_start and event_end <= query_end:
                    filtered.append(event)
            events = filtered
        return {
            "total": len(events),
            "events": events,
            "query_range": {
                "start_time": start_time or "不限",
                "end_time": end_time or "不限"
            }
        }

    def _mock_remind(self, event_name: str, start_time: str,
                     advance_minutes: int = 15) -> Dict[str, Any]:
        remind_id = f"rem_{self.event_counter:03d}"
        event_start = self._parse_time(start_time)
        remind_time = event_start - timedelta(minutes=advance_minutes)
        reminder = {
            "remind_id": remind_id,
            "event_name": event_name,
            "event_start_time": start_time,
            "remind_time": self._format_time(remind_time),
            "advance_minutes": advance_minutes,
            "status": "待提醒"
        }
        self.reminders[remind_id] = reminder
        return reminder

    def _mock_conflict(self, start_time: str, end_time: str,
                       event_name: str = "") -> Dict[str, Any]:
        conflicts = self._check_conflict(start_time, end_time)
        return {
            "new_event_name": event_name or "未命名事件",
            "new_start_time": start_time,
            "new_end_time": end_time,
            "conflict_count": len(conflicts),
            "conflicts": conflicts,
            "has_conflict": len(conflicts) > 0
        }

    def _mock_optimize(self, start_time: str, end_time: str) -> Dict[str, Any]:
        query_start = self._parse_time(start_time)
        query_end = self._parse_time(end_time)
        events_in_range = []
        for event in self.schedules.values():
            event_start = self._parse_time(event["start_time"])
            event_end = self._parse_time(event["end_time"])
            if event_start >= query_start and event_end <= query_end:
                events_in_range.append(event)

        priority_order = {"high": 0, "medium": 1, "low": 2}
        sorted_events = sorted(events_in_range,
                               key=lambda e: (priority_order.get(e["priority"], 1),
                                              self._parse_time(e["start_time"])))

        free_slots = []
        current = query_start
        for event in sorted_events:
            event_start = self._parse_time(event["start_time"])
            if event_start > current:
                free_slots.append({
                    "start_time": self._format_time(current),
                    "end_time": self._format_time(event_start),
                    "duration_minutes": int((event_start - current).total_seconds() / 60)
                })
            current = self._parse_time(event["end_time"])
        if current < query_end:
            free_slots.append({
                "start_time": self._format_time(current),
                "end_time": self._format_time(query_end),
                "duration_minutes": int((query_end - current).total_seconds() / 60)
            })

        return {
            "optimized_order": sorted_events,
            "free_slots": free_slots,
            "total_events": len(sorted_events),
            "total_free_slots": len(free_slots),
            "suggestion": "已按优先级排序日程，空闲时段可用于安排低优先级任务"
        }

    def query(self, query_type: str, event_name: Optional[str] = None,
              start_time: Optional[str] = None, end_time: Optional[str] = None,
              priority: Optional[str] = None,
              participants: Optional[List[str]] = None) -> Dict[str, Any]:
        if query_type not in ["create", "query", "remind", "conflict", "optimize"]:
            return {"success": False, "error": f"不支持的操作类型: {query_type}",
                    "timestamp": datetime.now().isoformat()}

        try:
            if query_type == "create":
                if not event_name or not start_time or not end_time:
                    return {"success": False, "error": "创建日程需要event_name、start_time、end_time",
                            "timestamp": datetime.now().isoformat()}
                if not self._validate_time_range(start_time, end_time):
                    return {"success": False, "error": "时间格式无效或结束时间早于开始时间",
                            "timestamp": datetime.now().isoformat()}
                if priority is None:
                    priority = "medium"
                if participants is None:
                    participants = []
                data = self._mock_create(event_name, start_time, end_time, priority, participants)

            elif query_type == "query":
                data = self._mock_query(start_time, end_time)

            elif query_type == "remind":
                if not event_name or not start_time:
                    return {"success": False, "error": "设置提醒需要event_name和start_time",
                            "timestamp": datetime.now().isoformat()}
                data = self._mock_remind(event_name, start_time)

            elif query_type == "conflict":
                if not start_time or not end_time:
                    return {"success": False, "error": "冲突检测需要start_time和end_time",
                            "timestamp": datetime.now().isoformat()}
                data = self._mock_conflict(start_time, end_time, event_name or "")

            elif query_type == "optimize":
                if not start_time or not end_time:
                    return {"success": False, "error": "日程优化需要start_time和end_time",
                            "timestamp": datetime.now().isoformat()}
                data = self._mock_optimize(start_time, end_time)

            return {"success": True, "data": data, "timestamp": datetime.now().isoformat()}

        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = ScheduleManagerTool()

    print("=== 创建日程 ===")
    result = tool.query(query_type="create", event_name="项目评审会议",
                         start_time="2026-12-24 14:00", end_time="2026-12-24 16:00",
                         priority="high", participants=["张三", "李四"])
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 创建第二个日程 ===")
    result = tool.query(query_type="create", event_name="团队站会",
                         start_time="2026-12-24 09:00", end_time="2026-12-24 09:30",
                         priority="medium", participants=["王五"])
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 查询日程 ===")
    result = tool.query(query_type="query", start_time="2026-12-24 00:00",
                         end_time="2026-12-24 23:59")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 设置提醒 ===")
    result = tool.query(query_type="remind", event_name="项目评审会议",
                         start_time="2026-12-24 14:00")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 冲突检测 ===")
    result = tool.query(query_type="conflict", event_name="部门周会",
                         start_time="2026-12-24 15:00", end_time="2026-12-24 17:00")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 日程优化 ===")
    result = tool.query(query_type="optimize", start_time="2026-12-24 00:00",
                         end_time="2026-12-24 23:59")
    print(json.dumps(result, ensure_ascii=False, indent=2))