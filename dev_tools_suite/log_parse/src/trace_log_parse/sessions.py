"""Summarize [LLM_IO_TRACE] sessions without rendering an HTML report."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from trace_log_parse.parser import TraceRecord


def is_child_session(session_id: str) -> bool:
    sid = (session_id or "").lower()
    return "_subagent_" in sid or "_fork_" in sid


@dataclass
class SessionSummary:
    session_id: str
    record_count: int
    first_ts: datetime
    last_ts: datetime
    is_child: bool

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "record_count": self.record_count,
            "first_ts": self.first_ts.isoformat(sep=" ", timespec="milliseconds"),
            "last_ts": self.last_ts.isoformat(sep=" ", timespec="milliseconds"),
            "is_child": self.is_child,
        }


def list_sessions(records: list[TraceRecord]) -> list[SessionSummary]:
    buckets: dict[str, list[TraceRecord]] = defaultdict(list)
    for rec in records:
        if rec.session_id:
            buckets[rec.session_id].append(rec)

    summaries: list[SessionSummary] = []
    for sid, recs in buckets.items():
        timestamps = [r.ts for r in recs if r.ts is not None]
        if not timestamps:
            continue
        summaries.append(
            SessionSummary(
                session_id=sid,
                record_count=len(recs),
                first_ts=min(timestamps),
                last_ts=max(timestamps),
                is_child=is_child_session(sid),
            )
        )
    summaries.sort(key=lambda item: (-item.record_count, item.session_id))
    return summaries


def format_sessions_text(items: list[SessionSummary]) -> str:
    if not items:
        return "0 sessions"
    lines = [f"{len(items)} sessions"]
    width = max(len(item.session_id) for item in items)
    for item in items:
        kind = "child" if item.is_child else "root"
        lines.append(
            f"{item.session_id.ljust(width)}  {item.record_count:5d}  "
            f"{item.first_ts.isoformat(sep=' ', timespec='milliseconds')}  "
            f"{item.last_ts.isoformat(sep=' ', timespec='milliseconds')}  {kind}"
        )
    return "\n".join(lines)


def format_sessions_json(items: list[SessionSummary]) -> str:
    return json.dumps([item.to_dict() for item in items], ensure_ascii=False, indent=2)
