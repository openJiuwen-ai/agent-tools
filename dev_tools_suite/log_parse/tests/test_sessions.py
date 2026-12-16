"""Tests for --list-sessions / session summary helpers."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from trace_log_parse.parser import TraceRecord
from trace_log_parse.sessions import (
    format_sessions_json,
    format_sessions_text,
    is_child_session,
    list_sessions,
)


def _rec(sid: str, ts: str, rid: str = "r1") -> TraceRecord:
    return TraceRecord(
        ts=datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f"),
        event="llm.request",
        session_id=sid,
        request_id=rid,
        iteration="1",
        model_name="demo",
    )


def test_is_child_session():
    assert is_child_session("root-1") is False
    assert is_child_session("root-1_subagent_2") is True
    assert is_child_session("root-1_FORK_abc") is True
    assert is_child_session("root-1_SUBAGENT_2") is True


def test_list_sessions_sorted_by_count():
    records = [
        _rec("a", "2026-05-07 10:00:00.000"),
        _rec("b", "2026-05-07 10:00:01.000"),
        _rec("b", "2026-05-07 10:00:02.000"),
        _rec("b", "2026-05-07 10:00:03.000"),
        _rec("a_subagent_1", "2026-05-07 10:00:04.000"),
    ]
    items = list_sessions(records)
    assert [i.session_id for i in items] == ["b", "a", "a_subagent_1"]
    assert items[0].record_count == 3
    assert items[0].is_child is False
    assert items[2].is_child is True
    assert items[0].first_ts == datetime(2026, 5, 7, 10, 0, 1)
    assert items[0].last_ts == datetime(2026, 5, 7, 10, 0, 3)


def test_format_text_and_json_empty():
    assert format_sessions_text([]) == "0 sessions"
    assert json.loads(format_sessions_json([])) == []


def test_format_json_roundtrip():
    items = list_sessions([_rec("sess", "2026-05-07 10:00:00.123")])
    payload = json.loads(format_sessions_json(items))
    assert payload[0]["session_id"] == "sess"
    assert payload[0]["record_count"] == 1
    assert payload[0]["is_child"] is False
    assert "2026-05-07 10:00:00.123" in payload[0]["first_ts"]


def test_list_sessions_from_logfile(tmp_path: Path):
    from trace_log_parse.__main__ import parse_log_file

    log = tmp_path / "full.log"
    log.write_text(
        "2026-05-07 10:00:00.100 [1] [LLM_IO_TRACE] event=llm.request "
        "session_id='alpha' request_id='r1' iteration=1 model_name='m' body=one\n"
        "2026-05-07 10:00:01.200 [1] [LLM_IO_TRACE] event=llm.output "
        "session_id='alpha' request_id='r1' iteration=1 model_name='m' body=two\n"
        "2026-05-07 10:00:02.300 [1] [LLM_IO_TRACE] event=llm.request "
        "session_id='alpha_subagent_x' request_id='r2' iteration=1 model_name='m' body=child\n"
        "noise line that should be ignored\n",
        encoding="utf-8",
    )
    records = parse_log_file(log)
    items = {item.session_id: item for item in list_sessions(records)}
    assert items["alpha"].record_count == 2
    assert items["alpha"].is_child is False
    assert items["alpha_subagent_x"].is_child is True


def test_list_sessions_cli_stdout(tmp_path: Path, capsys, monkeypatch):
    log = tmp_path / "full.log"
    log.write_text(
        "2026-05-07 10:00:00.100 [1] [LLM_IO_TRACE] event=llm.request "
        "session_id='alpha' request_id='r1' iteration=1 model_name='m' body=one\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["trace-llm-report", str(log), "--list-sessions"])
    from trace_log_parse.__main__ import main

    main()
    out = capsys.readouterr().out
    assert "alpha" in out
    assert "1" in out

