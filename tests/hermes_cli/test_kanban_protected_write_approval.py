"""Durable human approvals for dispatcher-owned protected writes."""

import json
import os
import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _event_payloads(conn, task_id):
    rows = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id",
        (task_id,),
    ).fetchall()
    return [(row["kind"], json.loads(row["payload"])) for row in rows]


def _active_fixture(conn, *, run_id=42, worker_pid=None):
    worker_pid = os.getpid() if worker_pid is None else worker_pid
    conn.execute(
        "INSERT INTO tasks (id, title, assignee, status, priority, created_at, workspace_kind) "
        "VALUES ('t_fixture', 'fixture', 'worker', 'running', 0, 1, 'scratch')"
    )
    conn.execute(
        "INSERT INTO task_runs (id, task_id, profile, status, worker_pid, worker_session_id, started_at) "
        "VALUES (?, 't_fixture', 'worker', 'running', ?, 'session-fixture', 1)",
        (run_id, worker_pid),
    )
    conn.execute(
        "UPDATE tasks SET current_run_id = ?, worker_pid = ? WHERE id = 't_fixture'",
        (run_id, worker_pid),
    )


def _mark_delivered(conn, *, request_id, run_id=42, session_id="session-fixture"):
    from hermes_cli import kanban_db as kb

    assert kb.mark_protected_write_approval_delivered(
        conn,
        request_id=request_id,
        task_id="t_fixture",
        run_id=run_id,
        session_id=session_id,
        platform="telegram",
    )


def test_kanban_approval_records_redacted_delivery_and_consumption(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    conn = kb.connect(tmp_path / "kanban.db")
    try:
        _active_fixture(conn)
        conn.execute("UPDATE tasks SET session_id = 'origin-session' WHERE id = 't_fixture'")
        kb.create_protected_write_approval(
            conn,
            request_id="req-fixture",
            request_digest="digest-fixture",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
            command="<write to AGENTS.md>",
            description="Write to protected agent-instruction file(s): AGENTS.md.",
            timeout_seconds=30,
        )
        _mark_delivered(conn, request_id="req-fixture")

        pending = kb.list_pending_protected_write_approvals(conn, task_id="t_fixture")
        assert [row["request_id"] for row in pending] == ["req-fixture"]
        monkeypatch.setattr(kb, "_is_worker_process_or_descendant", lambda _pid: False)
        assert kb.decide_protected_write_approval(
            conn,
            request_id="req-fixture",
            choice="once",
            decided_by="operator",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
        )
        assert kb.consume_protected_write_approval(
            conn,
            request_id="req-fixture",
            request_digest="digest-fixture",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
            consumer_pid=os.getpid(),
        ) == "once"

        events = _event_payloads(conn, "t_fixture")
        assert [kind for kind, _ in events] == [
            "approval_requested",
            "approval_request_delivered",
            "approval_decided",
            "approval_decision_consumed",
        ]
        for _kind, payload in events:
            assert payload["request_id"] == "req-fixture"
            assert payload["run_id"] == 42
            assert payload["session_id"] == "session-fixture"
        assert "raw-secret-sentinel" not in json.dumps(events)
    finally:
        conn.close()


def test_kanban_worker_cannot_decide_its_own_approval(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    conn = kb.connect(tmp_path / "kanban.db")
    try:
        _active_fixture(conn)
        kb.create_protected_write_approval(
            conn,
            request_id="req-fixture",
            request_digest="digest-fixture",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
            command="<write to AGENTS.md>",
            description="protected write",
            timeout_seconds=30,
        )
        _mark_delivered(conn, request_id="req-fixture")
        with pytest.raises(PermissionError, match="active worker"):
            kb.decide_protected_write_approval(
                conn,
                request_id="req-fixture",
                choice="once",
                decided_by="worker",
                task_id="t_fixture",
                run_id=42,
                session_id="session-fixture",
            )
    finally:
        conn.close()


def test_kanban_decision_rejects_stale_or_mismatched_binding(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    conn = kb.connect(tmp_path / "kanban.db")
    try:
        _active_fixture(conn)
        kb.create_protected_write_approval(
            conn,
            request_id="req-bound",
            request_digest="digest-bound",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
            command="<write to AGENTS.md>",
            description="protected write",
            timeout_seconds=30,
        )
        _mark_delivered(conn, request_id="req-bound")
        monkeypatch.setattr(kb, "_is_worker_process_or_descendant", lambda _pid: False)
        assert not kb.decide_protected_write_approval(
            conn,
            request_id="req-bound",
            choice="once",
            decided_by="operator",
            task_id="t_fixture",
            run_id=42,
            session_id="wrong-session",
        )
        conn.execute("UPDATE task_runs SET status = 'blocked' WHERE id = 42")
        assert not kb.decide_protected_write_approval(
            conn,
            request_id="req-bound",
            choice="once",
            decided_by="operator",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
        )
    finally:
        conn.close()


def test_kanban_approval_timeout_is_fail_closed_and_durable(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    conn = kb.connect(tmp_path / "kanban.db")
    try:
        _active_fixture(conn, run_id=7)
        monkeypatch.setattr(kb.time, "time", lambda: 100)
        kb.create_protected_write_approval(
            conn,
            request_id="req-timeout",
            request_digest="digest-timeout",
            task_id="t_fixture",
            run_id=7,
            session_id="session-fixture",
            command="<write to AGENTS.md>",
            description="protected write",
            timeout_seconds=5,
        )
        monkeypatch.setattr(kb.time, "time", lambda: 106)

        assert kb.consume_protected_write_approval(
            conn,
            request_id="req-timeout",
            request_digest="digest-timeout",
            task_id="t_fixture",
            run_id=7,
            session_id="session-fixture",
            consumer_pid=os.getpid(),
        ) == "timeout"
        assert _event_payloads(conn, "t_fixture")[-1][0] == "approval_decision_timed_out"
    finally:
        conn.close()


@pytest.mark.parametrize("replacement", [False, True])
def test_kanban_decided_approval_cannot_be_consumed_by_stale_run(
    tmp_path, monkeypatch, replacement
):
    from hermes_cli import kanban_db as kb

    conn = kb.connect(tmp_path / "kanban.db")
    try:
        _active_fixture(conn)
        kb.create_protected_write_approval(
            conn,
            request_id="req-stale",
            request_digest="digest-stale",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
            command="<write to AGENTS.md>",
            description="protected write",
            timeout_seconds=30,
        )
        _mark_delivered(conn, request_id="req-stale")
        monkeypatch.setattr(kb, "_is_worker_process_or_descendant", lambda _pid: False)
        assert kb.decide_protected_write_approval(
            conn, request_id="req-stale", choice="once", decided_by="operator",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
        )
        if replacement:
            conn.execute(
                "INSERT INTO task_runs (id, task_id, status, worker_pid, started_at) "
                "VALUES (43, 't_fixture', 'running', ?, 2)", (os.getpid(),)
            )
            conn.execute(
                "UPDATE tasks SET current_run_id = 43, worker_pid = ? WHERE id = 't_fixture'",
                (os.getpid(),),
            )
        else:
            conn.execute(
                "UPDATE task_runs SET status = 'blocked', worker_pid = NULL WHERE id = 42"
            )
            conn.execute(
                "UPDATE tasks SET status = 'blocked', current_run_id = NULL, worker_pid = NULL "
                "WHERE id = 't_fixture'"
            )

        assert kb.consume_protected_write_approval(
            conn, request_id="req-stale", request_digest="digest-stale",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
            consumer_pid=os.getpid(),
        ) == "deny"
        row = conn.execute(
            "SELECT status, consumed_at FROM protected_write_approvals "
            "WHERE request_id = 'req-stale'"
        ).fetchone()
        assert row["status"] == "stale"
        assert row["consumed_at"] is None
        assert _event_payloads(conn, "t_fixture")[-1][0] == "approval_decision_stale"
    finally:
        conn.close()


def test_kanban_decided_approval_expires_before_consumption(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    conn = kb.connect(tmp_path / "kanban.db")
    try:
        _active_fixture(conn)
        monkeypatch.setattr(kb.time, "time", lambda: 100)
        kb.create_protected_write_approval(
            conn, request_id="req-expired", request_digest="digest-expired",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
            command="<write to AGENTS.md>", description="protected write", timeout_seconds=5,
        )
        _mark_delivered(conn, request_id="req-expired")
        monkeypatch.setattr(kb, "_is_worker_process_or_descendant", lambda _pid: False)
        assert kb.decide_protected_write_approval(
            conn, request_id="req-expired", choice="once", decided_by="operator",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
        )
        monkeypatch.setattr(kb.time, "time", lambda: 106)
        assert kb.consume_protected_write_approval(
            conn, request_id="req-expired", request_digest="digest-expired",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
            consumer_pid=os.getpid(),
        ) == "timeout"
        assert _event_payloads(conn, "t_fixture")[-1][0] == "approval_decision_timed_out"
    finally:
        conn.close()


def test_dispatched_fixture_consumes_once_and_applies_protected_write(tmp_path, monkeypatch):
    """Exercise the real patch gate with dispatcher env + external operator decision."""
    from hermes_cli import kanban_db as kb
    from tools.file_tools import patch_tool

    db_path = tmp_path / "kanban.db"
    fixture = tmp_path / "AGENTS.md"
    fixture.write_text("# harmless fixture\n", encoding="utf-8")
    conn = kb.connect(db_path)
    _active_fixture(conn)
    conn.close()
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_fixture")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "42")
    monkeypatch.setenv("HERMES_SESSION_ID", "session-fixture")

    outcome = {}

    def worker():
        outcome["result"] = json.loads(
            patch_tool(
                mode="replace",
                path=str(fixture),
                old_string="# harmless fixture\n",
                new_string="# harmless fixture\nonce consumed\n",
            )
        )

    thread = threading.Thread(target=worker)
    thread.start()
    request_id = None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with kb.connect_closing(db_path) as poll_conn:
            pending = kb.list_pending_protected_write_approvals(
                poll_conn, task_id="t_fixture"
            )
        if pending:
            request_id = pending[0]["request_id"]
            break
        time.sleep(0.05)
    assert request_id is not None

    with kb.connect_closing(db_path) as decide_conn:
        _mark_delivered(decide_conn, request_id=request_id)
        monkeypatch.setattr(kb, "_is_worker_process_or_descendant", lambda _pid: False)
        assert kb.decide_protected_write_approval(
            decide_conn,
            request_id=request_id,
            choice="once",
            decided_by="fixture-operator",
            task_id="t_fixture",
            run_id=42,
            session_id="session-fixture",
        )

    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcome["result"]["success"] is True
    assert fixture.read_text(encoding="utf-8") == "# harmless fixture\nonce consumed\n"
    with kb.connect_closing(db_path) as receipt_conn:
        events = _event_payloads(receipt_conn, "t_fixture")
    assert [kind for kind, _payload in events] == [
        "approval_requested",
        "approval_request_delivered",
        "approval_decided",
        "approval_decision_consumed",
    ]


def test_consumer_pid_must_be_actual_process_even_when_db_pids_match(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    conn = kb.connect(tmp_path / "kanban.db")
    try:
        _active_fixture(conn)
        kb.create_protected_write_approval(
            conn, request_id="req-pid", request_digest="digest-pid",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
            command="<write to AGENTS.md>", description="protected write", timeout_seconds=30,
        )
        _mark_delivered(conn, request_id="req-pid")
        monkeypatch.setattr(kb, "_is_worker_process_or_descendant", lambda _pid: False)
        assert kb.decide_protected_write_approval(
            conn, request_id="req-pid", choice="once", decided_by="operator",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
        )
        assert kb.consume_protected_write_approval(
            conn, request_id="req-pid", request_digest="digest-pid",
            task_id="t_fixture", run_id=42, session_id="session-fixture",
            consumer_pid=os.getpid() + 1,
        ) == "deny"
        row = conn.execute(
            "SELECT status FROM protected_write_approvals WHERE request_id = 'req-pid'"
        ).fetchone()
        assert row["status"] == "stale"
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_dispatcher_selected_task_channel_delivers_request(tmp_path, monkeypatch):
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from hermes_cli import kanban_db as kb

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    conn = kb.connect()
    try:
        tid = kb.create_task(conn, title="channel fixture", assignee="worker")
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, worker_pid, worker_session_id, started_at) "
            "VALUES (?, 'worker', 'running', ?, 'session-channel', 1)",
            (tid, os.getpid()),
        )
        run_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            "UPDATE tasks SET status='running', current_run_id=?, worker_pid=? WHERE id=?",
            (run_id, os.getpid(), tid),
        )
        kb.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            notifier_profile="worker",
        )
        kb.create_protected_write_approval(
            conn,
            request_id="req-channel",
            request_digest="digest-channel",
            task_id=tid,
            run_id=run_id,
            session_id="session-channel",
            command="<write to AGENTS.md>",
            description="Write to protected agent-instruction file(s): AGENTS.md.",
            timeout_seconds=30,
        )
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    # Model the profile-owned adapter registry used by a real dispatched
    # gateway; this must not depend on legacy unowned-subscription fallback.
    runner._owns_kanban_dispatcher_lock = lambda: False
    runner._kanban_notifier_profile = "default"
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    sent: list[str] = []

    async def _send(_chat_id, message, metadata=None):
        sent.append(message)

    adapter = MagicMock()
    adapter.send = AsyncMock(side_effect=_send)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._profile_adapters = {"worker": {Platform.TELEGRAM: adapter}}
    original_sleep = asyncio.sleep
    ticks = 0

    async def _fast_sleep(_seconds):
        nonlocal ticks
        await original_sleep(0)
        ticks += 1
        if ticks >= 3:
            runner._running = False

    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep):
        await asyncio.wait_for(runner._kanban_notifier_watcher(interval=1), timeout=10)

    assert len(sent) == 1
    assert "req-channel once" in sent[0]
    assert f"--task {tid} --run {run_id}" in sent[0]
    assert "--session session-channel" in sent[0]
    with kb.connect_closing() as receipt_conn:
        row = receipt_conn.execute(
            "SELECT delivered_at FROM protected_write_approvals WHERE request_id='req-channel'"
        ).fetchone()
        events = [
            event.kind for event in kb.list_events(receipt_conn, tid)
            if event.kind.startswith("approval_")
        ]
    assert row["delivered_at"] is not None
    assert events == ["approval_requested", "approval_request_delivered"]
