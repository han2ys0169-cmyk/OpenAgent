"""Streamlit chat interface for OpenAgent."""

import asyncio
import csv
import hmac
import logging
import mimetypes
import os
from pathlib import Path
import tempfile
import threading
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from backend.agent import DEFAULT_BENCHMARK_PATH, OpenAgent, PendingApproval
from backend.chat_history import (
    append_chat_message,
    load_chat_history,
    save_chat_history,
    update_chat_message,
)
from backend.config import DEFAULT_GEMINI_MODEL
from backend.supabase_store import get_supabase_store


PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_ROOT / "workspace"
MAX_UPLOAD_SIZE_MB = 10
# Agent execution is capped at 300 active seconds; keep a grace window so a
# slow but live request is not mistaken for an abandoned task by another tab.
STALE_RUNNING_SECONDS = 360
logger = logging.getLogger(__name__)
_ACTIVE_AGENT_TASKS: dict[str, OpenAgent] = {}
_ACTIVE_AGENT_TASKS_LOCK = threading.RLock()
load_dotenv(PROJECT_ROOT / ".env")


def _check_login(expected_password: str) -> None:
    """Validate the submitted password before Streamlit reruns the app."""
    entered_password = st.session_state.get("_openagent_login_password", "")
    if hmac.compare_digest(
        entered_password.encode("utf-8"), expected_password.encode("utf-8")
    ):
        st.session_state["authenticated"] = True
        st.session_state["_openagent_login_succeeded"] = True
        st.session_state.pop("_openagent_login_failed", None)
    else:
        st.session_state["_openagent_login_failed"] = True
        st.session_state.pop("_openagent_login_succeeded", None)
    st.session_state.pop("_openagent_login_password", None)


def _authentication_gate() -> None:
    """Show only a password form until the current Streamlit session is authenticated."""
    expected_password = os.getenv("APP_PASSWORD")
    if not expected_password:
        return

    if st.session_state.pop("_openagent_login_succeeded", False):
        st.rerun()
    if st.session_state.get("authenticated") is True:
        return

    with st.form("openagent_login_form"):
        st.text_input("비밀번호", type="password", key="_openagent_login_password")
        st.form_submit_button(
            "로그인",
            on_click=_check_login,
            args=(expected_password,),
        )

    if st.session_state.pop("_openagent_login_failed", False):
        st.error("비밀번호가 올바르지 않습니다.")
    st.stop()


def _workspace_files() -> list[str]:
    """Return relative workspace file paths from Supabase or local disk."""
    store = get_supabase_store()
    if store is not None:
        return sorted(store.walk_files(), key=str.lower)

    if not WORKSPACE_DIR.is_dir():
        return []

    workspace_root = WORKSPACE_DIR.resolve()
    files = []
    for path in WORKSPACE_DIR.rglob("*"):
        if not path.is_file():
            continue
        try:
            path.resolve().relative_to(workspace_root)
        except ValueError:
            continue
        files.append(path.relative_to(WORKSPACE_DIR).as_posix())
    return sorted(files, key=str.lower)


def _validate_upload_filename(filename: str) -> str:
    """Accept a single workspace filename, never a client-supplied path."""
    if (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or any(ord(character) < 32 for character in filename)
    ):
        raise ValueError("파일명에 경로 또는 사용할 수 없는 문자가 포함되어 있습니다.")
    return filename


def _local_upload_path(filename: str) -> Path:
    """Resolve an upload target and ensure it remains inside workspace/."""
    safe_name = _validate_upload_filename(filename)
    root = WORKSPACE_DIR.resolve()
    target = root / safe_name
    if target.is_symlink():
        raise ValueError("심볼릭 링크를 통한 파일 업로드는 허용되지 않습니다.")
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(root)
    except ValueError as exc:
        raise ValueError("workspace 밖의 경로에는 파일을 저장할 수 없습니다.") from exc
    return target


def _local_workspace_file_path(relative_path: str) -> Path:
    """Resolve a listed workspace path without following it outside workspace/."""
    if not relative_path or "\\" in relative_path:
        raise ValueError("workspace 내부의 상대 파일 경로가 필요합니다.")
    root = WORKSPACE_DIR.resolve()
    target = (root / relative_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("workspace 밖의 파일에는 접근할 수 없습니다.") from exc
    if target == root:
        raise ValueError("workspace 폴더 자체는 파일로 사용할 수 없습니다.")
    return target


def _save_local_upload(path: Path, content: bytes, overwrite: bool) -> None:
    """Save an upload locally; new files are exclusive and replacements are atomic."""
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    if overwrite:
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=WORKSPACE_DIR, prefix=".openagent-upload-", delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(content)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    else:
        with path.open("xb") as target_file:
            target_file.write(content)


def _repository_workspace_paths() -> list[str]:
    """List repository workspace files that can be safely copied to cloud storage."""
    if not WORKSPACE_DIR.is_dir():
        return []
    root = WORKSPACE_DIR.resolve()
    paths = []
    for file_path in WORKSPACE_DIR.rglob("*"):
        if not file_path.is_file():
            continue
        try:
            file_path.resolve().relative_to(root)
        except ValueError:
            continue
        paths.append(file_path.relative_to(WORKSPACE_DIR).as_posix())
    return sorted(paths, key=str.lower)


def _import_repository_workspace(store, relative_paths: list[str]) -> int:
    """Copy selected checked-out workspace files to remote storage on request."""
    copied = 0
    if not WORKSPACE_DIR.is_dir():
        return copied
    root = WORKSPACE_DIR.resolve()
    for relative_path in relative_paths:
        file_path = (WORKSPACE_DIR / relative_path).resolve()
        try:
            file_path.resolve().relative_to(root)
            if not file_path.is_file():
                continue
            store.write_file_bytes(relative_path, file_path.read_bytes())
            copied += 1
        except (OSError, ValueError):
            continue
    return copied


def _show_execution_details(metadata: dict | None) -> None:
    with st.expander("실행된 MCP 도구 및 추론 과정"):
        if not metadata:
            st.caption("실행 메타데이터가 없습니다.")
            return

        called_tools = metadata.get("called_tools", [])
        status_labels = {
            "completed": "완료",
            "waiting_approval": "사용자 승인 대기",
            "max_iterations": "반복 횟수 제한 도달",
            "time_limit": "실행 시간 제한 도달",
            "failed": "오류",
            "cancelled": "사용자 취소",
        }
        status = metadata.get("status")
        if status:
            st.caption(f"작업 상태: {status_labels.get(status, status)}")
        if called_tools:
            st.markdown("**호출된 MCP 도구**")
            for tool_name in called_tools:
                st.markdown(f"- `{tool_name}`")
        else:
            st.caption("호출된 MCP 도구가 없습니다.")

        st.metric("소요 시간", f"{metadata.get('latency_ms', 0):,} ms")
        st.caption(f"모델: {metadata.get('model', '알 수 없음')}")
        plan = metadata.get("plan", [])
        if plan:
            st.markdown("**작업 계획**")
            for index, step in enumerate(plan, start=1):
                st.markdown(f"{index}. {step.get('title', '작업 단계')}")
                st.caption(f"완료 기준: {step.get('done_when', '')}")
        completion_criteria = metadata.get("completion_criteria")
        if completion_criteria:
            st.caption(f"전체 완료 조건: {completion_criteria}")
        actions = metadata.get("completed_actions", [])
        if actions:
            st.markdown("**실행 단계와 도구 결과**")
            for action in actions:
                label = "오류 결과" if action.get("status") == "error" else action.get("status", "실행")
                st.markdown(f"- `{action.get('tool_name', '도구')}` · {label}")
                st.caption(action.get("result_summary", ""))
        if metadata.get("iterations") is not None:
            st.caption(
                f"실행 반복: {metadata['iterations']}/{metadata.get('max_iterations', '?')} · "
                f"Gemini 요청: {metadata.get('model_requests', 0)}회 · "
                f"활성 실행 시간: {metadata.get('elapsed_seconds', 0):g}초"
            )
        st.caption("표시 항목은 도구 호출 기록과 처리 시간이며, 모델의 내부 추론 내용은 표시하지 않습니다.")
        if not metadata.get("success", False) and not metadata.get("pending_approval", False):
            st.warning("요청이 정상 완료되지 않았습니다.")


def _task_status_label(status: str | None) -> str:
    return {
        "running": "실행 중",
        "waiting_approval": "사용자 승인 대기",
        "max_iterations": "반복 제한으로 일시 중지",
        "time_limit": "시간 제한으로 일시 중지",
        "failed": "오류로 중단",
        "interrupted": "서버 중단 후 재개 대기",
        "completed": "완료",
        "cancelled": "취소됨",
    }.get(status or "", status or "상태 없음")


def _checkpoint_message(status: str, snapshot: dict) -> str:
    if status == "waiting_approval":
        calls = snapshot.get("current_function_calls", [])
        index = snapshot.get("current_call_index", 0)
        if index < len(calls):
            call = calls[index]
            return f"파일 변경 도구 `{call.get('name', '알 수 없음')}` 실행 승인이 필요합니다."
        return "파일 변경 작업 승인이 필요합니다."
    if status == "running":
        return "작업을 단계별로 실행하고 있습니다."
    if status == "max_iterations":
        return "반복 제한에 도달했습니다. 진행 지점에서 이어서 실행할 수 있습니다."
    if status == "time_limit":
        return "실행 시간 제한에 도달했습니다. 저장된 지점에서 이어서 실행할 수 있습니다."
    if status == "interrupted":
        return "서버 실행이 중단된 것으로 보입니다. 저장된 지점에서 이어서 실행할 수 있습니다."
    if status == "failed":
        action = snapshot.get("action_in_progress")
        if action and action.get("mutating"):
            return (
                f"`{action.get('tool_name', '파일 변경')}` 실행 결과를 확인하지 못했습니다. "
                "파일이 이미 변경됐을 수 있으므로 workspace를 확인한 뒤 새 요청으로 이어가세요."
            )
        return "작업 중 오류가 발생했습니다. 안전한 저장 지점에서 이어서 실행할 수 있습니다."
    return f"작업 상태: {_task_status_label(status)}"


def _save_task_checkpoint(
    task_id: str,
    agent: OpenAgent,
    snapshot: dict,
    run_metadata,
) -> None:
    status = run_metadata.status
    metadata = _metadata_to_dict(
        agent, pending_approval=status == "waiting_approval"
    ) or {}
    metadata.update(
        {
            "task_id": task_id,
            "agent_state": snapshot,
            "checkpoint_at": datetime.now(timezone.utc).isoformat(),
            "resume_blocked_reason": (
                snapshot.get("reason")
                if snapshot.get("resumable") is False
                else None
            ),
        }
    )
    pending_action = None
    if status == "waiting_approval":
        calls = snapshot.get("current_function_calls", [])
        index = snapshot.get("current_call_index", 0)
        if index < len(calls):
            call = calls[index]
            pending_action = {
                "tool_name": call.get("name"),
                "arguments": call.get("args") or {},
                "status": "pending",
            }
    update = {
        "content": _checkpoint_message(status, snapshot),
        "metadata": metadata,
        "pending_action": pending_action,
    }
    st.session_state.messages = update_chat_message(task_id, update)


def _checkpoint_age_seconds(metadata: dict) -> float | None:
    value = metadata.get("checkpoint_at")
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - timestamp).total_seconds())
    except ValueError:
        return None


def _reconcile_task_messages(messages: list[dict]) -> list[dict]:
    """Reconcile persisted status with live agents and recoverable snapshots."""
    reconciled = messages
    for message in list(reconciled):
        if message.get("role") != "assistant" or not isinstance(message.get("metadata"), dict):
            continue
        metadata = message["metadata"]
        task_id = metadata.get("task_id") or message.get("message_id")
        status = metadata.get("status")
        with _ACTIVE_AGENT_TASKS_LOCK:
            live_agent = _ACTIVE_AGENT_TASKS.get(task_id)

        if live_agent is not None:
            actual_status = live_agent.current_status or status
            if actual_status != status:
                snapshot = live_agent.export_run_state() or {}
                _save_task_checkpoint(task_id, live_agent, snapshot, live_agent.last_run_metadata)
                reconciled = st.session_state.messages
            continue

        snapshot = metadata.get("agent_state")
        age = _checkpoint_age_seconds(metadata)
        if (
            isinstance(snapshot, dict)
            and snapshot.get("status")
            in {"waiting_approval", "max_iterations", "time_limit", "failed", "interrupted", "completed"}
            and snapshot.get("status") != status
        ):
            snapshot_status = snapshot.get("status")
            if snapshot_status in {
                "waiting_approval", "max_iterations", "time_limit", "failed", "interrupted", "completed"
            }:
                pending_action = (
                    _pending_action_from_snapshot(snapshot)
                    if snapshot_status == "waiting_approval"
                    else None
                )
                if snapshot_status == "waiting_approval" and pending_action is None:
                    snapshot_status = "interrupted"
                    snapshot = {
                        **snapshot,
                        "resumable": False,
                        "reason": "승인 대기 체크포인트에 실행할 도구 정보가 없습니다.",
                    }
                metadata = dict(metadata)
                metadata["status"] = snapshot_status
                metadata["pending_approval"] = snapshot_status == "waiting_approval"
                metadata["agent_state"] = snapshot
                metadata["resume_blocked_reason"] = (
                    snapshot.get("reason")
                    if snapshot.get("resumable") is False
                    else None
                )
                reconciled = update_chat_message(
                    task_id,
                    {
                        "content": _checkpoint_message(snapshot_status, snapshot),
                        "metadata": metadata,
                        "pending_action": pending_action,
                    },
                )
                status = snapshot_status

        if status == "waiting_approval" and isinstance(snapshot, dict):
            pending_action = _pending_action_from_snapshot(snapshot)
            if pending_action is None:
                snapshot_status = snapshot.get("status")
                reconciled_status = (
                    snapshot_status
                    if snapshot_status in {"max_iterations", "time_limit", "failed", "interrupted"}
                    else "interrupted"
                )
                metadata = dict(metadata)
                metadata["status"] = reconciled_status
                metadata["pending_approval"] = False
                metadata["resume_blocked_reason"] = (
                    "저장된 승인 정보와 에이전트의 실행 위치가 일치하지 않아 승인 버튼을 숨겼습니다."
                )
                reconciled = update_chat_message(
                    task_id,
                    {
                        "content": _checkpoint_message(reconciled_status, snapshot),
                        "metadata": metadata,
                        "pending_action": None,
                    },
                )
                continue
            if message.get("pending_action") != pending_action:
                metadata = dict(metadata)
                metadata["pending_approval"] = True
                reconciled = update_chat_message(
                    task_id,
                    {"metadata": metadata, "pending_action": pending_action},
                )
                continue
        if status == "running" and (age is None or age >= STALE_RUNNING_SECONDS):
            metadata = dict(metadata)
            if isinstance(snapshot, dict) and snapshot.get("resumable") is not False:
                snapshot = dict(snapshot)
                snapshot["status"] = "interrupted"
                metadata["agent_state"] = snapshot
            else:
                metadata["resume_blocked_reason"] = (
                    snapshot.get("reason")
                    if isinstance(snapshot, dict)
                    else "마지막 실행 지점이 저장되기 전에 서버가 중단됐습니다."
                )
            metadata["status"] = "interrupted"
            metadata["pending_approval"] = False
            update = {
                "content": _checkpoint_message("interrupted", snapshot or {}),
                "metadata": metadata,
                "pending_action": None,
            }
            reconciled = update_chat_message(task_id, update)
            continue

        if status == "waiting_approval" and (
            not isinstance(snapshot, dict) or snapshot.get("resumable") is False
        ):
            metadata = dict(metadata)
            metadata["status"] = "failed"
            metadata["pending_approval"] = False
            metadata["resume_blocked_reason"] = (
                metadata.get("resume_blocked_reason")
                or "승인 대기 상태를 복원할 수 있는 체크포인트가 없습니다."
            )
            reconciled = update_chat_message(
                task_id,
                {
                    "content": "승인 대기 작업의 저장 상태가 없어 실행을 재개할 수 없습니다.",
                    "metadata": metadata,
                    "pending_action": None,
                },
            )
    return reconciled


def _render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            metadata = message.get("metadata") or {}
            status = metadata.get("status")
            if status and status != "completed":
                st.info(f"작업 상태: {_task_status_label(status)}")
            _show_execution_details(metadata)
            if message.get("pending_action") or status == "waiting_approval":
                _render_pending_action(message)
            elif status in {"max_iterations", "time_limit", "failed", "interrupted"}:
                _render_resume_control(message)


def _get_task_agent(message: dict) -> OpenAgent | None:
    metadata = message.get("metadata") or {}
    task_id = metadata.get("task_id") or message.get("message_id")
    if not task_id:
        return None
    with _ACTIVE_AGENT_TASKS_LOCK:
        agent = _ACTIVE_AGENT_TASKS.get(task_id)
    if agent is not None:
        return agent

    if metadata.get("status") == "running":
        return None
    snapshot = metadata.get("agent_state")
    if not isinstance(snapshot, dict):
        return None
    snapshot = dict(snapshot)
    # The saved task header is the UI's current state. Prefer the more
    # conservative interrupted state if the snapshot says it was still running.
    if metadata.get("status") == "interrupted":
        snapshot["status"] = "interrupted"
    try:
        agent = OpenAgent()
        agent.restore_run_state(snapshot)
    except Exception as exc:
        logger.warning("저장된 작업 상태를 복원하지 못했습니다: %s", exc)
        return None
    with _ACTIVE_AGENT_TASKS_LOCK:
        _ACTIVE_AGENT_TASKS[task_id] = agent
    return agent


def _render_resume_control(message: dict) -> None:
    metadata = message.get("metadata") or {}
    blocked_reason = metadata.get("resume_blocked_reason")
    agent = _get_task_agent(message)
    if agent is not None and agent.can_resume:
        if st.button("이어서 실행", key=f"resume_task_{message['message_id']}", type="primary"):
            _resume_paused_task(message)
            st.rerun()
        return

    snapshot = metadata.get("agent_state") or {}
    action = snapshot.get("action_in_progress") if isinstance(snapshot, dict) else None
    if action and action.get("mutating"):
        st.warning(
            f"`{action.get('tool_name', '파일 변경')}` 실행 결과가 저장되지 않았습니다. "
            "중복 실행을 막기 위해 자동 재개하지 않습니다. workspace 파일을 확인한 뒤 새 요청으로 이어가세요."
        )
    elif blocked_reason:
        st.warning(blocked_reason)
    else:
        st.caption("저장된 실행 지점을 복원할 수 없습니다. 작업 요청을 새로 보내 주세요.")


def _render_pending_action(message: dict) -> None:
    pending_action = message.get("pending_action") or _pending_action_from_snapshot(
        (message.get("metadata") or {}).get("agent_state")
    )
    if not pending_action:
        st.warning("승인 대기 정보가 저장된 실행 상태와 일치하지 않습니다.")
        return
    tool_name = pending_action.get("tool_name", "알 수 없는 도구")
    arguments = pending_action.get("arguments", {})
    status = pending_action.get("status", "pending")

    if status != "pending":
        status_label = {"approved": "승인 후 처리 완료", "rejected": "거절 후 처리 완료"}.get(
            status, status
        )
        st.caption(f"파일 작업 상태: {status_label}")
        return

    st.warning(f"파일 변경 승인 대기: `{tool_name}` — 아직 실행되지 않았습니다.")
    st.json(arguments, expanded=True)

    message_id = message.get("message_id")
    agent = _get_task_agent(message)
    if not message_id or agent is None:
        st.caption("승인에 필요한 실행 상태를 복원하지 못했습니다. 저장된 작업 상태를 확인해 주세요.")
        return
    st.session_state.pending_agent = agent
    st.session_state.pending_action_id = message_id

    approve_column, reject_column = st.columns(2)
    if approve_column.button("승인", key=f"approve_{message_id}", type="primary"):
        _resume_pending_action(message, approved=True)
        st.rerun()
    if reject_column.button("거절", key=f"reject_{message_id}"):
        _resume_pending_action(message, approved=False)
        st.rerun()


def _pending_action_from_snapshot(snapshot: dict | None) -> dict | None:
    if not isinstance(snapshot, dict) or snapshot.get("status") != "waiting_approval":
        return None
    calls = snapshot.get("current_function_calls", [])
    index = snapshot.get("current_call_index", 0)
    if not isinstance(calls, list) or index >= len(calls):
        return None
    call = calls[index]
    return {
        "tool_name": call.get("name", "알 수 없는 도구"),
        "arguments": call.get("args") or {},
        "status": "pending",
    }


def _resume_pending_action(message: dict, *, approved: bool) -> None:
    agent = _get_task_agent(message)
    message_id = message.get("message_id")
    if agent is None or not message_id:
        return

    try:
        with st.spinner("승인 결과를 반영해 에이전트 응답을 마무리하고 있습니다..."):
            result = asyncio.run(agent.resume_with_approval(approved=approved))
        _save_agent_result(
            message,
            agent,
            result,
            approval_decision="approved" if approved else "rejected",
        )
    except Exception as exc:
        _save_agent_error(message, agent, f"승인 처리 중 오류가 발생했습니다: {exc}")


def _resume_paused_task(message: dict) -> None:
    agent = _get_task_agent(message)
    if agent is None:
        return
    try:
        with st.spinner("저장된 지점부터 작업을 이어서 실행하고 있습니다..."):
            result = asyncio.run(agent.resume())
        _save_agent_result(message, agent, result)
    except Exception as exc:
        _save_agent_error(message, agent, f"작업 재개 중 오류가 발생했습니다: {exc}")


def _save_agent_result(
    message: dict,
    agent: OpenAgent,
    result: str | PendingApproval,
    *,
    approval_decision: str | None = None,
) -> None:
    message_id = message.get("message_id")
    if not message_id:
        return
    pending = isinstance(result, PendingApproval)
    metadata = _metadata_to_dict(agent, pending_approval=pending) or {}
    metadata["task_id"] = message_id
    metadata["checkpoint_at"] = datetime.now(timezone.utc).isoformat()
    if pending:
        snapshot = agent.export_run_state() or {}
        metadata["agent_state"] = snapshot
        pending_action = {
            "tool_name": result.tool_name,
            "arguments": result.arguments,
            "status": "pending",
        }
        content = "추가 파일 변경 작업에 대한 승인이 필요합니다."
    else:
        snapshot = None
        metadata["agent_state"] = None
        metadata["resume_blocked_reason"] = None
        pending_action = None
        if approval_decision:
            previous_action = message.get("pending_action") or {}
            pending_action = {**previous_action, "status": approval_decision}
        content = str(result)

    st.session_state.messages = update_chat_message(
        message_id,
        {
            "content": content,
            "metadata": metadata,
            "pending_action": pending_action,
        },
    )
    if pending:
        st.session_state.pending_agent = agent
        st.session_state.pending_action_id = message_id
        with _ACTIVE_AGENT_TASKS_LOCK:
            _ACTIVE_AGENT_TASKS[message_id] = agent
    else:
        st.session_state.pop("pending_agent", None)
        st.session_state.pop("pending_action_id", None)
        with _ACTIVE_AGENT_TASKS_LOCK:
            _ACTIVE_AGENT_TASKS.pop(message_id, None)


def _save_agent_error(message: dict, agent: OpenAgent | None, content: str) -> None:
    message_id = message.get("message_id")
    if not message_id:
        return
    metadata = _metadata_to_dict(agent) if agent else dict(message.get("metadata") or {})
    metadata = metadata or {}
    metadata["task_id"] = message_id
    metadata["status"] = (agent.current_status if agent else None) or "failed"
    metadata["pending_approval"] = False
    metadata["checkpoint_at"] = datetime.now(timezone.utc).isoformat()
    snapshot = agent.export_run_state() if agent else metadata.get("agent_state")
    metadata["agent_state"] = snapshot
    action = snapshot.get("action_in_progress") if isinstance(snapshot, dict) else None
    metadata["resume_blocked_reason"] = (
        "파일 변경 호출의 실행 결과가 불확실합니다. workspace를 확인한 뒤 새 요청으로 이어가세요."
        if action and action.get("mutating")
        else None
    )
    st.session_state.messages = update_chat_message(
        message_id,
        {
            "content": content,
            "metadata": metadata,
            "pending_action": None,
        },
    )
    st.session_state.pop("pending_agent", None)
    st.session_state.pop("pending_action_id", None)
    if agent:
        with _ACTIVE_AGENT_TASKS_LOCK:
            _ACTIVE_AGENT_TASKS[message_id] = agent


def _metadata_to_dict(
    agent: OpenAgent, *, pending_approval: bool = False
) -> dict | None:
    metadata = agent.last_run_metadata
    if metadata is None:
        return None
    return {
        "model": metadata.model,
        "called_tools": metadata.called_tools,
        "success": metadata.success,
        "latency_ms": metadata.latency_ms,
        "timestamp": metadata.timestamp,
        "pending_approval": pending_approval,
        "status": metadata.status,
        "plan": metadata.plan,
        "completion_criteria": metadata.completion_criteria,
        "completed_actions": metadata.completed_actions,
        "iterations": metadata.iterations,
        "max_iterations": metadata.max_iterations,
        "model_requests": metadata.model_requests,
        "elapsed_seconds": metadata.elapsed_seconds,
    }


def _read_recent_logs() -> pd.DataFrame:
    store = get_supabase_store()
    if store is not None:
        return pd.DataFrame(
            store.load_recent_benchmark_logs(),
            columns=["timestamp", "prompt", "model", "called_tools", "success", "latency_ms"],
        )

    if not DEFAULT_BENCHMARK_PATH.is_file():
        return pd.DataFrame(
            columns=["timestamp", "prompt", "model", "called_tools", "success", "latency_ms"]
        )

    with DEFAULT_BENCHMARK_PATH.open("r", encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))[-5:]
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="OpenAgent", page_icon="🤖", layout="wide")
    _authentication_gate()

    st.title("OpenAgent - 자율 업무 에이전트")
    st.write(
        "자연어 요청을 Gemini가 해석하고, MCP 파일 서버의 읽기 도구를 실행한 뒤 "
        "결과를 대화로 돌려줍니다. 실행 기록은 설정된 저장소에 누적됩니다."
    )
    st.caption("구조: Streamlit UI → OpenAgent 실행 엔진 → Gemini LLM ↔ MCP 파일 서버 → workspace/")
    if get_supabase_store() is not None:
        st.caption("대화와 실행 기록은 Supabase 데이터베이스에, 작업 파일은 비공개 Storage 버킷에 저장됩니다.")

    st.session_state.messages = _reconcile_task_messages(load_chat_history())
    has_active_task = any(
        message.get("role") == "assistant"
        and (message.get("metadata") or {}).get("status")
        in {"running", "waiting_approval"}
        for message in st.session_state.messages
    )
    if "selected_workspace_file" not in st.session_state:
        st.session_state.selected_workspace_file = None

    with st.sidebar:
        st.header("OpenAgent 정보")
        model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        st.markdown("**현재 LLM 모델**")
        st.code(model_name, language=None)

        sync_column, clear_column = st.columns(2)
        with sync_column:
            if st.button("대화 새로고침(동기화)", use_container_width=True):
                st.session_state.messages = _reconcile_task_messages(load_chat_history())
                has_active_task = any(
                    message.get("role") == "assistant"
                    and (message.get("metadata") or {}).get("status")
                    in {"running", "waiting_approval"}
                    for message in st.session_state.messages
                )
        with clear_column:
            if st.button(
                "대화 내역 초기화",
                use_container_width=True,
                disabled=has_active_task,
                help="실행 중이거나 승인을 기다리는 작업이 끝난 뒤 초기화할 수 있습니다."
                if has_active_task
                else None,
            ):
                save_chat_history([])
                st.session_state.messages = []
                st.session_state.pop("pending_agent", None)
                st.session_state.pop("pending_action_id", None)

        st.divider()
        st.subheader("workspace 파일")
        workspace_store = get_supabase_store()
        workspace_files = _workspace_files()

        # Clear a prior confirmation after a successful upload so the next
        # upload requires a fresh, deliberate overwrite confirmation.
        cleared_overwrite_name = st.session_state.pop(
            "_clear_upload_overwrite_for", None
        )
        if cleared_overwrite_name:
            st.session_state.pop(
                f"workspace_upload_overwrite_{cleared_overwrite_name}", None
            )
        if st.session_state.pop("_clear_workspace_upload", False):
            st.session_state.pop("workspace_upload", None)

        uploaded_file = st.file_uploader(
            "workspace에 파일 업로드",
            max_upload_size=MAX_UPLOAD_SIZE_MB,
            help=f"파일 하나씩 업로드할 수 있습니다. 최대 크기는 {MAX_UPLOAD_SIZE_MB} MB입니다.",
            key="workspace_upload",
        )
        if uploaded_file is not None:
            try:
                upload_name = _validate_upload_filename(uploaded_file.name)
                if uploaded_file.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                    raise ValueError(
                        f"파일 크기는 {MAX_UPLOAD_SIZE_MB} MB 이하여야 합니다."
                    )

                if workspace_store is not None:
                    matching_entry = next(
                        (
                            entry
                            for entry in workspace_store.list_entries("")
                            if entry.get("name") == upload_name
                        ),
                        None,
                    )
                    is_folder = bool(
                        matching_entry
                        and matching_entry.get("id") is None
                        and not matching_entry.get("metadata")
                    )
                    already_exists = matching_entry is not None and not is_folder
                else:
                    local_target = _local_upload_path(upload_name)
                    is_folder = local_target.is_dir()
                    already_exists = local_target.exists() and not is_folder

                if is_folder:
                    st.error(
                        f"'{upload_name}'은(는) 이미 폴더 이름으로 사용 중입니다. 다른 파일명을 선택해 주세요."
                    )
                else:
                    overwrite = False
                    if already_exists:
                        overwrite = st.checkbox(
                            f"기존 파일 '{upload_name}'을(를) 덮어쓰겠습니다.",
                            key=f"workspace_upload_overwrite_{upload_name}",
                        )
                        st.warning(
                            "같은 이름의 파일이 있습니다. 덮어쓰기 확인을 선택해야 업로드할 수 있습니다."
                        )

                    if st.button(
                        "파일 업로드",
                        key="workspace_upload_button",
                        disabled=already_exists and not overwrite,
                        use_container_width=True,
                    ):
                        content = uploaded_file.getvalue()
                        if len(content) > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                            raise ValueError(
                                f"파일 크기는 {MAX_UPLOAD_SIZE_MB} MB 이하여야 합니다."
                            )
                        if workspace_store is not None:
                            content_type = (
                                uploaded_file.type
                                or mimetypes.guess_type(upload_name)[0]
                                or "application/octet-stream"
                            )
                            workspace_store.upload_file_bytes(
                                upload_name,
                                content,
                                content_type=content_type,
                                overwrite=overwrite,
                            )
                        else:
                            _save_local_upload(
                                local_target, content, overwrite=overwrite
                            )
                        st.session_state.selected_workspace_file = upload_name
                        st.session_state["_clear_upload_overwrite_for"] = upload_name
                        st.session_state["_clear_workspace_upload"] = True
                        st.success(f"'{upload_name}' 파일을 workspace에 업로드했습니다.")
                        st.rerun()
            except ValueError as exc:
                st.error(str(exc))
            except FileExistsError:
                st.error(
                    "파일 업로드 중 같은 이름의 파일이 먼저 저장되었습니다. 목록을 새로 고친 뒤 확인해 주세요."
                )
            except Exception as exc:
                st.error(f"파일을 업로드하지 못했습니다: {exc}")

        workspace_files = _workspace_files()
        if not workspace_files:
            if workspace_store is not None:
                st.caption("클라우드 workspace가 비어 있습니다.")
            else:
                st.caption("workspace/ 폴더에 파일이 없습니다.")
        else:
            st.caption(f"파일 {len(workspace_files)}개 · 목록은 화면을 새로 그릴 때 갱신됩니다.")
            for relative_path in workspace_files:
                if st.button(
                    f"📄 {relative_path}",
                    key=f"workspace_file_{relative_path}",
                    use_container_width=True,
                ):
                    st.session_state.selected_workspace_file = relative_path

            selected = st.session_state.selected_workspace_file
            if selected:
                try:
                    if selected not in workspace_files:
                        raise ValueError("선택한 파일이 현재 workspace 목록에 없습니다.")
                    store = get_supabase_store()
                    if store is not None:
                        file_bytes = store.read_file_bytes(selected)
                    else:
                        selected_path = _local_workspace_file_path(selected)
                        if not selected_path.is_file():
                            raise ValueError("선택한 경로는 파일이 아닙니다.")
                        file_bytes = selected_path.read_bytes()

                    download_name = selected.rsplit("/", 1)[-1]
                    download_mime = (
                        mimetypes.guess_type(download_name)[0]
                        or "application/octet-stream"
                    )
                    st.download_button(
                        "선택 파일 다운로드",
                        data=file_bytes,
                        file_name=download_name,
                        mime=download_mime,
                        key=f"workspace_download_{selected}",
                        on_click="ignore",
                        use_container_width=True,
                    )
                    st.markdown(f"**미리보기: `{selected}`**")
                    try:
                        content = file_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        st.caption("바이너리 파일은 미리보기 없이 원본 그대로 다운로드할 수 있습니다.")
                    else:
                        st.text_area(
                            "파일 내용",
                            value=content,
                            height=220,
                            disabled=True,
                            label_visibility="collapsed",
                        )
                except (OSError, UnicodeError, ValueError):
                    st.warning("파일을 미리 볼 수 없습니다.")
                except Exception:
                    st.warning("파일을 불러오지 못했습니다. 저장소 연결과 파일 상태를 확인해 주세요.")

        if workspace_store is not None:
            missing_repository_files = sorted(
                set(_repository_workspace_paths()) - set(workspace_files), key=str.lower
            )
            if missing_repository_files and st.button(
                "기본 workspace 파일 가져오기",
                use_container_width=True,
                help="아직 클라우드 버킷에 없는 저장소 기본 파일만 비공개 버킷으로 복사합니다.",
            ):
                try:
                    copied_count = _import_repository_workspace(
                        workspace_store, missing_repository_files
                    )
                    st.success(f"기본 파일 {copied_count}개를 클라우드 workspace로 복사했습니다.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"기본 파일을 복사하지 못했습니다: {exc}")

        st.divider()
        st.subheader("예시 요청")
        example_prompts = [
            "workspace 폴더의 파일 목록을 보여줘",
            "회의록 파일을 찾아 핵심 내용을 요약해 줘",
            "할 일 파일에서 완료되지 않은 항목을 찾아줘",
        ]
        selected_prompt = None
        for index, example in enumerate(example_prompts, start=1):
            if st.button(
                example,
                key=f"example_prompt_{index}",
                use_container_width=True,
            ):
                selected_prompt = example

        st.divider()
        st.subheader("최근 실행 로그")
        try:
            recent_logs = _read_recent_logs()
            if recent_logs.empty:
                st.caption("아직 실행 로그가 없습니다.")
            else:
                st.dataframe(recent_logs, hide_index=True, use_container_width=True)
        except (OSError, UnicodeError, csv.Error, pd.errors.ParserError) as exc:
            st.warning(f"로그 파일을 읽지 못했습니다: {exc}")
        except Exception:
            st.warning("클라우드 실행 로그를 읽지 못했습니다. Supabase 설정을 확인해 주세요.")

        if os.getenv("APP_PASSWORD"):
            st.divider()
            if st.button("잠금(로그아웃)", use_container_width=True):
                st.session_state.pop("authenticated", None)
                st.rerun()

    for message in st.session_state.messages:
        _render_message(message)

    if has_active_task:
        st.caption("실행 중이거나 승인을 기다리는 작업이 있습니다. 해당 작업이 끝나면 새 요청을 입력할 수 있습니다.")
    prompt = st.chat_input(
        "OpenAgent에게 업무를 요청하세요",
        disabled=has_active_task,
    )
    prompt = prompt or selected_prompt
    if not prompt:
        return

    user_message = {"role": "user", "content": prompt}
    st.session_state.messages = append_chat_message(user_message)
    # append_chat_message returns the latest shared history, including any
    # messages another browser added since this Streamlit session last reran.
    conversation_history = st.session_state.messages[:-1]
    _render_message(user_message)

    task_id = uuid4().hex
    assistant_message = {
        "message_id": task_id,
        "role": "assistant",
        "content": "작업을 시작하고 있습니다.",
        "metadata": {
            "task_id": task_id,
            "status": "running",
            "success": False,
            "pending_approval": False,
            "checkpoint_at": datetime.now(timezone.utc).isoformat(),
            "agent_state": None,
        },
    }
    st.session_state.messages = append_chat_message(assistant_message)

    agent = None
    answer: str
    pending_action = None
    failed = False
    with st.chat_message("assistant"):
        with st.spinner("요청을 분석하고 MCP 도구를 실행하고 있습니다..."):
            try:
                def persist_checkpoint(snapshot, run_metadata):
                    if agent is not None:
                        _save_task_checkpoint(task_id, agent, snapshot, run_metadata)

                agent = OpenAgent(checkpoint_callback=persist_checkpoint)
                with _ACTIVE_AGENT_TASKS_LOCK:
                    _ACTIVE_AGENT_TASKS[task_id] = agent
                result = asyncio.run(agent.run(prompt, history=conversation_history))
                if isinstance(result, PendingApproval):
                    answer = "파일 변경 작업에 대한 승인이 필요합니다."
                    pending_action = {
                        "tool_name": result.tool_name,
                        "arguments": result.arguments,
                        "status": "pending",
                    }
                else:
                    answer = result
            except Exception as exc:  # Present setup, model, and MCP errors in the chat.
                answer = f"요청을 처리하지 못했습니다: {exc}"
                failed = True

        st.markdown(answer)
        metadata = _metadata_to_dict(
            agent, pending_approval=bool(pending_action)
        ) if agent else {
            "task_id": task_id,
            "status": "failed",
            "success": False,
            "pending_approval": False,
        }
        metadata["task_id"] = task_id
        metadata["checkpoint_at"] = datetime.now(timezone.utc).isoformat()
        if pending_action or failed:
            metadata["agent_state"] = agent.export_run_state() if agent else None
        else:
            metadata["agent_state"] = None
            metadata["resume_blocked_reason"] = None
        _show_execution_details(metadata)

    update_chat_message(
        task_id,
        {
            "content": answer,
            "metadata": metadata,
            "pending_action": pending_action,
        },
    )
    st.session_state.messages = load_chat_history()
    if pending_action:
        st.session_state.pending_agent = agent
        st.session_state.pending_action_id = task_id
    else:
        st.session_state.pop("pending_agent", None)
        st.session_state.pop("pending_action_id", None)
        if agent is None or not agent.can_resume:
            with _ACTIVE_AGENT_TASKS_LOCK:
                _ACTIVE_AGENT_TASKS.pop(task_id, None)
    st.rerun()


if __name__ == "__main__":
    main()
