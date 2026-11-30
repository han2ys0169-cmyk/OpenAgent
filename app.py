"""Streamlit chat interface for OpenAgent."""

import asyncio
import csv
import hmac
import os
from pathlib import Path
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
        if called_tools:
            st.markdown("**호출된 MCP 도구**")
            for tool_name in called_tools:
                st.markdown(f"- `{tool_name}`")
        else:
            st.caption("호출된 MCP 도구가 없습니다.")

        st.metric("소요 시간", f"{metadata.get('latency_ms', 0):,} ms")
        st.caption(f"모델: {metadata.get('model', '알 수 없음')}")
        st.caption("표시 항목은 도구 호출 기록과 처리 시간이며, 모델의 내부 추론 내용은 표시하지 않습니다.")
        if not metadata.get("success", False) and not metadata.get("pending_approval", False):
            st.warning("요청이 정상 완료되지 않았습니다.")


def _render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _show_execution_details(message.get("metadata"))
            if message.get("pending_action"):
                _render_pending_action(message)


def _render_pending_action(message: dict) -> None:
    pending_action = message["pending_action"]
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
    active_id = st.session_state.get("pending_action_id")
    agent = st.session_state.get("pending_agent")
    if not message_id or message_id != active_id or agent is None:
        st.caption("이 승인 요청은 요청을 시작한 브라우저 세션에서 처리할 수 있습니다.")
        return

    approve_column, reject_column = st.columns(2)
    if approve_column.button("승인", key=f"approve_{message_id}", type="primary"):
        _resume_pending_action(message, approved=True)
        st.rerun()
    if reject_column.button("거절", key=f"reject_{message_id}"):
        _resume_pending_action(message, approved=False)
        st.rerun()


def _resume_pending_action(message: dict, *, approved: bool) -> None:
    agent = st.session_state.get("pending_agent")
    message_id = message.get("message_id")
    if agent is None or not message_id:
        return

    status = "approved" if approved else "rejected"
    try:
        with st.spinner("승인 결과를 반영해 에이전트 응답을 마무리하고 있습니다..."):
            result = asyncio.run(agent.resume_with_approval(approved=approved))
        if isinstance(result, PendingApproval):
            update = {
                "content": "추가 파일 변경 작업에 대한 승인이 필요합니다.",
                "pending_action": {
                    "tool_name": result.tool_name,
                    "arguments": result.arguments,
                    "status": "pending",
                },
                "metadata": _metadata_to_dict(agent, pending_approval=True),
            }
        else:
            update = {
                "content": result,
                "pending_action": {**message["pending_action"], "status": status},
                "metadata": _metadata_to_dict(agent),
            }
    except Exception as exc:
        update = {
            "content": f"승인 처리 중 오류가 발생했습니다: {exc}",
            "pending_action": {**message["pending_action"], "status": "error"},
            "metadata": _metadata_to_dict(agent),
        }

    st.session_state.messages = update_chat_message(message_id, update)
    if update["pending_action"]["status"] == "pending":
        st.session_state.pending_agent = agent
        st.session_state.pending_action_id = message_id
    else:
        st.session_state.pop("pending_agent", None)
        st.session_state.pop("pending_action_id", None)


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

    if "messages" not in st.session_state:
        st.session_state.messages = load_chat_history()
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
                st.session_state.messages = load_chat_history()
        with clear_column:
            if st.button("대화 내역 초기화", use_container_width=True):
                save_chat_history([])
                st.session_state.messages = []
                st.session_state.pop("pending_agent", None)
                st.session_state.pop("pending_action_id", None)

        st.divider()
        st.subheader("workspace 파일")
        workspace_store = get_supabase_store()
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
                    store = get_supabase_store()
                    if store is not None:
                        content = store.read_file_bytes(selected).decode("utf-8")
                    else:
                        selected_path = (WORKSPACE_DIR / selected).resolve()
                        selected_path.relative_to(WORKSPACE_DIR.resolve())
                        content = selected_path.read_text(encoding="utf-8")
                    st.markdown(f"**미리보기: `{selected}`**")
                    st.text_area(
                        "파일 내용",
                        value=content,
                        height=220,
                        disabled=True,
                        label_visibility="collapsed",
                    )
                except (OSError, UnicodeError, ValueError):
                    st.warning("파일을 미리 볼 수 없습니다.")
                    st.session_state.selected_workspace_file = None
                except Exception:
                    st.warning("클라우드 파일을 미리 볼 수 없습니다. 저장소 연결을 확인해 주세요.")
                    st.session_state.selected_workspace_file = None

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

    has_pending_action = bool(st.session_state.get("pending_action_id"))
    if has_pending_action:
        st.caption("대기 중인 파일 변경 요청을 승인하거나 거절한 뒤 새 요청을 입력할 수 있습니다.")
    prompt = st.chat_input(
        "OpenAgent에게 업무를 요청하세요",
        disabled=has_pending_action,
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

    agent = None
    answer: str
    pending_action = None
    with st.chat_message("assistant"):
        with st.spinner("요청을 분석하고 MCP 도구를 실행하고 있습니다..."):
            try:
                agent = OpenAgent()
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

        st.markdown(answer)
        metadata = _metadata_to_dict(agent, pending_approval=bool(pending_action)) if agent else None
        _show_execution_details(metadata)

    assistant_message = {
        "message_id": uuid4().hex,
        "role": "assistant",
        "content": answer,
        "metadata": metadata,
    }
    if pending_action:
        assistant_message["pending_action"] = pending_action
        st.session_state.pending_agent = agent
        st.session_state.pending_action_id = assistant_message["message_id"]
    st.session_state.messages = append_chat_message(assistant_message)
    st.rerun()


if __name__ == "__main__":
    main()
