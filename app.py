"""Streamlit chat interface for OpenAgent."""

import asyncio
import csv
import hmac
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from backend.agent import DEFAULT_BENCHMARK_PATH, OpenAgent
from backend.chat_history import append_chat_message, load_chat_history, save_chat_history
from backend.config import DEFAULT_GEMINI_MODEL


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


def _workspace_files() -> list[Path]:
    """Return current regular files that resolve inside workspace."""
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
        files.append(path)
    return sorted(files, key=lambda path: path.relative_to(WORKSPACE_DIR).as_posix().lower())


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
        if not metadata.get("success", False):
            st.warning("요청이 정상 완료되지 않았습니다.")


def _render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _show_execution_details(message.get("metadata"))


def _read_recent_logs() -> pd.DataFrame:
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
        "결과를 대화로 돌려줍니다. 실행 기록은 CSV 파일에 누적됩니다."
    )
    st.caption("구조: Streamlit UI → OpenAgent 실행 엔진 → Gemini LLM ↔ MCP 파일 서버 → workspace/")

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

        st.divider()
        st.subheader("workspace 파일")
        workspace_files = _workspace_files()
        if not workspace_files:
            st.caption("workspace/ 폴더에 파일이 없습니다.")
        else:
            st.caption(f"파일 {len(workspace_files)}개 · 목록은 화면을 새로 그릴 때 갱신됩니다.")
            for file_path in workspace_files:
                relative_path = file_path.relative_to(WORKSPACE_DIR).as_posix()
                if st.button(
                    f"📄 {relative_path}",
                    key=f"workspace_file_{relative_path}",
                    use_container_width=True,
                ):
                    st.session_state.selected_workspace_file = relative_path

            selected = st.session_state.selected_workspace_file
            if selected:
                selected_path = (WORKSPACE_DIR / selected).resolve()
                try:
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

        if os.getenv("APP_PASSWORD"):
            st.divider()
            if st.button("잠금(로그아웃)", use_container_width=True):
                st.session_state.pop("authenticated", None)
                st.rerun()

    for message in st.session_state.messages:
        _render_message(message)

    prompt = st.chat_input("OpenAgent에게 업무를 요청하세요")
    prompt = prompt or selected_prompt
    if not prompt:
        return

    user_message = {"role": "user", "content": prompt}
    st.session_state.messages = append_chat_message(user_message)
    _render_message(user_message)

    agent = None
    answer = ""
    error = None
    with st.chat_message("assistant"):
        with st.spinner("요청을 분석하고 MCP 도구를 실행하고 있습니다..."):
            try:
                agent = OpenAgent()
                answer = asyncio.run(agent.run(prompt))
            except Exception as exc:  # Present setup, model, and MCP errors in the chat.
                error = str(exc)
                answer = f"요청을 처리하지 못했습니다: {error}"

        st.markdown(answer)
        metadata_object = agent.last_run_metadata if agent else None
        metadata = (
            {
                "model": metadata_object.model,
                "called_tools": metadata_object.called_tools,
                "success": metadata_object.success,
                "latency_ms": metadata_object.latency_ms,
                "timestamp": metadata_object.timestamp,
            }
            if metadata_object
            else None
        )
        _show_execution_details(metadata)

    st.session_state.messages = append_chat_message(
        {"role": "assistant", "content": answer, "metadata": metadata}
    )
    st.rerun()


if __name__ == "__main__":
    main()
