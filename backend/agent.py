"""Gemini agent orchestration for the local MCP file server."""

import asyncio
from contextlib import asynccontextmanager
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, AsyncIterator, Callable

from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from backend.llm_client import LLMClient
from backend.supabase_store import get_supabase_store


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "evaluation" / "benchmark_logs.csv"
CSV_COLUMNS = ["timestamp", "prompt", "model", "called_tools", "success", "latency_ms"]
MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 16_000
MAX_HISTORY_MESSAGE_CHARS = 4_000


def _clip_history_message(role: str, content: str) -> str:
    """Bound a single past message while retaining the most useful section."""
    if len(content) <= MAX_HISTORY_MESSAGE_CHARS:
        return content
    if role == "user":
        return content[:MAX_HISTORY_MESSAGE_CHARS] + "\n[이전 사용자 메시지의 뒷부분은 생략됨]"
    return "[이전 assistant 메시지의 앞부분은 생략됨]\n" + content[-MAX_HISTORY_MESSAGE_CHARS:]


def _build_gemini_contents(prompt: str, history: list[dict] | None) -> list[types.Content]:
    """Convert recent completed user/assistant turns to Gemini contents.

    Pending approvals and incomplete exchanges are omitted. History is limited
    to six completed turns and 16,000 characters; the new prompt is appended
    separately and is never counted or duplicated in that history window.
    """
    turns: list[list[tuple[str, str]]] = []
    active_turn: list[tuple[str, str]] | None = None
    for message in history or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
            continue
        pending_action = message.get("pending_action")
        if (
            role == "assistant"
            and isinstance(pending_action, dict)
            and pending_action.get("status") == "pending"
        ):
            continue
        if role == "user":
            # A new user message replaces any incomplete prior turn.
            active_turn = [("user", content)]
        elif active_turn is not None:
            active_turn.append(("model", content))
            turns.append(active_turn)
            active_turn = None

    selected_turns: list[list[types.Content]] = []
    used_chars = 0
    for turn in reversed(turns[-MAX_HISTORY_TURNS:]):
        converted = [
            types.Content(
                role=gemini_role,
                parts=[types.Part(text=_clip_history_message(gemini_role, content))],
            )
            for gemini_role, content in turn
        ]
        turn_chars = sum(len(part.text or "") for item in converted for part in item.parts)
        if used_chars + turn_chars > MAX_HISTORY_CHARS:
            break
        selected_turns.append(converted)
        used_chars += turn_chars

    contents = [item for turn in reversed(selected_turns) for item in turn]
    contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
    return contents


@dataclass(frozen=True)
class AgentRunMetadata:
    """Safe-to-display execution details for the most recent agent run."""

    model: str
    called_tools: list[str]
    success: bool
    latency_ms: int
    timestamp: str


class AgentExecutionError(RuntimeError):
    """Raised when the agent cannot complete the requested task."""


class MaxIterationsExceeded(AgentExecutionError):
    """Raised when the model keeps requesting tools past the configured limit."""


MUTATING_TOOLS = {"write_file", "edit_file", "delete_file"}


@dataclass(frozen=True)
class PendingApproval:
    """A requested file change that must be approved before it is executed."""

    tool_name: str
    arguments: dict[str, Any]
    conversation_state: Any = field(repr=False, compare=False)


@dataclass
class _AgentState:
    """In-memory ReAct state retained while the user reviews a pending action."""

    prompt: str
    contents: list[types.Content]
    config: types.GenerateContentConfig | None
    allowed_tool_names: set[str]
    called_tools: list[str]
    started_at: float
    iterations: int = 0
    current_function_calls: list[Any] = field(default_factory=list)
    current_call_index: int = 0
    function_responses: list[types.Part] = field(default_factory=list)


@asynccontextmanager
async def _stdio_file_server() -> AsyncIterator[ClientSession]:
    """Start the file server as a subprocess and yield an initialized MCP session."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_servers.file_server"],
        cwd=PROJECT_ROOT,
        env=None,
        encoding="utf-8",
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


class OpenAgent:
    """Run a Gemini tool-calling loop against the MCP file server."""

    def __init__(
        self,
        llm_client: Any | None = None,
        *,
        model: str | None = None,
        max_iterations: int = 5,
        benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
        session_factory: Callable[[], Any] | None = None,
        auto_approve: bool = False,
    ):
        if max_iterations < 1:
            raise ValueError("max_iterations는 1 이상이어야 합니다.")

        self.llm_client = llm_client or LLMClient()
        self.model = model or self.llm_client.model
        self.max_iterations = max_iterations
        self.benchmark_path = Path(benchmark_path)
        self.session_factory = session_factory or _stdio_file_server
        self.auto_approve = auto_approve
        self.last_run_metadata: AgentRunMetadata | None = None
        self._pending_state: _AgentState | None = None

    async def run(
        self, prompt: str, *, history: list[dict] | None = None
    ) -> str | PendingApproval:
        """Answer a prompt or pause with PendingApproval before a file change."""
        if not prompt.strip():
            raise ValueError("prompt는 빈 값일 수 없습니다.")
        if self._pending_state is not None:
            raise AgentExecutionError("대기 중인 파일 변경 승인을 먼저 처리해 주세요.")

        state = _AgentState(
            prompt=prompt,
            contents=_build_gemini_contents(prompt, history),
            config=None,
            allowed_tool_names=set(),
            called_tools=[],
            started_at=time.perf_counter(),
        )
        try:
            async with self.session_factory() as session:
                tool_result = await session.list_tools()
                declarations = [self._to_function_declaration(tool) for tool in tool_result.tools]
                state.allowed_tool_names = {tool.name for tool in tool_result.tools}
                if not declarations:
                    raise AgentExecutionError("MCP 파일 서버에서 사용할 도구를 찾지 못했습니다.")
                state.config = types.GenerateContentConfig(
                    tools=[types.Tool(function_declarations=declarations)],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                )
                result = await self._continue_react_loop(state, session)

            if isinstance(result, PendingApproval):
                self._pending_state = state
                self._set_last_run_metadata(state, success=False)
                return result

            self._finish_run(state, success=True)
            return result
        except Exception:
            self._pending_state = None
            self._finish_run(state, success=False)
            raise

    async def resume_with_approval(self, approved: bool) -> str | PendingApproval:
        """Execute or reject the pending call, then continue the same ReAct loop."""
        state = self._pending_state
        if state is None or state.current_call_index >= len(state.current_function_calls):
            raise AgentExecutionError("승인을 기다리는 파일 작업이 없습니다.")

        function_call = state.current_function_calls[state.current_call_index]
        tool_name = function_call.name
        arguments = dict(function_call.args or {})
        self._pending_state = None
        try:
            async with self.session_factory() as session:
                available_tools = await session.list_tools()
                available_names = {tool.name for tool in available_tools.tools}
                if tool_name not in available_names:
                    raise AgentExecutionError(f"MCP 서버에서 도구를 찾지 못했습니다: {tool_name}")

                if approved:
                    logger.info("사용자가 MCP 도구 실행을 승인함: %s", tool_name)
                    state.called_tools.append(tool_name)
                    result = await session.call_tool(tool_name, arguments=arguments)
                    payload = self._serialize_tool_result(result)
                else:
                    logger.info("사용자가 MCP 도구 실행을 거절함: %s", tool_name)
                    payload = {
                        "approved": False,
                        "message": "사용자가 실행을 거절했습니다. 도구는 실행되지 않았습니다.",
                    }

                state.function_responses.append(self._function_response_part(tool_name, payload))
                state.current_call_index += 1
                pending = await self._process_current_function_calls(state, session)
                if isinstance(pending, PendingApproval):
                    self._set_last_run_metadata(state, success=False)
                    return pending

                result = await self._continue_react_loop(state, session)
                if isinstance(result, PendingApproval):
                    self._pending_state = state
                    self._set_last_run_metadata(state, success=False)
                    return result

            self._finish_run(state, success=True)
            return result
        except Exception:
            self._pending_state = None
            self._finish_run(state, success=False)
            raise

    async def _continue_react_loop(
        self, state: _AgentState, session: ClientSession
    ) -> str | PendingApproval:
        while state.iterations < self.max_iterations:
            response = self.llm_client.client.models.generate_content(
                model=self.model,
                contents=state.contents,
                config=state.config,
            )
            state.iterations += 1
            model_content, function_calls = self._get_model_content(response)
            if not function_calls:
                answer = self._get_text(response, model_content)
                if not answer.strip():
                    raise AgentExecutionError("Gemini가 텍스트 답변을 반환하지 않았습니다.")
                return answer

            if model_content is not None:
                state.contents.append(model_content)
            state.current_function_calls = function_calls
            state.current_call_index = 0
            state.function_responses = []

            pending = await self._process_current_function_calls(state, session)
            if isinstance(pending, PendingApproval):
                return pending

        raise MaxIterationsExceeded(
            f"도구 실행이 최대 반복 횟수({self.max_iterations})에 도달했습니다."
        )

    async def _process_current_function_calls(
        self, state: _AgentState, session: ClientSession
    ) -> PendingApproval | None:
        while state.current_call_index < len(state.current_function_calls):
            function_call = state.current_function_calls[state.current_call_index]
            name = function_call.name
            if not name or name not in state.allowed_tool_names:
                raise AgentExecutionError(f"MCP 서버에 없는 도구를 요청했습니다: {name}")

            arguments = dict(function_call.args or {})
            if name in MUTATING_TOOLS and not self.auto_approve:
                self._pending_state = state
                return PendingApproval(
                    tool_name=name,
                    arguments=arguments,
                    conversation_state=state,
                )

            logger.info("MCP 도구 실행: %s", name)
            state.called_tools.append(name)
            result = await session.call_tool(name, arguments=arguments)
            state.function_responses.append(
                self._function_response_part(name, self._serialize_tool_result(result))
            )
            state.current_call_index += 1

        if state.function_responses:
            state.contents.append(types.Content(role="user", parts=state.function_responses))
        state.current_function_calls = []
        state.current_call_index = 0
        state.function_responses = []
        return None

    @staticmethod
    def _function_response_part(name: str, payload: Any) -> types.Part:
        return types.Part(
            function_response=types.FunctionResponse(
                name=name,
                response={"result": payload},
            )
        )

    def _set_last_run_metadata(self, state: _AgentState, *, success: bool) -> None:
        self.last_run_metadata = AgentRunMetadata(
            model=self.model,
            called_tools=list(state.called_tools),
            success=success,
            latency_ms=round((time.perf_counter() - state.started_at) * 1000),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def _finish_run(self, state: _AgentState, *, success: bool) -> None:
        latency_ms = round((time.perf_counter() - state.started_at) * 1000)
        timestamp = datetime.now(timezone.utc).isoformat()
        self.last_run_metadata = AgentRunMetadata(
            model=self.model,
            called_tools=list(state.called_tools),
            success=success,
            latency_ms=latency_ms,
            timestamp=timestamp,
        )
        self._append_benchmark_log(
            prompt=state.prompt,
            called_tools=state.called_tools,
            success=success,
            latency_ms=latency_ms,
            timestamp=timestamp,
        )

    @staticmethod
    def _to_function_declaration(tool: Any) -> types.FunctionDeclaration:
        schema = getattr(tool, "inputSchema", None) or {
            "type": "object",
            "properties": {},
        }
        return types.FunctionDeclaration(
            name=tool.name,
            description=tool.description or tool.name,
            parameters_json_schema=schema,
        )

    @staticmethod
    def _get_model_content(response: Any) -> tuple[Any | None, list[Any]]:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return None, []
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        calls = [part.function_call for part in parts if getattr(part, "function_call", None)]
        return content, calls

    @staticmethod
    def _get_text(response: Any, content: Any | None) -> str:
        if content is not None:
            parts = getattr(content, "parts", None) or []
            text = "".join(part.text for part in parts if getattr(part, "text", None))
            if text:
                return text
        return getattr(response, "text", None) or ""

    @staticmethod
    def _serialize_tool_result(result: Any) -> Any:
        structured = getattr(result, "structuredContent", None)
        if structured is None:
            structured = getattr(result, "structured_content", None)
        if structured is not None:
            payload: Any = structured
        else:
            payload = [
                getattr(block, "text", str(block))
                for block in (getattr(result, "content", None) or [])
            ]
        if getattr(result, "isError", False):
            return {"is_error": True, "result": payload}
        return payload

    def _append_benchmark_log(
        self,
        *,
        prompt: str,
        called_tools: list[str],
        success: bool,
        latency_ms: int,
        timestamp: str,
    ) -> None:
        store = get_supabase_store()
        if store is not None:
            store.append_benchmark_log(
                {
                    "timestamp": timestamp,
                    "prompt": prompt,
                    "model": self.model,
                    "called_tools": called_tools,
                    "success": success,
                    "latency_ms": latency_ms,
                }
            )
            return

        self.benchmark_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.benchmark_path.exists() or self.benchmark_path.stat().st_size == 0
        with self.benchmark_path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp": timestamp,
                    "prompt": prompt,
                    "model": self.model,
                    "called_tools": json.dumps(called_tools, ensure_ascii=False),
                    "success": success,
                    "latency_ms": latency_ms,
                }
            )


async def run_agent(
    prompt: str,
    *,
    history: list[dict] | None = None,
    **agent_options: Any,
) -> str | PendingApproval:
    """Convenience function for running a single OpenAgent request."""
    return await OpenAgent(**agent_options).run(prompt, history=history)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OpenAgent Gemini + MCP file server")
    parser.add_argument("prompt", help="사용자 요청 문장")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="파일 쓰기·수정·삭제 도구를 사용자 승인 없이 실행합니다.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    result = asyncio.run(run_agent(args.prompt, auto_approve=args.auto_approve))
    if isinstance(result, PendingApproval):
        print("파일 변경 승인이 필요합니다. 웹 UI에서 승인하거나 --auto-approve 옵션을 사용하세요.")
        print(f"도구: {result.tool_name}")
        print(json.dumps(result.arguments, ensure_ascii=False, indent=2))
    else:
        print(result)
