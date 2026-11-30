"""Gemini agent orchestration for the local MCP file server."""

import asyncio
from contextlib import asynccontextmanager
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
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
MCP_SERVER_ENV_VARS = (
    "SUPABASE_URL",
    "SUPABASE_SECRET_KEY",
    "SUPABASE_STORAGE_BUCKET",
)
CSV_COLUMNS = ["timestamp", "prompt", "model", "called_tools", "success", "latency_ms"]
MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 16_000
MAX_HISTORY_MESSAGE_CHARS = 4_000
MAX_PLAN_STEPS = 8

PLAN_SCHEMA = types.Schema(
    type="OBJECT",
    properties={
        "steps": types.Schema(
            type="ARRAY",
            items=types.Schema(
                type="OBJECT",
                properties={
                    "title": types.Schema(type="STRING"),
                    "done_when": types.Schema(type="STRING"),
                },
                required=["title", "done_when"],
            ),
        ),
        "completion_criteria": types.Schema(type="STRING"),
    },
    required=["steps", "completion_criteria"],
)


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
    status: str
    plan: list[dict[str, str]]
    completion_criteria: str
    completed_actions: list[dict[str, Any]]
    iterations: int
    max_iterations: int
    model_requests: int
    elapsed_seconds: float


class AgentExecutionError(RuntimeError):
    """Raised when the agent cannot complete the requested task."""


class MaxIterationsExceeded(AgentExecutionError):
    """Raised when the model keeps requesting tools past the configured limit."""


class MaxDurationExceeded(AgentExecutionError):
    """Raised when the active execution time limit is reached."""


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
    active_started_at: float
    active_elapsed_seconds: float = 0.0
    plan: list[dict[str, str]] = field(default_factory=list)
    completion_criteria: str = ""
    completed_actions: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"
    iterations: int = 0
    iteration_limit: int = 5
    duration_limit_seconds: float = 300.0
    model_requests: int = 0
    current_function_calls: list[Any] = field(default_factory=list)
    current_call_index: int = 0
    function_responses: list[types.Part] = field(default_factory=list)
    action_in_progress: dict[str, Any] | None = None


@asynccontextmanager
async def _stdio_file_server() -> AsyncIterator[ClientSession]:
    """Start the file server as a subprocess and yield an initialized MCP session."""
    # MCP stdio intentionally inherits only a small allowlist of environment
    # variables by default. Pass only the settings needed for cloud workspace
    # access so the child process uses the same Supabase bucket as the UI.
    server_env = _mcp_server_environment()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_servers.file_server"],
        cwd=PROJECT_ROOT,
        env=server_env,
        encoding="utf-8",
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


def _mcp_server_environment() -> dict[str, str]:
    """Return only Supabase settings required by the file-server subprocess."""
    return {
        name: value
        for name in MCP_SERVER_ENV_VARS
        if (value := os.getenv(name)) is not None
    }


class OpenAgent:
    """Run a Gemini tool-calling loop against the MCP file server."""

    def __init__(
        self,
        llm_client: Any | None = None,
        *,
        model: str | None = None,
        max_iterations: int = 5,
        max_duration_seconds: float = 300.0,
        benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
        session_factory: Callable[[], Any] | None = None,
        auto_approve: bool = False,
        checkpoint_callback: Callable[[dict[str, Any], AgentRunMetadata], None] | None = None,
    ):
        if max_iterations < 1:
            raise ValueError("max_iterations는 1 이상이어야 합니다.")
        if max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds는 0보다 커야 합니다.")

        self.llm_client = llm_client or LLMClient()
        self.model = model or self.llm_client.model
        self.max_iterations = max_iterations
        self.max_duration_seconds = max_duration_seconds
        self.benchmark_path = Path(benchmark_path)
        self.session_factory = session_factory or _stdio_file_server
        self.auto_approve = auto_approve
        self.checkpoint_callback = checkpoint_callback
        self.last_run_metadata: AgentRunMetadata | None = None
        self._pending_state: _AgentState | None = None
        self._recoverable_state: _AgentState | None = None
        self._current_state: _AgentState | None = None

    @property
    def current_status(self) -> str | None:
        state = self._pending_state or self._recoverable_state or self._current_state
        return state.status if state is not None else None

    @property
    def can_resume(self) -> bool:
        state = self._pending_state or self._recoverable_state
        return state is not None and not (
            state.action_in_progress and state.action_in_progress.get("mutating")
        )

    def export_run_state(self) -> dict[str, Any] | None:
        """Return a JSON-safe checkpoint for the current, pending, or paused run."""
        state = self._pending_state or self._recoverable_state or self._current_state
        if state is None:
            return None
        snapshot = {
            "version": 1,
            "prompt": state.prompt,
            "contents": [item.model_dump(mode="json", exclude_none=True) for item in state.contents],
            "plan": [dict(step) for step in state.plan],
            "completion_criteria": state.completion_criteria,
            "called_tools": list(state.called_tools),
            "completed_actions": [dict(action) for action in state.completed_actions],
            "iterations": state.iterations,
            "iteration_limit": state.iteration_limit,
            "duration_limit_seconds": state.duration_limit_seconds,
            "active_elapsed_seconds": self._elapsed_seconds(state),
            "model_requests": state.model_requests,
            "current_function_calls": [
                call.model_dump(mode="json", exclude_none=True)
                for call in state.current_function_calls
            ],
            "current_call_index": state.current_call_index,
            "function_responses": [
                part.model_dump(mode="json", exclude_none=True)
                for part in state.function_responses
            ],
            "action_in_progress": dict(state.action_in_progress)
            if state.action_in_progress
            else None,
            "status": state.status,
        }
        if len(json.dumps(snapshot, ensure_ascii=False, default=str)) > 2_000_000:
            return {
                "version": 1,
                "resumable": False,
                "status": state.status,
                "reason": "실행 문맥이 저장 한도(2 MB)를 초과했습니다.",
            }
        snapshot["resumable"] = True
        return snapshot

    def restore_run_state(self, snapshot: dict[str, Any]) -> None:
        """Restore a previously exported checkpoint before approving or resuming."""
        if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
            raise AgentExecutionError("저장된 작업 상태 형식이 현재 버전과 맞지 않습니다.")
        if snapshot.get("resumable") is False:
            raise AgentExecutionError(
                snapshot.get("reason") or "저장된 실행 문맥을 복원할 수 없습니다."
            )
        try:
            state = _AgentState(
                prompt=str(snapshot["prompt"]),
                contents=[types.Content.model_validate(item) for item in snapshot["contents"]],
                config=None,
                allowed_tool_names=set(),
                called_tools=list(snapshot.get("called_tools", [])),
                active_started_at=0.0,
                active_elapsed_seconds=float(snapshot.get("active_elapsed_seconds", 0)),
                plan=list(snapshot.get("plan", [])),
                completion_criteria=str(snapshot.get("completion_criteria", "")),
                completed_actions=list(snapshot.get("completed_actions", [])),
                status=str(snapshot.get("status", "interrupted")),
                iterations=int(snapshot.get("iterations", 0)),
                iteration_limit=int(snapshot.get("iteration_limit", self.max_iterations)),
                duration_limit_seconds=float(
                    snapshot.get("duration_limit_seconds", self.max_duration_seconds)
                ),
                model_requests=int(snapshot.get("model_requests", 0)),
                current_function_calls=[
                    types.FunctionCall.model_validate(item)
                    for item in snapshot.get("current_function_calls", [])
                ],
                current_call_index=int(snapshot.get("current_call_index", 0)),
                function_responses=[
                    types.Part.model_validate(item)
                    for item in snapshot.get("function_responses", [])
                ],
                action_in_progress=snapshot.get("action_in_progress"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AgentExecutionError("저장된 작업 상태를 읽을 수 없습니다.") from exc

        self._current_state = state
        self.last_run_metadata = None
        if state.status == "waiting_approval":
            self._pending_state = state
            self._recoverable_state = None
        else:
            self._pending_state = None
            self._recoverable_state = state

    async def run(
        self, prompt: str, *, history: list[dict] | None = None
    ) -> str | PendingApproval:
        """Answer a prompt or pause with PendingApproval before a file change."""
        if not prompt.strip():
            raise ValueError("prompt는 빈 값일 수 없습니다.")
        if self._pending_state is not None or self._recoverable_state is not None:
            raise AgentExecutionError("대기 또는 중단된 작업을 먼저 이어서 처리해 주세요.")

        state = _AgentState(
            prompt=prompt,
            contents=_build_gemini_contents(prompt, history),
            config=None,
            allowed_tool_names=set(),
            called_tools=[],
            active_started_at=time.perf_counter(),
            iteration_limit=self.max_iterations,
            duration_limit_seconds=self.max_duration_seconds,
        )
        self._current_state = state
        self._recoverable_state = None
        self._pending_state = None
        try:
            self._publish_checkpoint(state, status="running")
            async with self.session_factory() as session:
                tool_result = await self._await_with_budget(
                    state, session.list_tools()
                )
                declarations = [self._to_function_declaration(tool) for tool in tool_result.tools]
                state.allowed_tool_names = {tool.name for tool in tool_result.tools}
                if not declarations:
                    raise AgentExecutionError("MCP 파일 서버에서 사용할 도구를 찾지 못했습니다.")
                await self._create_plan(state)
                self._publish_checkpoint(state, status="running")
                state.config = self._build_tool_config(state, declarations)
                self._publish_checkpoint(state, status="running")
                result = await self._continue_react_loop(state, session)

            if isinstance(result, PendingApproval):
                self._pending_state = state
                state.status = "waiting_approval"
                self._pause_active_clock(state)
                self._publish_checkpoint(state, status="waiting_approval")
                return result

            self._finish_run(state, status="completed")
            self._pending_state = None
            self._recoverable_state = None
            self._current_state = None
            return result
        except asyncio.CancelledError:
            self._pending_state = None
            self._recoverable_state = None
            self._finish_run(state, status="cancelled")
            self._publish_checkpoint(state, status="cancelled")
            raise
        except Exception as exc:
            self._pending_state = None
            status = self._status_for_exception(exc)
            self._finish_run(state, status=status)
            self._recoverable_state = state
            self._current_state = state
            self._publish_checkpoint(state, status=status)
            raise

    async def _create_plan(self, state: _AgentState) -> None:
        """Ask Gemini for a short, verifiable plan before using MCP tools."""
        plan_limit = min(MAX_PLAN_STEPS, self.max_iterations)
        planner_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PLAN_SCHEMA,
            system_instruction=(
                "사용자 목표를 달성하는 데 필요한 짧은 실행 계획을 만드세요. "
                f"단계는 최대 {plan_limit}개이며, 각 단계에는 짧은 title과 "
                "검증 가능한 done_when을 포함하세요. 마지막에 전체 completion_criteria를 쓰세요. "
                "불필요한 조사나 목표와 무관한 작업을 계획하지 마세요."
            ),
        )
        response = await self._generate_content(
            state, state.contents, planner_config
        )
        raw_plan = self._get_text(response, None)
        try:
            parsed = json.loads(raw_plan)
        except (TypeError, json.JSONDecodeError):
            parsed = {}

        steps = parsed.get("steps") if isinstance(parsed, dict) else None
        if isinstance(steps, list):
            for item in steps[:plan_limit]:
                if not isinstance(item, dict):
                    continue
                title = item.get("title")
                done_when = item.get("done_when")
                if isinstance(title, str) and title.strip() and isinstance(done_when, str) and done_when.strip():
                    state.plan.append(
                        {"title": title.strip()[:200], "done_when": done_when.strip()[:500]}
                    )

        criteria = parsed.get("completion_criteria") if isinstance(parsed, dict) else None
        state.completion_criteria = (
            criteria.strip()[:1_000]
            if isinstance(criteria, str) and criteria.strip()
            else f"사용자 요청을 충족하고 각 단계의 완료 기준을 확인합니다: {state.prompt[:300]}"
        )
        if not state.plan:
            state.plan = [
                {
                    "title": "사용자 목표 수행",
                    "done_when": "요청한 결과를 확인하고 완료 여부를 사용자에게 정확히 알립니다.",
                }
            ]

    def _build_tool_config(
        self, state: _AgentState, declarations: list[types.FunctionDeclaration]
    ) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            system_instruction="""당신은 사용자의 목표를 달성하는 단계별 업무 에이전트입니다.
아래의 작업 계획과 완료 조건을 따르세요. MCP 도구를 한 번 실행할 때마다 실제 도구 결과를
확인한 뒤 다음 단계를 선택하세요. 오류 결과는 성공으로 간주하지 말고, 가능한 경우 안전하게
수정·재시도하거나 무엇이 막혔는지 설명하세요. 완료 조건을 확인하기 전에는 완료했다고 말하지
마세요. 숨겨진 추론은 출력하지 말고, 필요할 때 짧은 진행 요약만 사용자에게 보여주세요.

작업 목표:
{goal}

작업 계획:
{plan}

완료 조건:
{criteria}""".format(
                goal=state.prompt,
                plan="\n".join(
                    f"{index}. {step['title']} — 완료 기준: {step['done_when']}"
                    for index, step in enumerate(state.plan, start=1)
                ),
                criteria=state.completion_criteria,
            ),
        )

    async def _generate_content(
        self,
        state: _AgentState,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
    ) -> Any:
        """Call Gemini with the remaining time budget when async SDK is available."""
        remaining = self._remaining_seconds(state)
        state.model_requests += 1
        contents_snapshot = list(contents)
        client = self.llm_client.client
        async_models = getattr(getattr(client, "aio", None), "models", None)
        async_generate = getattr(async_models, "generate_content", None)
        if async_generate is not None:
            response = await self._await_with_budget(
                state,
                async_generate(model=self.model, contents=contents_snapshot, config=config),
            )
        else:
            # Synchronous fake clients remain convenient for unit tests. The
            # real google-genai client uses its async API above.
            response = client.models.generate_content(
                model=self.model, contents=contents_snapshot, config=config
            )
            self._ensure_time_remaining(state)
        return response

    def _elapsed_seconds(self, state: _AgentState) -> float:
        elapsed = state.active_elapsed_seconds
        if state.active_started_at:
            elapsed += time.perf_counter() - state.active_started_at
        return elapsed

    def _remaining_seconds(self, state: _AgentState) -> float:
        remaining = state.duration_limit_seconds - self._elapsed_seconds(state)
        if remaining <= 0:
            raise MaxDurationExceeded(
                f"작업 시간 제한({state.duration_limit_seconds:g}초)에 도달했습니다."
            )
        return remaining

    def _ensure_time_remaining(self, state: _AgentState) -> None:
        self._remaining_seconds(state)

    async def _await_with_budget(self, state: _AgentState, awaitable: Any) -> Any:
        try:
            timeout = self._remaining_seconds(state)
        except Exception:
            close = getattr(awaitable, "close", None)
            if close is not None:
                close()
            raise
        try:
            return await asyncio.wait_for(awaitable, timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise MaxDurationExceeded(
                f"작업 시간 제한({state.duration_limit_seconds:g}초)에 도달했습니다."
            ) from exc

    @staticmethod
    def _status_for_exception(exc: Exception) -> str:
        if isinstance(exc, MaxIterationsExceeded):
            return "max_iterations"
        if isinstance(exc, MaxDurationExceeded):
            return "time_limit"
        return "failed"

    def _pause_active_clock(self, state: _AgentState) -> None:
        if state.active_started_at:
            state.active_elapsed_seconds += time.perf_counter() - state.active_started_at
            state.active_started_at = 0.0

    def _resume_active_clock(self, state: _AgentState) -> None:
        if not state.active_started_at:
            state.active_started_at = time.perf_counter()

    def _publish_checkpoint(self, state: _AgentState, *, status: str) -> None:
        state.status = status
        self._set_last_run_metadata(state, status=status)
        if self.checkpoint_callback is None:
            return
        snapshot = self.export_run_state()
        try:
            self.checkpoint_callback(snapshot or {}, self.last_run_metadata)
        except Exception:
            logger.exception("에이전트 진행 상태 저장에 실패했습니다.")

    async def resume(self) -> str | PendingApproval:
        """Continue safely from a saved iteration/time/error checkpoint."""
        state = self._recoverable_state
        if state is None:
            raise AgentExecutionError("이어서 실행할 수 있는 작업 상태가 없습니다.")
        if state.action_in_progress and state.action_in_progress.get("mutating"):
            raise AgentExecutionError(
                "파일 변경 도구의 실행 결과가 불확실합니다. workspace 파일을 먼저 확인한 뒤 새 요청으로 이어가세요."
            )

        previous_status = state.status
        if previous_status == "max_iterations":
            state.iteration_limit += self.max_iterations
        elif previous_status == "time_limit":
            state.duration_limit_seconds += self.max_duration_seconds
        else:
            state.iteration_limit += self.max_iterations
            state.duration_limit_seconds += self.max_duration_seconds

        if state.action_in_progress:
            # Read-only calls are safe to retry after an interrupted response.
            state.action_in_progress = None
        self._recoverable_state = None
        self._current_state = state
        self._resume_active_clock(state)
        try:
            async with self.session_factory() as session:
                available_tools = await self._await_with_budget(state, session.list_tools())
                declarations = [
                    self._to_function_declaration(tool)
                    for tool in available_tools.tools
                ]
                if not declarations:
                    raise AgentExecutionError("MCP 파일 서버에서 사용할 도구를 찾지 못했습니다.")
                state.allowed_tool_names = {tool.name for tool in available_tools.tools}
                if not state.plan:
                    await self._create_plan(state)
                state.config = self._build_tool_config(state, declarations)
                self._publish_checkpoint(state, status="running")

                if state.current_function_calls:
                    pending = await self._process_current_function_calls(state, session)
                    if isinstance(pending, PendingApproval):
                        self._pending_state = state
                        self._publish_checkpoint(state, status="waiting_approval")
                        return pending

                result = await self._continue_react_loop(state, session)
                if isinstance(result, PendingApproval):
                    self._pending_state = state
                    self._publish_checkpoint(state, status="waiting_approval")
                    return result

            self._finish_run(state, status="completed")
            self._pending_state = None
            self._recoverable_state = None
            self._current_state = None
            return result
        except asyncio.CancelledError:
            self._finish_run(state, status="cancelled")
            self._recoverable_state = None
            self._publish_checkpoint(state, status="cancelled")
            raise
        except Exception as exc:
            status = self._status_for_exception(exc)
            self._finish_run(state, status=status)
            self._recoverable_state = state
            self._publish_checkpoint(state, status=status)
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
        self._recoverable_state = None
        self._current_state = state
        state.status = "running"
        self._resume_active_clock(state)
        try:
            async with self.session_factory() as session:
                available_tools = await self._await_with_budget(
                    state, session.list_tools()
                )
                available_names = {tool.name for tool in available_tools.tools}
                if tool_name not in available_names:
                    raise AgentExecutionError(f"MCP 서버에서 도구를 찾지 못했습니다: {tool_name}")
                declarations = [
                    self._to_function_declaration(tool)
                    for tool in available_tools.tools
                ]
                state.allowed_tool_names = available_names
                state.config = self._build_tool_config(state, declarations)

                if approved:
                    logger.info("사용자가 MCP 도구 실행을 승인함: %s", tool_name)
                    await self._call_tool(state, session, tool_name, arguments)
                else:
                    logger.info("사용자가 MCP 도구 실행을 거절함: %s", tool_name)
                    payload = {
                        "approved": False,
                        "message": "사용자가 실행을 거절했습니다. 도구는 실행되지 않았습니다.",
                    }
                    self._record_action(state, tool_name, payload, status="rejected")
                    state.function_responses.append(
                        self._function_response_part(tool_name, payload)
                    )
                    state.current_call_index += 1
                    self._publish_checkpoint(state, status="running")
                pending = await self._process_current_function_calls(state, session)
                if isinstance(pending, PendingApproval):
                    self._pending_state = state
                    self._publish_checkpoint(state, status="waiting_approval")
                    return pending

                result = await self._continue_react_loop(state, session)
                if isinstance(result, PendingApproval):
                    self._pending_state = state
                    self._publish_checkpoint(state, status="waiting_approval")
                    return result

            self._finish_run(state, status="completed")
            self._pending_state = None
            self._recoverable_state = None
            self._current_state = None
            return result
        except Exception as exc:
            status = self._status_for_exception(exc)
            self._pending_state = None
            self._finish_run(state, status=status)
            self._recoverable_state = state
            self._publish_checkpoint(state, status=status)
            raise
        except asyncio.CancelledError:
            self._pending_state = None
            self._finish_run(state, status="cancelled")
            self._recoverable_state = None
            self._publish_checkpoint(state, status="cancelled")
            raise

    async def _continue_react_loop(
        self, state: _AgentState, session: ClientSession
    ) -> str | PendingApproval:
        while state.iterations < state.iteration_limit:
            response = await self._generate_content(state, state.contents, state.config)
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
            self._publish_checkpoint(state, status="running")

            pending = await self._process_current_function_calls(state, session)
            if isinstance(pending, PendingApproval):
                return pending

        raise MaxIterationsExceeded(
            f"도구 실행이 최대 반복 횟수({state.iteration_limit})에 도달했습니다."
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
                state.status = "waiting_approval"
                self._pause_active_clock(state)
                return PendingApproval(
                    tool_name=name,
                    arguments=arguments,
                    conversation_state=state,
                )

            logger.info("MCP 도구 실행: %s", name)
            await self._call_tool(state, session, name, arguments)

        if state.function_responses:
            state.contents.append(types.Content(role="user", parts=state.function_responses))
        state.current_function_calls = []
        state.current_call_index = 0
        state.function_responses = []
        self._publish_checkpoint(state, status="running")
        return None

    async def _call_tool(
        self,
        state: _AgentState,
        session: ClientSession,
        name: str,
        arguments: dict[str, Any],
    ) -> None:
        state.action_in_progress = {
            "tool_name": name,
            "arguments": arguments,
            "mutating": name in MUTATING_TOOLS,
        }
        state.called_tools.append(name)
        self._publish_checkpoint(state, status="running")
        try:
            result = await self._await_with_budget(
                state, session.call_tool(name, arguments=arguments)
            )
        except Exception as exc:
            self._record_action(state, name, {"is_error": True}, status="failed")
            logger.warning("MCP 도구 실행에 실패함 (%s): %s", name, type(exc).__name__)
            raise
        payload = self._serialize_tool_result(result)
        self._record_action(state, name, payload)
        state.function_responses.append(self._function_response_part(name, payload))
        state.current_call_index += 1
        state.action_in_progress = None
        self._publish_checkpoint(state, status="running")

    def _record_action(
        self,
        state: _AgentState,
        name: str,
        payload: Any,
        *,
        status: str | None = None,
    ) -> None:
        if status is None:
            status = (
                "error"
                if isinstance(payload, dict) and payload.get("is_error")
                else "completed"
            )
        state.completed_actions.append(
            {
                "iteration": state.iterations,
                "tool_name": name,
                "status": status,
                "result_summary": self._summarize_result(payload),
            }
        )

    @staticmethod
    def _summarize_result(payload: Any) -> str:
        if isinstance(payload, dict) and payload.get("is_error"):
            return "도구가 오류 결과를 반환했습니다."
        try:
            serialized = json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            serialized = str(payload)
        return f"결과를 확인해 다음 단계에 전달했습니다. (응답 {len(serialized)}자)"

    @staticmethod
    def _function_response_part(name: str, payload: Any) -> types.Part:
        return types.Part(
            function_response=types.FunctionResponse(
                name=name,
                response={"result": payload},
            )
        )

    def _set_last_run_metadata(self, state: _AgentState, *, status: str) -> None:
        self.last_run_metadata = AgentRunMetadata(
            model=self.model,
            called_tools=list(state.called_tools),
            success=status == "completed",
            latency_ms=round(self._elapsed_seconds(state) * 1000),
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=status,
            plan=[dict(step) for step in state.plan],
            completion_criteria=state.completion_criteria,
            completed_actions=[dict(action) for action in state.completed_actions],
            iterations=state.iterations,
            max_iterations=state.iteration_limit,
            model_requests=state.model_requests,
            elapsed_seconds=round(self._elapsed_seconds(state), 3),
        )

    def _finish_run(self, state: _AgentState, *, status: str) -> None:
        self._pause_active_clock(state)
        state.status = status
        success = status == "completed"
        latency_ms = round(self._elapsed_seconds(state) * 1000)
        timestamp = datetime.now(timezone.utc).isoformat()
        self.last_run_metadata = AgentRunMetadata(
            model=self.model,
            called_tools=list(state.called_tools),
            success=success,
            latency_ms=latency_ms,
            timestamp=timestamp,
            status=status,
            plan=[dict(step) for step in state.plan],
            completion_criteria=state.completion_criteria,
            completed_actions=[dict(action) for action in state.completed_actions],
            iterations=state.iterations,
            max_iterations=state.iteration_limit,
            model_requests=state.model_requests,
            elapsed_seconds=round(self._elapsed_seconds(state), 3),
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
