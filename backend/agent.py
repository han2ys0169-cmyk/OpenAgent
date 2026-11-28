"""Gemini agent orchestration for the local MCP file server."""

import asyncio
from contextlib import asynccontextmanager
import csv
from dataclasses import dataclass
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


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "evaluation" / "benchmark_logs.csv"
CSV_COLUMNS = ["timestamp", "prompt", "model", "called_tools", "success", "latency_ms"]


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
    ):
        if max_iterations < 1:
            raise ValueError("max_iterations는 1 이상이어야 합니다.")

        self.llm_client = llm_client or LLMClient()
        self.model = model or self.llm_client.model
        self.max_iterations = max_iterations
        self.benchmark_path = Path(benchmark_path)
        self.session_factory = session_factory or _stdio_file_server
        self.last_run_metadata: AgentRunMetadata | None = None

    async def run(self, prompt: str) -> str:
        """Answer a user prompt, calling MCP tools as requested by Gemini."""
        if not prompt.strip():
            raise ValueError("prompt는 빈 값일 수 없습니다.")

        started_at = time.perf_counter()
        called_tools: list[str] = []
        success = False
        try:
            result = await self._run_with_tools(prompt, called_tools)
            success = True
            return result
        finally:
            latency_ms = round((time.perf_counter() - started_at) * 1000)
            timestamp = datetime.now(timezone.utc).isoformat()
            self.last_run_metadata = AgentRunMetadata(
                model=self.model,
                called_tools=list(called_tools),
                success=success,
                latency_ms=latency_ms,
                timestamp=timestamp,
            )
            self._append_benchmark_log(
                prompt=prompt,
                called_tools=called_tools,
                success=success,
                latency_ms=latency_ms,
                timestamp=timestamp,
            )

    async def _run_with_tools(self, prompt: str, called_tools: list[str]) -> str:
        async with self.session_factory() as session:
            tool_result = await session.list_tools()
            declarations = [self._to_function_declaration(tool) for tool in tool_result.tools]
            allowed_tool_names = {tool.name for tool in tool_result.tools}
            if not declarations:
                raise AgentExecutionError("MCP 파일 서버에서 사용할 도구를 찾지 못했습니다.")

            contents: list[types.Content] = [
                types.Content(role="user", parts=[types.Part(text=prompt)])
            ]
            config = types.GenerateContentConfig(
                tools=[types.Tool(function_declarations=declarations)],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )

            for _ in range(self.max_iterations):
                response = self.llm_client.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                model_content, function_calls = self._get_model_content(response)
                if not function_calls:
                    answer = self._get_text(response, model_content)
                    if not answer.strip():
                        raise AgentExecutionError("Gemini가 텍스트 답변을 반환하지 않았습니다.")
                    return answer

                if model_content is not None:
                    contents.append(model_content)

                function_responses: list[types.Part] = []
                for function_call in function_calls:
                    name = function_call.name
                    if not name or name not in allowed_tool_names:
                        raise AgentExecutionError(f"MCP 서버에 없는 도구를 요청했습니다: {name}")

                    arguments = dict(function_call.args or {})
                    called_tools.append(name)
                    logger.info("MCP 도구 실행: %s", name)
                    tool_output = await session.call_tool(name, arguments=arguments)
                    function_responses.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                name=name,
                                response={"result": self._serialize_tool_result(tool_output)},
                            )
                        )
                    )

                contents.append(types.Content(role="user", parts=function_responses))

            raise MaxIterationsExceeded(
                f"도구 실행이 최대 반복 횟수({self.max_iterations})에 도달했습니다."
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


async def run_agent(prompt: str, **agent_options: Any) -> str:
    """Convenience function for running a single OpenAgent request."""
    return await OpenAgent(**agent_options).run(prompt)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OpenAgent Gemini + MCP file server")
    parser.add_argument("prompt", help="사용자 요청 문장")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(asyncio.run(run_agent(args.prompt)))
