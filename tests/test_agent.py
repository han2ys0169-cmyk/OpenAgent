"""Mock-based tests for the Gemini and MCP agent loop."""

import asyncio
import csv
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from backend.agent import CSV_COLUMNS, MaxIterationsExceeded, OpenAgent, PendingApproval


def run_async(coroutine):
    """Run coroutines with a selector loop to keep mocked Windows tests lightweight."""
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        return runner.run(coroutine)


def function_call_response(name, args=None):
    content = types.Content(
        role="model",
        parts=[types.Part(function_call=types.FunctionCall(name=name, args=args or {}))],
    )
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)


def text_response(text):
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=text)


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeSession:
    def __init__(self):
        self.called_tools = []

    async def list_tools(self):
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="list_files",
                    description="List workspace files",
                    inputSchema={"type": "object", "properties": {}},
                ),
                SimpleNamespace(
                    name="read_file",
                    description="Read a workspace file",
                    inputSchema={
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"],
                    },
                ),
                SimpleNamespace(
                    name="search_files",
                    description="Search workspace files",
                    inputSchema={
                        "type": "object",
                        "properties": {"keyword": {"type": "string"}},
                        "required": ["keyword"],
                    },
                ),
                SimpleNamespace(
                    name="write_file",
                    description="Create or replace a workspace file",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["file_path", "content"],
                    },
                ),
                SimpleNamespace(
                    name="edit_file",
                    description="Replace text in a workspace file",
                    inputSchema={"type": "object", "properties": {}},
                ),
                SimpleNamespace(
                    name="delete_file",
                    description="Delete a workspace file",
                    inputSchema={
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"],
                    },
                ),
            ]
        )

    async def call_tool(self, name, arguments):
        self.called_tools.append((name, arguments))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="notes.txt")],
            structuredContent=None,
            isError=False,
        )


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "evaluation" / "benchmark_logs.csv"
        self.session = FakeSession()

        @asynccontextmanager
        async def fake_session_factory():
            yield self.session

        self.session_factory = fake_session_factory

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_agent(self, responses, max_iterations=5, auto_approve=False):
        models = FakeModels(responses)
        llm = SimpleNamespace(
            client=SimpleNamespace(models=models),
            model="fake-gemini-model",
        )
        agent = OpenAgent(
            llm_client=llm,
            max_iterations=max_iterations,
            benchmark_path=self.log_path,
            session_factory=self.session_factory,
            auto_approve=auto_approve,
        )
        return agent, models

    def test_tool_call_loop_and_benchmark_log(self):
        agent, models = self.make_agent(
            [function_call_response("list_files"), text_response("파일은 notes.txt입니다.")]
        )

        answer = run_async(agent.run("파일 목록을 보여줘"))

        self.assertEqual(answer, "파일은 notes.txt입니다.")
        self.assertEqual(self.session.called_tools, [("list_files", {})])
        self.assertEqual(agent.last_run_metadata.called_tools, ["list_files"])
        self.assertEqual(agent.last_run_metadata.model, "fake-gemini-model")
        self.assertTrue(agent.last_run_metadata.success)
        self.assertGreaterEqual(agent.last_run_metadata.latency_ms, 0)
        declarations = models.calls[0]["config"].tools[0].function_declarations
        self.assertEqual(
            [declaration.name for declaration in declarations],
            [
                "list_files",
                "read_file",
                "search_files",
                "write_file",
                "edit_file",
                "delete_file",
            ],
        )
        self.assertEqual(len(models.calls), 2)
        self.assertEqual(len(models.calls[1]["contents"]), 3)

        with self.log_path.open(encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            rows = list(reader)
            self.assertEqual(reader.fieldnames, CSV_COLUMNS)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["prompt"], "파일 목록을 보여줘")
        self.assertEqual(rows[0]["model"], "fake-gemini-model")
        self.assertEqual(json.loads(rows[0]["called_tools"]), ["list_files"])
        self.assertEqual(rows[0]["success"], "True")
        self.assertGreaterEqual(int(rows[0]["latency_ms"]), 0)

    def test_max_iterations_stops_tool_loop_and_logs_failure(self):
        agent, models = self.make_agent(
            [function_call_response("read_file", {"file_path": "notes.txt"}) for _ in range(5)]
        )

        with self.assertRaises(MaxIterationsExceeded):
            run_async(agent.run("계속 파일을 읽어줘"))

        self.assertEqual(len(models.calls), 5)
        self.assertEqual(len(self.session.called_tools), 5)
        with self.log_path.open(encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["success"], "False")
        self.assertEqual(len(json.loads(rows[0]["called_tools"])), 5)

    def test_benchmark_log_appends_each_run(self):
        agent, _ = self.make_agent([text_response("완료"), text_response("다시 완료")])

        self.assertEqual(run_async(agent.run("첫 요청")), "완료")
        self.assertEqual(run_async(agent.run("두 번째 요청")), "다시 완료")

        with self.log_path.open(encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual([row["prompt"] for row in rows], ["첫 요청", "두 번째 요청"])

    def test_benchmark_log_uses_supabase_when_configured(self):
        store = SimpleNamespace()
        store.append_benchmark_log = lambda log: setattr(store, "saved_log", log)
        agent, _ = self.make_agent([text_response("완료")])

        with patch("backend.agent.get_supabase_store", return_value=store):
            agent._append_benchmark_log(
                prompt="클라우드 로그 테스트",
                called_tools=["list_files"],
                success=True,
                latency_ms=321,
                timestamp="2026-11-29T00:00:00+00:00",
            )

        self.assertEqual(store.saved_log["prompt"], "클라우드 로그 테스트")
        self.assertEqual(store.saved_log["called_tools"], ["list_files"])
        self.assertFalse(self.log_path.exists())

    def test_write_tool_pauses_until_approval_then_resumes(self):
        agent, models = self.make_agent(
            [
                function_call_response(
                    "write_file", {"file_path": "draft.txt", "content": "승인 후 작성"}
                ),
                text_response("draft.txt 파일을 만들었습니다."),
            ]
        )

        pending = run_async(agent.run("초안 파일을 저장해 줘"))

        self.assertIsInstance(pending, PendingApproval)
        self.assertEqual(pending.tool_name, "write_file")
        self.assertEqual(pending.arguments["file_path"], "draft.txt")
        self.assertIsNotNone(pending.conversation_state)
        self.assertEqual(self.session.called_tools, [])
        self.assertEqual(len(models.calls), 1)

        answer = run_async(agent.resume_with_approval(approved=True))

        self.assertEqual(answer, "draft.txt 파일을 만들었습니다.")
        self.assertEqual(
            self.session.called_tools,
            [("write_file", {"file_path": "draft.txt", "content": "승인 후 작성"})],
        )
        self.assertEqual(agent.last_run_metadata.called_tools, ["write_file"])
        self.assertTrue(agent.last_run_metadata.success)
        self.assertEqual(len(models.calls), 2)

    def test_rejected_write_is_reported_to_model_without_tool_execution(self):
        agent, models = self.make_agent(
            [
                function_call_response(
                    "write_file", {"file_path": "draft.txt", "content": "거부될 내용"}
                ),
                text_response("요청하신 파일 변경을 취소했습니다."),
            ]
        )

        pending = run_async(agent.run("파일을 작성해 줘"))
        self.assertIsInstance(pending, PendingApproval)

        answer = run_async(agent.resume_with_approval(approved=False))

        self.assertEqual(answer, "요청하신 파일 변경을 취소했습니다.")
        self.assertEqual(self.session.called_tools, [])
        response_part = models.calls[1]["contents"][-1].parts[0].function_response
        self.assertFalse(response_part.response["result"]["approved"])
        self.assertEqual(agent.last_run_metadata.called_tools, [])
        self.assertTrue(agent.last_run_metadata.success)

    def test_auto_approve_executes_write_tool_without_pausing(self):
        agent, _ = self.make_agent(
            [
                function_call_response(
                    "write_file", {"file_path": "draft.txt", "content": "자동 승인"}
                ),
                text_response("파일을 작성했습니다."),
            ],
            auto_approve=True,
        )

        answer = run_async(agent.run("파일을 작성해 줘"))

        self.assertEqual(answer, "파일을 작성했습니다.")
        self.assertEqual(len(self.session.called_tools), 1)


if __name__ == "__main__":
    unittest.main()
