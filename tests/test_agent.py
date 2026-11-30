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

from backend.agent import (
    AgentExecutionError,
    CSV_COLUMNS,
    MAX_HISTORY_CHARS,
    MAX_HISTORY_MESSAGE_CHARS,
    MAX_HISTORY_TURNS,
    MaxDurationExceeded,
    MaxIterationsExceeded,
    OpenAgent,
    PendingApproval,
    _build_gemini_contents,
    _mcp_server_environment,
)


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
        if kwargs["config"].response_mime_type == "application/json":
            plan = {
                "steps": [
                    {
                        "title": "요청 결과 확인",
                        "done_when": "요청한 작업 결과를 확인합니다.",
                    }
                ],
                "completion_criteria": "요청한 결과를 사용자에게 설명합니다.",
            }
            return text_response(json.dumps(plan, ensure_ascii=False))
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

    def test_mcp_subprocess_receives_only_supabase_workspace_settings(self):
        environment = {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SECRET_KEY": "test-secret",
            "SUPABASE_STORAGE_BUCKET": "test-workspace",
            "GEMINI_API_KEY": "must-not-be-forwarded",
            "APP_PASSWORD": "must-not-be-forwarded",
        }
        with patch.dict("os.environ", environment, clear=True):
            self.assertEqual(
                _mcp_server_environment(),
                {
                    "SUPABASE_URL": "https://example.supabase.co",
                    "SUPABASE_SECRET_KEY": "test-secret",
                    "SUPABASE_STORAGE_BUCKET": "test-workspace",
                },
            )

    def make_agent(
        self, responses, max_iterations=5, auto_approve=False, max_duration_seconds=300.0
    ):
        models = FakeModels(responses)
        llm = SimpleNamespace(
            client=SimpleNamespace(models=models),
            model="fake-gemini-model",
        )
        agent = OpenAgent(
            llm_client=llm,
            max_iterations=max_iterations,
            max_duration_seconds=max_duration_seconds,
            benchmark_path=self.log_path,
            session_factory=self.session_factory,
            auto_approve=auto_approve,
        )
        return agent, models

    def test_tool_call_loop_and_benchmark_log(self):
        agent, models = self.make_agent(
            [function_call_response("list_files"), text_response("파일은 notes.txt입니다.")]
        )

        answer = run_async(
            agent.run(
                "파일 목록을 보여줘",
                history=[
                    {"role": "user", "content": "workspace는 뭐야?"},
                    {"role": "assistant", "content": "작업 파일을 두는 곳입니다."},
                ],
            )
        )

        self.assertEqual(answer, "파일은 notes.txt입니다.")
        self.assertEqual(self.session.called_tools, [("list_files", {})])
        self.assertEqual(agent.last_run_metadata.called_tools, ["list_files"])
        self.assertEqual(agent.last_run_metadata.model, "fake-gemini-model")
        self.assertTrue(agent.last_run_metadata.success)
        self.assertGreaterEqual(agent.last_run_metadata.latency_ms, 0)
        declarations = models.calls[1]["config"].tools[0].function_declarations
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
        self.assertEqual(len(models.calls), 3)
        self.assertEqual(len(models.calls[2]["contents"]), 5)
        self.assertEqual(
            [item.role for item in models.calls[2]["contents"]],
            ["user", "model", "user", "model", "user"],
        )
        self.assertIn("notes.txt", str(models.calls[2]["contents"][-1].parts[0].function_response))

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
        self.assertEqual(agent.last_run_metadata.status, "completed")
        self.assertEqual(agent.last_run_metadata.model_requests, 3)
        self.assertEqual(agent.last_run_metadata.plan[0]["title"], "요청 결과 확인")
        self.assertEqual(
            agent.last_run_metadata.completion_criteria,
            "요청한 결과를 사용자에게 설명합니다.",
        )
        self.assertEqual(agent.last_run_metadata.completed_actions[0]["status"], "completed")

    def test_tool_error_result_is_passed_back_to_gemini(self):
        agent, models = self.make_agent(
            [
                function_call_response("read_file", {"file_path": "missing.txt"}),
                text_response("파일이 없어 요청을 완료하지 못했습니다."),
            ]
        )

        async def return_tool_error(name, arguments):
            self.session.called_tools.append((name, arguments))
            return SimpleNamespace(
                content=[SimpleNamespace(text="파일을 찾지 못했습니다.")],
                structuredContent=None,
                isError=True,
            )

        self.session.call_tool = return_tool_error

        answer = run_async(agent.run("없는 파일을 확인해 줘"))

        self.assertIn("완료하지 못했습니다", answer)
        response_part = models.calls[2]["contents"][-1].parts[0].function_response
        self.assertTrue(response_part.response["result"]["is_error"])
        self.assertEqual(agent.last_run_metadata.completed_actions[0]["status"], "error")

    def test_run_sends_recent_completed_history_before_current_prompt(self):
        agent, models = self.make_agent([text_response("회의록 요약입니다.")])
        history = [
            {"role": "user", "content": "회의록을 읽어줘"},
            {"role": "assistant", "content": "회의록에는 다음 주 일정이 있습니다."},
            {
                "role": "user",
                "content": "진행 중인 요청",
            },
            {
                "role": "assistant",
                "content": "승인을 기다립니다.",
                "pending_action": {"status": "pending", "tool_name": "write_file"},
            },
        ]

        self.assertEqual(
            run_async(agent.run("그 일정만 다시 알려줘", history=history)),
            "회의록 요약입니다.",
        )

        contents = models.calls[0]["contents"]
        self.assertEqual([item.role for item in contents], ["user", "model", "user"])
        texts = [item.parts[0].text for item in contents]
        self.assertEqual(
            texts,
            ["회의록을 읽어줘", "회의록에는 다음 주 일정이 있습니다.", "그 일정만 다시 알려줘"],
        )

    def test_history_window_keeps_only_six_latest_complete_turns(self):
        history = []
        for index in range(MAX_HISTORY_TURNS + 2):
            history.extend(
                [
                    {"role": "user", "content": f"질문-{index}"},
                    {"role": "assistant", "content": f"답변-{index}"},
                ]
            )

        contents = _build_gemini_contents("현재 질문", history)

        self.assertEqual(len(contents), MAX_HISTORY_TURNS * 2 + 1)
        self.assertEqual(contents[0].parts[0].text, "질문-2")
        self.assertEqual(contents[-2].parts[0].text, "답변-7")
        self.assertEqual(contents[-1].parts[0].text, "현재 질문")

    def test_history_character_budget_and_long_messages_are_bounded(self):
        history = []
        for index in range(4):
            history.extend(
                [
                    {"role": "user", "content": f"질문-{index}" + "가" * 6000},
                    {"role": "assistant", "content": f"답변-{index}" + "나" * 6000},
                ]
            )

        contents = _build_gemini_contents("현재 질문", history)
        history_contents = contents[:-1]
        total_chars = sum(
            len(part.text or "") for item in history_contents for part in item.parts
        )

        self.assertLessEqual(total_chars, MAX_HISTORY_CHARS)
        self.assertTrue(any("생략됨" in part.text for item in history_contents for part in item.parts))
        self.assertEqual(contents[-1].parts[0].text, "현재 질문")

    def test_max_iterations_stops_tool_loop_and_logs_failure(self):
        agent, models = self.make_agent(
            [function_call_response("read_file", {"file_path": "notes.txt"}) for _ in range(5)]
        )

        with self.assertRaises(MaxIterationsExceeded):
            run_async(agent.run("계속 파일을 읽어줘"))

        self.assertEqual(len(models.calls), 6)
        self.assertEqual(len(self.session.called_tools), 5)
        self.assertEqual(agent.last_run_metadata.status, "max_iterations")
        with self.log_path.open(encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["success"], "False")
        self.assertEqual(len(json.loads(rows[0]["called_tools"])), 5)

    def test_max_iteration_checkpoint_can_be_restored_and_resumed(self):
        agent, models = self.make_agent(
            [
                *[
                    function_call_response("read_file", {"file_path": "notes.txt"})
                    for _ in range(5)
                ],
                text_response("저장된 작업을 이어서 완료했습니다."),
            ]
        )
        with self.assertRaises(MaxIterationsExceeded):
            run_async(agent.run("파일을 반복해서 확인해 줘"))

        snapshot = agent.export_run_state()
        restored_agent = OpenAgent(
            llm_client=agent.llm_client,
            benchmark_path=self.log_path,
            session_factory=self.session_factory,
        )
        restored_agent.restore_run_state(snapshot)
        self.assertTrue(restored_agent.can_resume)

        answer = run_async(restored_agent.resume())

        self.assertEqual(answer, "저장된 작업을 이어서 완료했습니다.")
        self.assertEqual(restored_agent.last_run_metadata.status, "completed")
        self.assertEqual(len(models.calls), 7)  # plan, five steps, resumed answer

    def test_uncertain_file_mutation_checkpoint_is_not_resumed(self):
        agent, _ = self.make_agent([text_response("계획")])
        snapshot = {
            "version": 1,
            "prompt": "파일을 작성해 줘",
            "contents": [
                item.model_dump(mode="json", exclude_none=True)
                for item in [types.Content(role="user", parts=[types.Part(text="파일을 작성해 줘")])]
            ],
            "status": "failed",
            "action_in_progress": {
                "tool_name": "write_file",
                "arguments": {"file_path": "draft.txt", "content": "내용"},
                "mutating": True,
            },
        }
        agent.restore_run_state(snapshot)

        self.assertFalse(agent.can_resume)
        with self.assertRaisesRegex(AgentExecutionError, "실행 결과가 불확실"):
            run_async(agent.resume())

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
        self.assertEqual(len(models.calls), 2)
        self.assertEqual(agent.last_run_metadata.status, "waiting_approval")

        snapshot = agent.export_run_state()
        restored_agent = OpenAgent(
            llm_client=agent.llm_client,
            benchmark_path=self.log_path,
            session_factory=self.session_factory,
        )
        restored_agent.restore_run_state(snapshot)
        self.assertTrue(restored_agent.can_resume)

        answer = run_async(restored_agent.resume_with_approval(approved=True))

        self.assertEqual(answer, "draft.txt 파일을 만들었습니다.")
        self.assertEqual(
            self.session.called_tools,
            [("write_file", {"file_path": "draft.txt", "content": "승인 후 작성"})],
        )
        self.assertEqual(restored_agent.last_run_metadata.called_tools, ["write_file"])
        self.assertTrue(restored_agent.last_run_metadata.success)
        self.assertEqual(len(models.calls), 3)
        self.assertEqual(restored_agent.last_run_metadata.status, "completed")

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
        response_part = models.calls[2]["contents"][-1].parts[0].function_response
        self.assertFalse(response_part.response["result"]["approved"])
        self.assertEqual(agent.last_run_metadata.called_tools, [])
        self.assertTrue(agent.last_run_metadata.success)

    def test_time_limit_is_reported_separately(self):
        agent, _ = self.make_agent(
            [text_response("계획")], max_duration_seconds=0.000001
        )

        with self.assertRaises(MaxDurationExceeded):
            run_async(agent.run("작업을 수행해 줘"))

        self.assertEqual(agent.last_run_metadata.status, "time_limit")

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
