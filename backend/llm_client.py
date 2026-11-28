
import logging
from typing import Any

from google import genai
from google.genai import types

from backend.config import Settings


logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """Raised when a language model request fails or returns no text."""


class LLMClient:
    def __init__(self, settings: Settings | None = None, client: Any | None = None):
        self.settings = settings or Settings.from_env()
        self.model = self.settings.gemini_model
        self.client = (
            client
            if client is not None
            else genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=30000),
            )
        )
        logger.info("Gemini 클라이언트 초기화 완료 (model=%s)", self.model)

    def generate(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("prompt는 빈 값일 수 없습니다.")

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            text = response.text
            if not isinstance(text, str) or not text.strip():
                raise LLMClientError("Gemini API가 비어 있는 응답을 반환했습니다.")
            return text
        except LLMClientError:
            raise
        except Exception as exc:
            logger.exception("Gemini API 요청에 실패했습니다.")
            raise LLMClientError("Gemini API 요청에 실패했습니다.") from exc


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    llm = LLMClient()
    print(llm.generate("너는 OpenAgent라는 개인 업무 자동화 AI 에이전트야. 네 역할을 한 문장으로 소개해 줘."))
