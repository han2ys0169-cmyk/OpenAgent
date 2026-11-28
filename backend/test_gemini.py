"""Manual live API connectivity check. Run with: python -m backend.test_gemini"""

import logging

from backend.llm_client import LLMClient


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    client = LLMClient()
    print(client.generate("안녕하세요. OpenAgent 프로젝트 연결 테스트입니다."))
