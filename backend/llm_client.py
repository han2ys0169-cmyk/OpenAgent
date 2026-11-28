
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


class LLMClient:
    def __init__(self):
        if not API_KEY:
            raise ValueError("Gemini API 키가 설정되지 않았습니다.")

        print("[OpenAgent] Gemini 클라이언트 초기화 중...", flush=True)

        self.client = genai.Client(
            api_key=API_KEY,
            http_options=types.HttpOptions(
                timeout=30000
            )
        )

        self.model = MODEL
        print(f"[OpenAgent] 모델 설정 완료: {self.model}", flush=True)

    def generate(self, prompt: str) -> str:
        print("[OpenAgent] Gemini에 요청 전송...", flush=True)

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            print("[OpenAgent] 응답 수신 완료!", flush=True)
            return response.text

        except Exception as e:
            print(f"[OpenAgent] API 요청 실패: {type(e).__name__}: {e}", flush=True)
            return "Gemini API 요청에 실패했습니다."


if __name__ == "__main__":
    print("=== OpenAgent 테스트 시작 ===", flush=True)

    llm = LLMClient()

    result = llm.generate(
        "너는 OpenAgent라는 개인 업무 자동화 AI 에이전트야. "
        "네 역할을 한 문장으로 소개해 줘."
    )

    print("\n=== Gemini 응답 ===")
    print(result)
    print("\n=== 테스트 종료 ===")
