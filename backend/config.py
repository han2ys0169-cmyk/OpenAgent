"""Application settings loaded from environment variables or a local .env file."""

from dataclasses import dataclass
import os
from typing import Mapping

from dotenv import load_dotenv


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Settings required by the Gemini client."""

    gemini_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Load settings, reading .env only when no explicit mapping is supplied."""
        if environ is None:
            load_dotenv()
            environ = os.environ

        api_key = environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY가 설정되지 않았습니다. .env 파일 또는 환경 변수를 확인하세요."
            )

        model = environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        if not model:
            raise ConfigurationError("GEMINI_MODEL은 빈 값일 수 없습니다.")

        return cls(gemini_api_key=api_key, gemini_model=model)
