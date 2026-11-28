"""Unit tests for settings loading and the Gemini client wrapper."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from backend.config import ConfigurationError, DEFAULT_GEMINI_MODEL, Settings
from backend.llm_client import LLMClient, LLMClientError


class SettingsTests(unittest.TestCase):
    def test_loads_key_and_default_model(self):
        settings = Settings.from_env({"GEMINI_API_KEY": " test-key "})

        self.assertEqual(settings.gemini_api_key, "test-key")
        self.assertEqual(settings.gemini_model, DEFAULT_GEMINI_MODEL)

    def test_loads_custom_model(self):
        settings = Settings.from_env(
            {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "custom-model"}
        )

        self.assertEqual(settings.gemini_model, "custom-model")

    def test_rejects_missing_api_key(self):
        with self.assertRaises(ConfigurationError):
            Settings.from_env({})

    def test_rejects_blank_model(self):
        with self.assertRaises(ConfigurationError):
            Settings.from_env({"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": " "})


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(gemini_api_key="test-key", gemini_model="test-model")
        self.client = Mock()
        self.llm = LLMClient(settings=self.settings, client=self.client)

    def test_generate_returns_text(self):
        self.client.models.generate_content.return_value = SimpleNamespace(text="Hello")

        result = self.llm.generate("Say hello")

        self.assertEqual(result, "Hello")
        self.client.models.generate_content.assert_called_once_with(
            model="test-model", contents="Say hello"
        )

    def test_generate_wraps_api_error(self):
        self.client.models.generate_content.side_effect = RuntimeError("network failure")

        with self.assertRaises(LLMClientError) as context:
            self.llm.generate("Say hello")

        self.assertIsInstance(context.exception.__cause__, RuntimeError)

    def test_generate_rejects_empty_response(self):
        self.client.models.generate_content.return_value = SimpleNamespace(text=" ")

        with self.assertRaises(LLMClientError):
            self.llm.generate("Say hello")

    def test_generate_rejects_empty_prompt(self):
        with self.assertRaises(ValueError):
            self.llm.generate("  ")


if __name__ == "__main__":
    unittest.main()
