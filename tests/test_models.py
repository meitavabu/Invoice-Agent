import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import httpx
from pydantic import ValidationError

from agent.check_models import TOOL
from agent.models import ProviderError, complete, list_models
from agent.settings import Settings


class ModelTests(unittest.TestCase):
    def test_offline_and_distinct_models(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings(_env_file=None)
            self.assertEqual(len(list_models(settings).data), 2)
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                settings.live_key()
            with self.assertRaises(ValidationError):
                Settings(_env_file=None, primary_model="x", comparison_model="x")

    def test_environment_overrides_dotenv(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            path = Path(temp) / ".env"
            path.write_text("GROQ_API_KEY=fixture-local\n")
            self.assertEqual(Settings(_env_file=path).live_key(), "fixture-local")
            os.environ["GROQ_API_KEY"] = "fixture-hosted"
            settings = Settings(_env_file=path)
            self.assertEqual(settings.live_key(), "fixture-hosted")
            self.assertNotIn("fixture-hosted", repr(settings))

    def test_model_request_and_tool_response(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        def reply(req):
            self.assertEqual(req.headers["authorization"], "Bearer fixture-key")
            payload = json.loads(req.content)
            self.assertEqual(payload["model"], settings.comparison_model)
            self.assertEqual(payload["tools"], [TOOL])
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": None, "tool_calls": [{"id": "x", "type": "function",
                "function": {"name": "match_invoice", "arguments": '{"inv_id":"INV-2"}'}}]}}]})
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            message = complete(settings, [{"role":"user","content":"בדוק"}], [TOOL],
                               model_id=settings.comparison_model, client=client)
        self.assertEqual(message.history_entry()["tool_calls"][0]["id"], "x")

    def test_provider_errors(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        for status, code in [(429, "rate_limited"), (401, "model_unavailable"), (200, "model_unavailable")]:
            with self.subTest(status=status), httpx.Client(transport=httpx.MockTransport(
                    lambda req: httpx.Response(status, text="private response body"))) as client:
                with self.assertRaises(ProviderError) as raised:
                    complete(settings, [], [], client=client)
                self.assertEqual(raised.exception.fault.code, code)
                self.assertNotIn("private response body", str(raised.exception))
