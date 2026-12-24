import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import httpx
from pydantic import ValidationError

from agent import check_models
from agent.check_models import TOOL
from agent.models import ModelCheckResult, ProviderError, complete, list_models, probe_models
from agent.settings import Settings
from contracts.contract import InvoiceKey, ModelOption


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

    def test_structured_provider_error_message_is_kept(self):
        """A JSON error body's message survives, so a 400 in a run file can be diagnosed."""
        settings = Settings(_env_file=None, gemini_api_key="fixture-key")
        body = [{"error": {"code": 400, "status": "INVALID_ARGUMENT",
                           "message": "Function call is missing a thought_signature."}}]
        with httpx.Client(transport=httpx.MockTransport(
                lambda req: httpx.Response(400, json=body))) as client:
            with self.assertRaises(ProviderError) as raised:
                complete(settings, [], [], client=client)
        self.assertEqual("model_unavailable", raised.exception.fault.code)
        self.assertIn("HTTP 400", raised.exception.fault.message)
        self.assertIn("thought_signature", raised.exception.fault.message)
        self.assertNotIn("fixture-key", raised.exception.fault.message)

    def test_list_models_matches_contract_and_env_overrides(self):
        with patch.dict(os.environ, {
            "PRIMARY_MODEL": "vendor/primary-1",
            "COMPARISON_MODEL": "vendor/compare-2",
        }, clear=True):
            settings = Settings(_env_file=None)
            result = list_models(settings)
            self.assertTrue(result.ok)
            self.assertEqual(
                result.data,
                [
                    ModelOption(model_id="vendor/primary-1", label="primary-1"),
                    ModelOption(model_id="vendor/compare-2", label="compare-2"),
                ],
            )

    def test_invalid_model_id_rejected(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        with self.assertRaises(ProviderError) as raised:
            complete(settings, [], [], model_id="unknown/model")
        self.assertEqual(raised.exception.fault.code, "invalid_input")
        self.assertFalse(raised.exception.fault.retryable)

    def test_probe_models_same_code_switches_model_id(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        messages = [{"role": "user", "content": "Check invoice INV-2 using match_invoice."}]
        seen_models: list[str] = []

        def reply(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content)
            seen_models.append(payload["model"])
            self.assertEqual(payload["messages"], messages)
            self.assertEqual(payload["tools"], [TOOL])
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call-{len(seen_models)}",
                    "type": "function",
                    "function": {"name": "match_invoice", "arguments": '{"inv_id":"INV-2"}'},
                }],
            }}]})

        def is_inv2_call(message) -> bool:
            calls = message.tool_calls
            return (
                len(calls) == 1
                and calls[0].function.name == "match_invoice"
                and InvoiceKey.model_validate_json(calls[0].function.arguments).inv_id == "INV-2"
            )

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            results = probe_models(settings, messages, [TOOL], is_inv2_call, client=client)

        self.assertEqual(seen_models, [settings.primary_model, settings.comparison_model])
        self.assertEqual([r.model_id for r in results], [settings.primary_model, settings.comparison_model])
        self.assertTrue(all(r.passed and r.successes == 1 and r.attempts == 1 and r.error is None for r in results))

    def test_probe_models_records_partial_failure(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        messages = [{"role": "user", "content": "Check invoice INV-2 using match_invoice."}]

        def reply(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content)
            if payload["model"] == settings.primary_model:
                return httpx.Response(200, json={"choices": [{"message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "match_invoice", "arguments": '{"inv_id":"INV-2"}'},
                    }],
                }}]})
            return httpx.Response(429, text="private rate limit body")

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            results = probe_models(
                settings,
                messages,
                [TOOL],
                check_models._matches_inv2,
                client=client,
            )

        self.assertEqual(len(results), 2)
        primary, comparison = results
        self.assertTrue(primary.passed)
        self.assertEqual((primary.successes, primary.attempts), (1, 1))
        self.assertIsNone(primary.error)
        self.assertFalse(comparison.passed)
        self.assertEqual((comparison.successes, comparison.attempts), (0, 1))
        self.assertIsNotNone(comparison.error)
        self.assertNotIn("private rate limit body", comparison.error)

    def test_probe_models_records_validation_error(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        messages = [{"role": "user", "content": "Check invoice INV-2 using match_invoice."}]

        def reply(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content)
            arguments = "{not-json" if payload["model"] == settings.primary_model else '{"wrong_field":"INV-2"}'
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "match_invoice", "arguments": arguments},
                }],
            }}]})

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            results = probe_models(
                settings,
                messages,
                [TOOL],
                check_models._matches_inv2,
                client=client,
            )

        self.assertEqual(len(results), 2)
        for result in results:
            self.assertFalse(result.passed)
            self.assertEqual((result.successes, result.attempts), (0, 1))
            self.assertEqual(result.error, "Invalid tool arguments.")

    def test_probe_models_records_validator_false(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        messages = [{"role": "user", "content": "Check invoice INV-2 using match_invoice."}]

        def reply(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content)
            if payload["model"] == settings.primary_model:
                tool_name, arguments = "get_invoice", '{"inv_id":"INV-2"}'
            else:
                tool_name, arguments = "match_invoice", '{"inv_id":"INV-1"}'
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": arguments},
                }],
            }}]})

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            results = probe_models(
                settings,
                messages,
                [TOOL],
                check_models._matches_inv2,
                client=client,
            )

        self.assertEqual(len(results), 2)
        for result in results:
            self.assertFalse(result.passed)
            self.assertEqual((result.successes, result.attempts), (0, 1))
            self.assertIsNone(result.error)

    def test_probe_models_rejects_non_positive_attempts(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        for attempts in (0, -1):
            with self.subTest(attempts=attempts):
                with self.assertRaisesRegex(ValueError, "attempts"):
                    probe_models(settings, [], [TOOL], check_models._matches_inv2, attempts=attempts)

    def test_check_models_main_missing_key_returns_2(self):
        stderr = io.StringIO()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("agent.check_models.Settings", return_value=Settings(_env_file=None)),
            patch("sys.stderr", stderr),
        ):
            exit_code = check_models.main()
        self.assertEqual(exit_code, 2)
        self.assertIn("GROQ_API_KEY", stderr.getvalue())

    def test_check_models_main_all_pass_returns_0(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        stdout = io.StringIO()
        results = [
            ModelCheckResult(model_id=settings.primary_model, successes=1, attempts=1),
            ModelCheckResult(model_id=settings.comparison_model, successes=1, attempts=1),
        ]
        with (
            patch("agent.check_models.Settings", return_value=settings),
            patch("agent.check_models.probe_models", return_value=results) as mock_probe,
            patch("sys.stdout", stdout),
        ):
            exit_code = check_models.main()

        self.assertEqual(exit_code, 0)
        mock_probe.assert_called_once_with(
            settings,
            [{"role": "user", "content": "בדוק את חשבונית INV-2 בעזרת הכלי match_invoice."}],
            [TOOL],
            check_models._matches_inv2,
        )
        self.assertEqual(
            stdout.getvalue().splitlines(),
            [f"{settings.primary_model} 1/1", f"{settings.comparison_model} 1/1"],
        )

    def test_check_models_main_partial_failure_returns_1(self):
        settings = Settings(_env_file=None, groq_api_key="fixture-key")
        cases = [
            ("Invalid tool arguments.", "Invalid tool arguments."),
            (None, "Tool check failed."),
        ]
        for error, expected in cases:
            with self.subTest(error=error):
                stdout = io.StringIO()
                results = [
                    ModelCheckResult(model_id=settings.primary_model, successes=1, attempts=1),
                    ModelCheckResult(model_id=settings.comparison_model, successes=0, attempts=1, error=error),
                ]
                with (
                    patch("agent.check_models.Settings", return_value=settings),
                    patch("agent.check_models.probe_models", return_value=results),
                    patch("sys.stdout", stdout),
                ):
                    exit_code = check_models.main()

                self.assertEqual(exit_code, 1)
                self.assertEqual(
                    stdout.getvalue().splitlines(),
                    [
                        f"{settings.primary_model} 1/1",
                        f"{settings.comparison_model} 0/1 {expected}",
                    ],
                )

    def test_gemini_endpoint_routing_and_thought_signature_preserved(self):
        from agent.settings import GEMINI_ENDPOINT, GROQ_ENDPOINT

        gemini_settings = Settings(_env_file=None, gemini_api_key="fixture-gemini-key")
        self.assertEqual(gemini_settings.active_endpoint(), GEMINI_ENDPOINT)
        self.assertEqual(gemini_settings.active_provider_name(), "Google AI Studio")
        self.assertEqual(gemini_settings.live_key(), "fixture-gemini-key")

        groq_only = Settings(_env_file=None, groq_api_key="fixture-groq-key")
        self.assertEqual(groq_only.active_endpoint(), GROQ_ENDPOINT)
        self.assertEqual(groq_only.active_provider_name(), "Groq")

        def reply(req: httpx.Request) -> httpx.Response:
            self.assertEqual(str(req.url), GEMINI_ENDPOINT)
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-gem-1",
                    "type": "function",
                    "function": {"name": "match_invoice", "arguments": '{"inv_id":"INV-2"}'},
                    "extra_content": {"google": {"thought_signature": "sig-123"}},
                }],
            }}]})

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            msg = complete(gemini_settings, [{"role": "user", "content": "Check INV-2"}], [TOOL], client=client)
        entry = msg.history_entry()
        self.assertEqual(
            entry["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "sig-123"}},
        )

    def test_groq_fallback_defaults_models_unless_explicitly_overridden(self):
        from agent.settings import GROQ_COMPARISON_MODEL, GROQ_PRIMARY_MODEL

        with patch.dict(os.environ, {}, clear=True):
            groq_only = Settings(_env_file=None, groq_api_key="fixture-groq-key")
            self.assertEqual(groq_only.primary_model, GROQ_PRIMARY_MODEL)
            self.assertEqual(groq_only.comparison_model, GROQ_COMPARISON_MODEL)

            with self.assertRaises(ValidationError):
                Settings(
                    _env_file=None,
                    groq_api_key="fixture-groq-key",
                    primary_model=GROQ_COMPARISON_MODEL,
                )

            gemini_only = Settings(_env_file=None, gemini_api_key="fixture-gemini-key")
            self.assertEqual(gemini_only.primary_model, "gemini-3-flash-preview")
            self.assertEqual(gemini_only.comparison_model, "gemini-3.5-flash-lite")

            both_keys = Settings(
                _env_file=None,
                gemini_api_key="fixture-gemini-key",
                groq_api_key="fixture-groq-key",
            )
            self.assertEqual(both_keys.primary_model, "gemini-3-flash-preview")
            self.assertEqual(both_keys.comparison_model, "gemini-3.5-flash-lite")

        with patch.dict(os.environ, {"PRIMARY_MODEL": "custom/primary-1"}, clear=True):
            overridden = Settings(_env_file=None, groq_api_key="fixture-groq-key")
            self.assertEqual(overridden.primary_model, "custom/primary-1")
            self.assertEqual(overridden.comparison_model, GROQ_COMPARISON_MODEL)

    def test_cloudflare_workers_ai_defaults_and_endpoint_validation(self):
        from agent.settings import CF_COMPARISON_MODEL, CF_ENDPOINT_TEMPLATE, CF_PRIMARY_MODEL

        with patch.dict(os.environ, {}, clear=True):
            cf = Settings(
                _env_file=None,
                cf_api_token="fixture-cf-token",
                cf_account_id="abc123account",
            )
            self.assertTrue(cf.has_live_key())
            self.assertEqual(cf.active_provider_name(), "Cloudflare Workers AI")
            self.assertEqual(cf.live_key(), "fixture-cf-token")
            self.assertEqual(
                cf.active_endpoint(),
                CF_ENDPOINT_TEMPLATE.format(account_id="abc123account"),
            )
            self.assertEqual(cf.primary_model, CF_PRIMARY_MODEL)
            self.assertEqual(cf.comparison_model, CF_COMPARISON_MODEL)

            missing_acct = Settings(_env_file=None, cf_api_token="fixture-cf-token")
            with self.assertRaises(ValueError):
                missing_acct.active_endpoint()

            explicit_endpoint = Settings(
                _env_file=None,
                cf_api_token="fixture-cf-token",
                api_endpoint="https://example.test/v1/chat/completions",
            )
            self.assertEqual(
                explicit_endpoint.active_endpoint(),
                "https://example.test/v1/chat/completions",
            )

    def test_history_entry_strips_extra_nulls_and_complete_sets_max_tokens(self):
        from agent.models import DEFAULT_MAX_TOKENS

        settings = Settings(
            _env_file=None,
            cf_api_token="fixture-cf-token",
            cf_account_id="abc123account",
        )
        seen_payloads = []

        def reply(req: httpx.Request) -> httpx.Response:
            seen_payloads.append(json.loads(req.content))
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant",
                "content": None,
                "refusal": None,
                "annotations": None,
                "audio": None,
                "function_call": None,
                "reasoning": "internal thought",
                "reasoning_content": "internal thought",
                "tool_calls": [{
                    "id": "call-cf-1",
                    "type": "function",
                    "function": {"name": "match_invoice", "arguments": '{"inv_id":"INV-2"}'},
                }],
            }}]})

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            msg = complete(settings, [{"role": "user", "content": "Check INV-2"}], [TOOL], client=client)

        self.assertEqual(seen_payloads[0]["max_tokens"], DEFAULT_MAX_TOKENS)
        entry = msg.history_entry()
        self.assertEqual(entry["role"], "assistant")
        self.assertEqual(entry["content"], "")
        self.assertEqual(len(entry["tool_calls"]), 1)
        for forbidden in ("refusal", "annotations", "audio", "function_call", "reasoning", "reasoning_content"):
            self.assertNotIn(forbidden, entry)
