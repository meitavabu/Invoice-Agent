"""The shared configuration for local development and hosted environments."""
from datetime import date
from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from contracts.contract import Id, ModelOption

ROOT = Path(__file__).resolve().parents[1]
CF_ENDPOINT_TEMPLATE = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
CF_PRIMARY_MODEL: Id = "@cf/google/gemma-4-26b-a4b-it"
CF_COMPARISON_MODEL: Id = "@cf/openai/gpt-oss-20b"
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_PRIMARY_MODEL: Id = "gemini-3-flash-preview"
GEMINI_COMPARISON_MODEL: Id = "gemini-3.5-flash-lite"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_PRIMARY_MODEL: Id = "openai/gpt-oss-120b"
GROQ_COMPARISON_MODEL: Id = "openai/gpt-oss-20b"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8",
        extra="ignore", hide_input_in_errors=True, frozen=True,
    )

    cf_api_token: SecretStr | None = None
    cf_account_id: str | None = None
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    api_endpoint: str | None = None
    primary_model: Id = CF_PRIMARY_MODEL
    comparison_model: Id = CF_COMPARISON_MODEL
    # The date the agent treats as "today". Unset: the dataset's own scenario date
    # (two days after its latest invoice), so "this month" and "last week" have data.
    agent_today: date | None = None

    @model_validator(mode="after")
    def distinct_models(self):
        provider = self.active_provider_name()
        if provider == "Google AI Studio":
            if "primary_model" not in self.model_fields_set:
                object.__setattr__(self, "primary_model", GEMINI_PRIMARY_MODEL)
            if "comparison_model" not in self.model_fields_set:
                object.__setattr__(self, "comparison_model", GEMINI_COMPARISON_MODEL)
        elif provider == "Groq":
            if "primary_model" not in self.model_fields_set:
                object.__setattr__(self, "primary_model", GROQ_PRIMARY_MODEL)
            if "comparison_model" not in self.model_fields_set:
                object.__setattr__(self, "comparison_model", GROQ_COMPARISON_MODEL)
        if self.primary_model == self.comparison_model:
            raise ValueError("PRIMARY_MODEL and COMPARISON_MODEL must differ")
        return self

    def model_options(self) -> list[ModelOption]:
        return [ModelOption(model_id=model, label=model.split("/")[-1])
                for model in (self.primary_model, self.comparison_model)]

    def _clean_secret(self, value: SecretStr | None) -> str:
        return value.get_secret_value().strip() if value else ""

    def has_live_key(self) -> bool:
        return bool(
            self._clean_secret(self.cf_api_token)
            or self._clean_secret(self.gemini_api_key)
            or self._clean_secret(self.groq_api_key)
        )

    def active_provider_name(self) -> str:
        if self._clean_secret(self.cf_api_token):
            return "Cloudflare Workers AI"
        if self._clean_secret(self.gemini_api_key):
            return "Google AI Studio"
        if self._clean_secret(self.groq_api_key):
            return "Groq"
        return "Cloudflare Workers AI"

    def active_endpoint(self) -> str:
        if self.api_endpoint and self.api_endpoint.strip():
            return self.api_endpoint.strip()
        acct = self.cf_account_id.strip() if self.cf_account_id else ""
        if self._clean_secret(self.cf_api_token):
            if not acct:
                raise ValueError(
                    "יש להגדיר CF_ACCOUNT_ID (או API_ENDPOINT) יחד עם CF_API_TOKEN בקובץ .env או ב־Secrets של הפריסה."
                )
            return CF_ENDPOINT_TEMPLATE.format(account_id=acct)
        if self._clean_secret(self.gemini_api_key):
            return GEMINI_ENDPOINT
        if self._clean_secret(self.groq_api_key):
            return GROQ_ENDPOINT
        if acct:
            return CF_ENDPOINT_TEMPLATE.format(account_id=acct)
        return GEMINI_ENDPOINT

    def live_key(self) -> str:
        cf_token = self._clean_secret(self.cf_api_token)
        if cf_token:
            return cf_token
        gemini = self._clean_secret(self.gemini_api_key)
        if gemini:
            return gemini
        groq = self._clean_secret(self.groq_api_key)
        if groq:
            return groq
        raise ValueError(
            "יש להגדיר CF_API_TOKEN ו־CF_ACCOUNT_ID (או GEMINI_API_KEY / GROQ_API_KEY) בקובץ .env או ב־Secrets של הפריסה."
        )
