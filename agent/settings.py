"""The shared configuration for local development and hosted environments."""
from datetime import date
from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from contracts.contract import Id, ModelOption

ROOT = Path(__file__).resolve().parents[1]
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_PRIMARY_MODEL: Id = "openai/gpt-oss-120b"
GROQ_COMPARISON_MODEL: Id = "openai/gpt-oss-20b"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8",
        extra="ignore", hide_input_in_errors=True, frozen=True,
    )

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    api_endpoint: str | None = None
    primary_model: Id = "gemini-3-flash-preview"
    comparison_model: Id = "gemini-3.5-flash-lite"
    # The date the agent treats as "today". Unset: the dataset's own scenario date
    # (two days after its latest invoice), so "this month" and "last week" have data.
    agent_today: date | None = None

    @model_validator(mode="after")
    def distinct_models(self):
        if self.active_provider_name() == "Groq":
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

    def has_live_key(self) -> bool:
        gemini = self.gemini_api_key.get_secret_value().strip() if self.gemini_api_key else ""
        groq = self.groq_api_key.get_secret_value().strip() if self.groq_api_key else ""
        return bool(gemini or groq)

    def active_provider_name(self) -> str:
        gemini = self.gemini_api_key.get_secret_value().strip() if self.gemini_api_key else ""
        if gemini:
            return "Google AI Studio"
        groq = self.groq_api_key.get_secret_value().strip() if self.groq_api_key else ""
        if groq:
            return "Groq"
        return "Google AI Studio"

    def active_endpoint(self) -> str:
        if self.api_endpoint and self.api_endpoint.strip():
            return self.api_endpoint.strip()
        gemini = self.gemini_api_key.get_secret_value().strip() if self.gemini_api_key else ""
        if gemini:
            return GEMINI_ENDPOINT
        groq = self.groq_api_key.get_secret_value().strip() if self.groq_api_key else ""
        if groq:
            return GROQ_ENDPOINT
        return GEMINI_ENDPOINT

    def live_key(self) -> str:
        gemini = self.gemini_api_key.get_secret_value().strip() if self.gemini_api_key else ""
        if gemini:
            return gemini
        groq = self.groq_api_key.get_secret_value().strip() if self.groq_api_key else ""
        if groq:
            return groq
        raise ValueError(
            "יש להגדיר GEMINI_API_KEY (או GROQ_API_KEY) בקובץ .env או ב־Secrets של הפריסה."
        )
