"""The shared configuration for local development and hosted environments."""
from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from contracts.contract import Id, ModelOption

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8",
        extra="ignore", hide_input_in_errors=True, frozen=True,
    )

    groq_api_key: SecretStr | None = None
    primary_model: Id = "openai/gpt-oss-120b"
    comparison_model: Id = "openai/gpt-oss-20b"

    @model_validator(mode="after")
    def distinct_models(self):
        if self.primary_model == self.comparison_model:
            raise ValueError("PRIMARY_MODEL and COMPARISON_MODEL must differ")
        return self

    def model_options(self) -> list[ModelOption]:
        return [ModelOption(model_id=model, label=model.split("/")[-1])
                for model in (self.primary_model, self.comparison_model)]

    def live_key(self) -> str:
        key = self.groq_api_key.get_secret_value().strip() if self.groq_api_key else ""
        if not key:
            raise ValueError("יש להגדיר GROQ_API_KEY בקובץ .env או ב־Secrets של הפריסה.")
        return key
