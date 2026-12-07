"""Smoke test local tool selection on the configured models with a synthetic invoice."""
import sys
from pydantic import ValidationError

from agent.models import ProviderError, complete
from agent.settings import Settings
from contracts.contract import InvoiceKey

TOOL = {"type": "function", "function": {
    "name": "match_invoice", "description": "Check an invoice by its exact invoice ID.",
    "parameters": InvoiceKey.model_json_schema(),
}}


def main() -> int:
    try:
        settings = Settings()
        settings.live_key()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    successes = 0
    for option in settings.model_options():
        try:
            result = complete(settings, [{"role": "user", "content":
                "בדוק את חשבונית INV-2 בעזרת הכלי match_invoice."}], [TOOL], model_id=option.model_id)
            calls = result.tool_calls
            passed = (len(calls) == 1 and calls[0].function.name == "match_invoice"
                      and InvoiceKey.model_validate_json(calls[0].function.arguments).inv_id == "INV-2")
            print(option.model_id, "1/1" if passed else "0/1")
            successes += int(passed)
        except (ProviderError, ValidationError) as exc:
            reason = exc.fault.message if isinstance(exc, ProviderError) else "ארגומנטים שגויים"
            print(option.model_id, "0/1", reason)
    return 0 if successes == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
