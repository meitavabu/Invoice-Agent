"""Smoke test local tool selection on the configured models with a synthetic invoice."""
import sys

from agent.models import AssistantMessage, probe_models
from agent.settings import Settings
from contracts.contract import InvoiceKey

TOOL = {"type": "function", "function": {
    "name": "match_invoice", "description": "Check an invoice by its exact invoice ID.",
    "parameters": InvoiceKey.model_json_schema(),
}}


def _matches_inv2(message: AssistantMessage) -> bool:
    """Return True when the message contains a single match_invoice call for INV-2."""
    calls = message.tool_calls
    return (
        len(calls) == 1
        and calls[0].function.name == "match_invoice"
        and InvoiceKey.model_validate_json(calls[0].function.arguments).inv_id == "INV-2"
    )


def main() -> int:
    """Verify configured models return the expected match_invoice call for INV-2."""
    try:
        settings = Settings()
        settings.live_key()
        settings.active_endpoint()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    results = probe_models(
        settings,
        [{"role": "user", "content": "בדוק את חשבונית INV-2 בעזרת הכלי match_invoice."}],
        [TOOL],
        _matches_inv2,
    )
    for item in results:
        if item.passed:
            print(f"{item.model_id} {item.successes}/{item.attempts}")
        else:
            print(f"{item.model_id} {item.successes}/{item.attempts} {item.error or 'Tool check failed.'}")
    return 0 if all(item.passed for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
