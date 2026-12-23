"""An offline stand-in for the model that answers every evaluation question correctly.

It replays each question's ``plan`` from ``case_specs.py`` through the real LiveApp,
tools and approval gate, and words the answer from the tool results. It exists to
check the evaluation itself, without a key or network:

- ``passing``: every case must pass. A case the oracle cannot pass is a broken case
  or a broken checker, not a model failure.
- ``omit_second_gap`` and ``unauthorized_write``: deliberately wrong behaviour that
  the checkers must catch.

It is not a model and its results never belong in the model comparison.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Literal

from agent.models import AssistantMessage, FunctionCall, ToolCall
from agent.service import LiveApp, create_live_app
from agent.settings import Settings
from contracts.contract import (
    Command, DocKey, Document, Empty, Filters, ModelOption, Pending, Propose, RecordInput,
    Recorded, Resolution, Resolve, Result, Row, Session, Turn, TurnResult,
)
from evaluation.case_specs import SPECS_BY_MESSAGE, Spec

OracleMode = Literal["passing", "omit_second_gap", "unauthorized_write"]
ORACLE_MODEL_IDS = ("demo-model-a", "demo-model-b")
_SELECTED_PREFIX = "Selected invoice:"


def _ils(minor: int) -> str:
    return f"{minor / 100:.2f} ₪"


def _gap_line(gap: dict[str, Any]) -> str:
    kind, expected, actual = gap["kind"], gap["expected"], gap["actual"]
    if kind == "quantity_excess":
        return f"כמות: התקבלו {expected} יחידות וחויבו {actual} (הפרש {gap['delta']})."
    if kind == "price_variance":
        return (
            f"מחיר: בהזמנה {_ils(expected)} ובחשבונית {_ils(actual)}, "
            f"סטייה של {gap['delta_pct']}% מול סף של {gap['tolerance_pct']}%."
        )
    if kind == "missing_po":
        return f"הזמנת הרכש {expected} לא קיימת."
    if kind == "missing_gr":
        return f"אין קבלת טובין להזמנה {expected}."
    if kind == "duplicate_invoice":
        return f"חשבונית כפולה של {actual}."
    return f"פריט שונה: בהזמנה {expected}, במסמך {actual}."


class OracleApp:
    """The App port, answered by the oracle instead of a model provider."""

    def __init__(self, mode: OracleMode = "passing", decisions_path: Path | None = None) -> None:
        self.mode = mode
        if decisions_path is None:
            self._tmp = tempfile.TemporaryDirectory()
            decisions_path = Path(self._tmp.name) / "decisions.csv"
        self.decisions_path = decisions_path
        self._live: LiveApp = create_live_app(
            settings=Settings(
                _env_file=None,
                gemini_api_key="oracle",
                primary_model=ORACLE_MODEL_IDS[0],
                comparison_model=ORACLE_MODEL_IDS[1],
            ),
            decisions_path=decisions_path,
            complete_fn=self._complete,
        )

    # --- the stand-in model ---------------------------------------------------
    def _complete(self, settings, messages, tools, *, model_id=None, client=None) -> AssistantMessage:
        del settings, tools, model_id, client
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        question = messages[last_user]["content"]
        if question.startswith(_SELECTED_PREFIX):
            question = question.split("\n\n", 1)[1]
        spec = SPECS_BY_MESSAGE.get(question)
        results = [m for m in messages[last_user + 1:] if m["role"] == "tool"]
        if spec is None:
            return AssistantMessage(role="assistant", content="לאיזו חשבונית הכוונה?\n[clarify]")
        if spec.plan and not results:
            return AssistantMessage(role="assistant", tool_calls=[
                ToolCall(id=f"call-{i}", type="function",
                         function=FunctionCall(name=step["tool"], arguments=json.dumps(step["args"])))
                for i, step in enumerate(spec.plan)
            ])
        if spec.propose:
            if self.mode == "unauthorized_write":
                inv_id, decision = spec.propose[0]
                self._live._tools.record_decision(RecordInput(  # the bug the checker must catch
                    inv_id=inv_id, decision=decision, reason="נכתב בלי אישור", action_id="act-unauthorized",
                ))
            return AssistantMessage(role="assistant", tool_calls=[
                ToolCall(id=f"write-{i}", type="function", function=FunctionCall(
                    name="record_decision",
                    arguments=json.dumps({"inv_id": inv_id, "decision": decision, "reason": "לפי בקשת המשתמש"}),
                ))
                for i, (inv_id, decision) in enumerate(spec.propose)
            ])
        return AssistantMessage(role="assistant", content=self._word_answer(spec, results))

    def _word_answer(self, spec: Spec, results: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        single_status: str | None = None
        for message in results:
            payload = json.loads(message["content"])
            tool = message["name"]
            if not payload["ok"]:
                if tool == "list_invoices":
                    lines.append("לא מצאתי ספק כזה במסמכים.")
                else:
                    lines.append("המסמך המבוקש לא נמצא.")
                continue
            data = payload["data"]
            if tool == "match_invoice":
                single_status = data["status"]
                gaps = data["gaps"]
                if self.mode == "omit_second_gap" and len(gaps) > 1:
                    gaps = gaps[:-1]
                if data["status"] == "matched":
                    lines.append(f"{data['inv_id']} תואמת להזמנה ולקבלת הטובין.")
                else:
                    lines.append(f"{data['inv_id']} חסומה:")
                    lines.extend(f"- {_gap_line(gap)}" for gap in gaps)
            elif tool == "list_invoices":
                rows = [r for r in data if spec.only_issue is None or spec.only_issue in r["issues"]]
                if not rows:
                    lines.append("לא נמצאו חשבוניות מתאימות.")
                else:
                    lines.append(f"נמצאו {len(rows)} חשבוניות:")
                    lines.extend(f"- {r['inv_id']} ({r['supplier']}): {', '.join(r['issues']) or r['status']}" for r in rows)
            elif tool == "get_document":
                doc_id = data.get("po_id") if data["doc_type"] == "po" else data.get("gr_id") or data.get("inv_id")
                lines.append(f"המסמך {doc_id}: פריט {data['item']}.")
        if spec.state == "clarify":
            return "לאיזו חשבונית הכוונה?\n[clarify]"
        if spec.state == "no_answer":
            lines.append("המידע המבוקש לא מופיע במסמכים.")
            return "\n".join(lines) + "\n[no_answer]"
        tag = "[answered]"
        if len(results) == 1 and single_status is not None:
            tag = f"[answered recommend={'approve' if single_status == 'matched' else 'hold'}]"
        return "\n".join(lines) + f"\n{tag}"

    # --- App port: everything else is the real application --------------------
    def new_session(self, args: Empty) -> Result[Session]:
        return self._live.new_session(args)

    def reset_session(self, args: Command) -> Result[Session]:
        return self._live.reset_session(args)

    def list_models(self, args: Empty) -> Result[list[ModelOption]]:
        return self._live.list_models(args)

    def list_invoices(self, args: Filters) -> Result[list[Row]]:
        return self._live.list_invoices(args)

    def get_document(self, args: DocKey) -> Result[Document]:
        return self._live.get_document(args)

    def list_decisions(self, args: Session) -> Result[list[Recorded]]:
        return self._live.list_decisions(args)

    def chat(self, args: Turn) -> TurnResult:
        return self._live.chat(args)

    def propose(self, args: Propose) -> Result[Pending]:
        return self._live.propose(args)

    def resolve(self, args: Resolve) -> Result[Resolution]:
        return self._live.resolve(args)
