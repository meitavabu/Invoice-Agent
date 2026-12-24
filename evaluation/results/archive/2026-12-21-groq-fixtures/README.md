# Archived run: Groq, 21.12.2026 (superseded)

These files are kept as the record of a run that happened. They are **not** the
project's results and must not be quoted in the report or on the landing page.

Why they were superseded:

- The run used Groq models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`). The project
  has since moved to Google AI Studio.
- It asked 33 English questions about three fixture invoices (INV-1 to INV-3), not
  the generated dataset the app uses.
- The checker of that revision failed correct answers that wrote IDs with a
  non-breaking hyphen (`PO‑1`). Re-scored with the fix, 120b is 30/33 and 20b is
  17/33, not the 28/33 and 16/33 stored in `comparison.md`.
- The system prompt of that revision contained phrases taken from the questions.

The `Run` records validate against contract 1.1, so they can still be loaded.
