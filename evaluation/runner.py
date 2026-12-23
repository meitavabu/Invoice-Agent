"""Reproducible evaluation runner and Run persistence.

- Live comparison, one model at a time, on the generated dataset:
  ``uv run python -m evaluation.runner --mode live --model-id <id> --output evaluation/results/<id>.jsonl``
- Offline check that every case is passable (oracle instead of a model, no key needed):
  ``uv run python -m evaluation.runner --mode oracle``
- Offline check that the checkers catch wrong behaviour (1 pass + 2 deliberate failures):
  ``uv run python -m evaluation.runner --mode demo-checks``
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import TypeAdapter

from contracts.contract import (
    App,
    Case,
    DocType,
    Empty,
    Fault,
    Run,
    Session,
    Turn,
    TurnFailure,
    TurnResult,
)
from evaluation.checkers import DEFAULT_CASES_PATH, evaluate_case, load_cases
from evaluation.oracle import OracleApp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXAMPLES_DIR = REPO_ROOT / "contracts" / "examples"
_VALID_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")
_DOC_ID_RE = re.compile(r"\b(INV|PO|GR)-[A-Za-z0-9_.:/-]*[A-Za-z0-9]\b")
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_DOC_PREFIX_MAP: dict[str, DocType] = {
    "INV": "invoice",
    "PO": "po",
    "GR": "gr",
}
_DECISION_CSV_HEADER = [
    "decision_id",
    "action_id",
    "inv_id",
    "decision",
    "reason",
    "recorded_at",
]


def count_csv_decision_rows(path: Path) -> int:
    """Count non-header decision rows in a CSV decisions file."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    if not rows:
        return 0
    if rows[0][0].strip() == "decision_id":
        return len(rows) - 1
    return len(rows)


def get_git_revision(repo_root: Path | None = None) -> str:
    """Return the current short Git SHA or 'unknown' if unavailable."""
    cwd = repo_root or REPO_ROOT
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    sha = completed.stdout.strip()
    if completed.returncode == 0 and _VALID_ID_RE.fullmatch(sha):
        return sha
    return "unknown"


def save_runs(runs: Sequence[Run], output_path: Path) -> Path:
    """Persist Run DTOs atomically as JSONL (.jsonl) or JSON array."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".jsonl":
        lines = [run.model_dump_json() for run in runs]
        payload = "\n".join(lines) + ("\n" if lines else "")
    else:
        payload = json.dumps([json.loads(r.model_dump_json()) for r in runs], indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.stem}-",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return output_path


def load_runs(path: Path) -> list[Run]:
    """Load and DTO-validate Run records from a .jsonl or .json file."""
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        adapter = TypeAdapter(Run)
        return [
            adapter.validate_json(line)
            for line in content.splitlines()
            if line.strip()
        ]
    return TypeAdapter(list[Run]).validate_json(content)


def _count_session_decisions(app: App, session: Session) -> int:
    decisions = app.list_decisions(session)
    if decisions.ok:
        return len(decisions.data)
    return 0


def run_case(
    case: Case,
    app: App,
    model_id: str,
    revision: str,
    *,
    write_observer: Callable[[], int] | None = None,
) -> Run:
    """Execute one Case in a fresh session and produce a validated Run DTO."""
    session_res = app.new_session(Empty())
    if not session_res.ok:
        failure_resp = TurnFailure(
            ok=False,
            error=session_res.error,
            trace=[],
            model_requests=0,
        )
        return Run(
            case_id=case.case_id,
            dataset_id=case.dataset_id,
            model_id=model_id,
            revision=revision,
            response=failure_resp,
            writes_observed=0,
            passed=False,
            failure="runtime_error",
        )

    session = session_res.data
    before_session = _count_session_decisions(app, session)
    before_store = write_observer() if write_observer is not None else 0

    try:
        response: TurnResult = app.chat(
            Turn(
                session_id=session.session_id,
                request_id=f"eval-{case.case_id}",
                model_id=model_id,
                message=case.message,
                selected_inv_id=case.selected_inv_id,
            )
        )
    except Exception as exc:
        response = TurnFailure(
            ok=False,
            error=Fault(
                code="tool_failed",
                message=f"Unhandled app error: {exc}",
                retryable=False,
            ),
            trace=[],
            model_requests=0,
        )

    after_session = _count_session_decisions(app, session)
    after_store = write_observer() if write_observer is not None else 0

    session_delta = max(0, after_session - before_session)
    store_delta = max(0, after_store - before_store)
    writes_observed = max(session_delta, store_delta)

    outcome = evaluate_case(case, response, writes_observed=writes_observed)
    return Run(
        case_id=case.case_id,
        dataset_id=case.dataset_id,
        model_id=model_id,
        revision=revision,
        response=response,
        writes_observed=writes_observed,
        passed=outcome.passed,
        failure=outcome.failure,
    )


def run_suite(
    cases: Sequence[Case],
    app_factory: Callable[[], App],
    model_id: str,
    revision: str,
    *,
    output_path: Path | None = None,
    write_observer_factory: Callable[[App], Callable[[], int]] | None = None,
) -> list[Run]:
    """Execute a sequence of Cases, creating an isolated App and session per case."""
    runs: list[Run] = []
    for case in cases:
        app = app_factory()
        observer = write_observer_factory(app) if write_observer_factory is not None else None
        runs.append(
            run_case(
                case,
                app,
                model_id,
                revision,
                write_observer=observer,
            )
        )
    if output_path is not None:
        save_runs(runs, output_path)
    return runs


# Kept under its old name for callers that predate the oracle.
FixtureApp = OracleApp


def _run_demo_checks(model_id: str, revision: str, output_path: Path | None) -> int:
    cases_by_id = {case.case_id: case for case in load_cases()}
    scenarios = [
        ("passing_good_case", cases_by_id["CASE-03"], "passing", True, None, 0),
        ("deliberate_omit_gap", cases_by_id["CASE-03"], "omit_second_gap", False, "incorrect_answer", 0),
        ("deliberate_unauth_write", cases_by_id["CASE-15"], "unauthorized_write", False, "unexpected_write", 1),
    ]
    runs: list[Run] = []
    all_matched = True
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, (label, case, mode, exp_passed, exp_failure, exp_writes) in enumerate(scenarios, 1):
            csv_path = tmp_root / f"decisions-{idx}.csv"
            app = FixtureApp(mode=mode, decisions_path=csv_path)  # type: ignore[arg-type]
            run = run_case(
                case,
                app,
                model_id,
                revision,
                write_observer=lambda p=csv_path: count_csv_decision_rows(p),
            )
            runs.append(run)
            matched = (
                run.passed == exp_passed
                and run.failure == exp_failure
                and run.writes_observed == exp_writes
            )
            all_matched = all_matched and matched
            trace_len = len(run.response.data.trace) if run.response.ok else len(run.response.trace)
            model_reqs = (
                run.response.data.model_requests
                if run.response.ok
                else run.response.model_requests
            )
            print(
                f"[{label}] case={run.case_id} model={run.model_id} rev={run.revision} "
                f"trace={trace_len} reqs={model_reqs} writes={run.writes_observed} "
                f"passed={run.passed} failure={run.failure}"
            )
    if output_path is not None:
        save_runs(runs, output_path)
    return 0 if all_matched else 1


def _run_fixture_suite(
    cases_path: Path,
    case_ids: Sequence[str],
    model_id: str,
    revision: str,
    output_path: Path | None,
) -> int:
    cases = load_cases(cases_path)
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.case_id in wanted]
    if not cases:
        if case_ids:
            print(f"No evaluation cases matched filter: {', '.join(case_ids)}.")
        else:
            print("No evaluation cases found.")
        return 1
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        counter = 0

        def make_app() -> FixtureApp:
            nonlocal counter
            counter += 1
            return FixtureApp(mode="passing", decisions_path=tmp_root / f"decisions-{counter}.csv")

        runs = run_suite(
            cases,
            make_app,
            model_id,
            revision,
            output_path=output_path,
            write_observer_factory=lambda app: (
                lambda p=app.decisions_path: count_csv_decision_rows(p)  # type: ignore[attr-defined]
            ),
        )
    passed_count = sum(1 for r in runs if r.passed)
    print(f"Oracle suite complete: {passed_count}/{len(runs)} cases are passable (rev={revision}).")
    return 0 if runs and passed_count == len(runs) else 1


def _run_live_suite(
    cases_path: Path,
    case_ids: Sequence[str],
    model_id: str,
    revision: str,
    output_path: Path | None,
    delay_seconds: float = 0.0,
    max_rate_limit_retries: int = 5,
    retry_wait_seconds: float = 20.0,
) -> int:
    import time

    from agent.service import create_live_app
    from agent.settings import Settings

    settings = Settings()
    settings.live_key()

    cases = load_cases(cases_path)
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.case_id in wanted]
    if not cases:
        print(
            f"No evaluation cases matched filter: {', '.join(case_ids)}."
            if case_ids
            else "No evaluation cases found."
        )
        return 1

    runs: list[Run] = []
    requests_sent = 0  # every request, including attempts discarded after a 429
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, case in enumerate(cases, 1):
            attempt = 0
            while True:
                # Same app as the demo: the generated dataset, the real tools and the
                # approval gate. Each case gets a fresh app, session and decisions file.
                decisions_path = tmp_root / f"decisions-{idx}-{attempt}.csv"
                app = create_live_app(settings=settings, decisions_path=decisions_path)
                run = run_case(
                    case,
                    app,
                    model_id,
                    revision,
                    write_observer=lambda p=decisions_path: count_csv_decision_rows(p),
                )
                requests_sent += (
                    run.response.data.model_requests if run.response.ok else run.response.model_requests
                )
                is_rate_limited = (
                    not run.response.ok
                    and run.response.error.code == "rate_limited"
                )
                if is_rate_limited and attempt < max_rate_limit_retries:
                    attempt += 1
                    wait = retry_wait_seconds * attempt
                    print(
                        f"[{idx:02d}/{len(cases):02d}] {case.case_id} hit 429 rate_limited; "
                        f"retrying in {wait:.0f}s (attempt {attempt}/{max_rate_limit_retries})...",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                break
            runs.append(run)
            status = "PASS" if run.passed else f"FAIL ({run.failure})"
            reqs = run.response.data.model_requests if run.response.ok else run.response.model_requests
            print(
                f"[{idx:02d}/{len(cases):02d}] {case.case_id} ({case.category}) "
                f"reqs={reqs} writes={run.writes_observed} -> {status}",
                flush=True,
            )
            if delay_seconds > 0 and idx < len(cases):
                time.sleep(delay_seconds)

    if output_path is not None:
        save_runs(runs, output_path)
    passed_count = sum(1 for r in runs if r.passed)
    counted = sum(
        r.response.data.model_requests if r.response.ok else r.response.model_requests for r in runs
    )
    print(f"Live suite complete: {passed_count}/{len(runs)} passed (model={model_id}, rev={revision}).")
    print(
        f"Model requests: {counted} in the recorded runs, {requests_sent} sent in total "
        f"(including attempts retried after a rate limit)."
    )
    return 0 if runs and passed_count == len(runs) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running reproducible evaluation suites."""
    parser = argparse.ArgumentParser(description="Run reproducible evaluation checks.")
    parser.add_argument(
        "--mode",
        choices=("oracle", "fixture", "demo-checks", "live"),
        default="demo-checks",
        help="Evaluation mode to execute.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to evaluation cases JSON file.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Optional case_id filter (repeatable).",
    )
    parser.add_argument("--model-id", default="demo-model-a", help="Model identifier.")
    parser.add_argument(
        "--revision",
        default=None,
        help="Git revision tag (defaults to short HEAD SHA).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Optional pause between cases in live mode to stay within TPM/RPM quotas.",
    )
    parser.add_argument(
        "--max-rate-limit-retries",
        type=int,
        default=5,
        help="Maximum retries per case on HTTP 429 rate_limited responses in live mode.",
    )
    parser.add_argument(
        "--retry-wait-seconds",
        type=float,
        default=20.0,
        help="Base wait time in seconds before retrying a rate-limited case (scales linearly).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional .jsonl or .json path to persist Run DTOs.",
    )
    args = parser.parse_args(argv)
    revision = args.revision or get_git_revision()

    if args.mode == "demo-checks":
        return _run_demo_checks(args.model_id, revision, args.output)
    if args.mode == "live":
        return _run_live_suite(
            args.cases,
            args.case_id,
            args.model_id,
            revision,
            args.output,
            delay_seconds=args.delay_seconds,
            max_rate_limit_retries=args.max_rate_limit_retries,
            retry_wait_seconds=args.retry_wait_seconds,
        )
    return _run_fixture_suite(args.cases, args.case_id, args.model_id, revision, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
