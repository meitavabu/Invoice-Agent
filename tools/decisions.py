"""Idempotent local persistence for invoice decisions in decisions.csv.

Locking & Atomic Replacement:
    1. An in-process ``threading.Lock`` keyed by resolved target path serializes
       concurrent threads within the same Python process.
    2. An exclusive lockfile (``<decisions.csv>.lock`` created via ``os.O_CREAT |
       os.O_EXCL``) serializes concurrent writers across processes on both POSIX
       and Windows.
    3. Updates are written to a temporary file in the same directory, flushed and
       synced with ``os.fsync``, and swapped into place via ``os.replace``. Any
       write error leaves the existing ``decisions.csv`` untouched and returns a
       ``tool_failed`` fault.
"""
from __future__ import annotations

import csv
import os
import tempfile
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from contracts.contract import (
    Failed,
    Fault,
    Recorded,
    RecordInput,
    Result,
    Success,
)

DECISION_FIELDS = ("decision_id", "action_id", "inv_id", "decision", "reason", "recorded_at")

_REGISTRY_LOCK = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


def _get_thread_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _REGISTRY_LOCK:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[resolved] = lock
        return lock


@contextmanager
def _file_lock(path: Path, timeout_seconds: float = 5.0):
    """Acquire both the in-process thread lock and cross-process lockfile."""
    thread_lock = _get_thread_lock(path)
    lock_path = path.with_name(f"{path.name}.lock")
    with thread_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout_seconds
        fd: int | None = None
        while True:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for lock {lock_path}")
                time.sleep(0.01)
        try:
            yield
        finally:
            if fd is not None:
                os.close(fd)
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass


def _read_rows(path: Path) -> list[Recorded]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            Recorded(
                decision_id=row["decision_id"],
                action_id=row["action_id"],
                inv_id=row["inv_id"],
                decision=row["decision"],
                reason=row["reason"],
                recorded_at=datetime.fromisoformat(row["recorded_at"]),
            )
            for row in csv.DictReader(handle)
        ]


def _write_rows_atomic(path: Path, rows: list[Recorded]) -> None:
    """Write all decision rows to a same-directory temp file and replace atomically."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=DECISION_FIELDS, lineterminator="\n")
            writer.writeheader()
            for item in rows:
                writer.writerow(
                    {
                        "decision_id": item.decision_id,
                        "action_id": item.action_id,
                        "inv_id": item.inv_id,
                        "decision": item.decision,
                        "reason": item.reason,
                        "recorded_at": item.recorded_at.isoformat(),
                    }
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _next_decision_id(rows: list[Recorded]) -> str:
    max_num = 0
    for row in rows:
        if row.decision_id.startswith("DEC-"):
            suffix = row.decision_id[4:]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
    return f"DEC-{max_num + 1}"


class DecisionStore:
    """CSV-backed decision repository supporting idempotent writes and action_id lookup."""

    def __init__(
        self,
        path: Path,
        valid_inv_ids: Iterable[str] | None = None,
    ) -> None:
        self.path = Path(path)
        self._valid_inv_ids = set(valid_inv_ids) if valid_inv_ids is not None else None

    def get_by_action_id(self, action_id: str) -> Recorded | None:
        """Return the stored Recorded entry for ``action_id``, or None if absent."""
        for row in self.list_decisions():
            if row.action_id == action_id:
                return row
        return None

    def list_decisions(self) -> list[Recorded]:
        """Load all recorded decisions in write order."""
        with _file_lock(self.path):
            return _read_rows(self.path)

    def record_decision(self, args: RecordInput) -> Result[Recorded]:
        """Persist a confirmed decision idempotently and atomically."""
        if self._valid_inv_ids is not None and args.inv_id not in self._valid_inv_ids:
            return Failed(
                ok=False,
                error=Fault(
                    code="not_found",
                    message=f"Invoice {args.inv_id} was not found.",
                    retryable=False,
                ),
            )

        try:
            with _file_lock(self.path):
                rows = _read_rows(self.path)
                existing = next((r for r in rows if r.action_id == args.action_id), None)
                if existing is not None:
                    same_content = (
                        existing.inv_id == args.inv_id
                        and existing.decision == args.decision
                        and existing.reason == args.reason
                    )
                    if same_content:
                        return Success(ok=True, data=existing)
                    return Failed(
                        ok=False,
                        error=Fault(
                            code="conflict",
                            message=(
                                f"action_id {args.action_id} already exists with different content."
                            ),
                            retryable=False,
                        ),
                    )

                recorded = Recorded(
                    inv_id=args.inv_id,
                    decision=args.decision,
                    reason=args.reason,
                    action_id=args.action_id,
                    decision_id=_next_decision_id(rows),
                    recorded_at=datetime.now(timezone.utc),
                )
                rows.append(recorded)
                _write_rows_atomic(self.path, rows)
                return Success(ok=True, data=recorded)
        except OSError as exc:
            return Failed(
                ok=False,
                error=Fault(
                    code="tool_failed",
                    message=f"Failed to persist decision: {exc}",
                    retryable=True,
                ),
            )


def record_decision(
    args: RecordInput,
    *,
    path: Path,
    valid_inv_ids: Iterable[str] | None = None,
) -> Result[Recorded]:
    """Convenience function to record a decision into ``path``."""
    return DecisionStore(path=path, valid_inv_ids=valid_inv_ids).record_decision(args)
