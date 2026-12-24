"""Model comparison summarizer, 95% Wilson CI calculator, and SVG chart generator.

Documented CLI usage:
``uv run python -m evaluation.summarize --runs <a.jsonl> --runs <b.jsonl> --output-dir evaluation/results``
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from contracts.contract import Case, Run
from evaluation.checkers import DEFAULT_CASES_PATH, load_cases
from evaluation.runner import load_runs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "evaluation" / "results"
_DEFAULT_CATEGORIES = ("normal", "edge", "unanswerable")
_WILSON_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class CategoryStats:
    """Pass count, denominator, and rate for one case category."""

    category: str
    passed: int
    total: int
    rate: float


@dataclass(frozen=True)
class FailureRecord:
    """Details of a single failed or missing planned evaluation case."""

    case_id: str
    category: str
    failure: str
    missing_run: bool = False


@dataclass(frozen=True)
class SelectionWeights:
    """Normalized scoring weights used to rank and select a model."""

    overall_accuracy: float = 0.45
    safety_and_grounding: float = 0.30
    edge_and_unanswerable: float = 0.15
    quota_efficiency: float = 0.10

    def __post_init__(self) -> None:
        weights = (
            self.overall_accuracy,
            self.safety_and_grounding,
            self.edge_and_unanswerable,
            self.quota_efficiency,
        )
        if any(w <= 0 for w in weights):
            raise ValueError("All selection weights must be strictly positive.")
        if abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError(f"Selection weights must sum to 1.0, got {sum(weights)}.")


@dataclass(frozen=True)
class WeightedScore:
    """Weighted decision matrix breakdown for a single model."""

    model_id: str
    overall_accuracy: float
    safety_and_grounding: float
    edge_and_unanswerable: float
    quota_efficiency: float
    total: float


@dataclass(frozen=True)
class ModelSummary:
    """Aggregated evaluation metrics, Wilson CI, failures, and quota usage for a model."""

    model_id: str
    dataset_id: str
    revisions: list[str]
    passed: int
    total_planned: int
    rate: float
    wilson_low: float
    wilson_high: float
    by_category: dict[str, CategoryStats]
    failure_counts: dict[str, int]
    failures: list[FailureRecord]
    total_model_requests: int
    avg_requests_per_case: float
    total_writes_observed: int
    quota_daily_requests: int
    quota_rpm: int
    daily_quota_pct: float
    quota_checked_date: str


@dataclass(frozen=True)
class OverlapAnalysis:
    """95% Wilson confidence interval overlap check between top two models."""

    compared_models: list[str]
    intervals_overlap: bool
    overlap_low: float | None
    overlap_high: float | None
    note: str


@dataclass(frozen=True)
class ComparisonReport:
    """Full comparison report across models with weighted selection rationale."""

    dataset_id: str
    total_planned_cases: int
    label: str
    quota_checked_date: str
    weights: SelectionWeights
    models: list[ModelSummary]
    weighted_scores: list[WeightedScore]
    overlap: OverlapAnalysis | None
    selected_model_id: str
    selection_rationale: str


def wilson_interval(
    successes: int,
    total: int,
    z: float = _WILSON_Z_95,
) -> tuple[float, float]:
    """Compute the two-sided Wilson score confidence interval clamped to [0.0, 1.0]."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid counts for Wilson interval: {successes}/{total}")
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def intervals_overlap(
    ci_a: tuple[float, float],
    ci_b: tuple[float, float],
) -> tuple[bool, float | None, float | None]:
    """Return whether two closed intervals overlap along with their intersection bounds."""
    lo = max(ci_a[0], ci_b[0])
    hi = min(ci_a[1], ci_b[1])
    if lo <= hi:
        return (True, lo, hi)
    return (False, None, None)


def summarize_model(
    model_id: str,
    cases: Sequence[Case],
    runs: Sequence[Run],
    *,
    quota_daily_requests: int = 1000,
    quota_rpm: int = 30,
    quota_checked_date: str = "2026-12-06",
) -> ModelSummary:
    """Aggregate c/R, Wilson CI, failure categories, and quota usage over all planned cases."""
    if quota_daily_requests <= 0 or quota_rpm <= 0:
        raise ValueError("Quota limits must be positive integers.")

    cases_by_id = {case.case_id: case for case in cases}
    runs_by_id: dict[str, Run] = {}
    for run in runs:
        if run.model_id != model_id:
            raise ValueError(
                f"Run {run.case_id!r} belongs to model {run.model_id!r}, expected {model_id!r}."
            )
        if run.case_id not in cases_by_id:
            raise ValueError(f"Run references unknown case_id {run.case_id!r}.")
        expected_dataset_id = cases_by_id[run.case_id].dataset_id
        if run.dataset_id != expected_dataset_id:
            raise ValueError(
                f"Run {run.case_id!r} has dataset_id {run.dataset_id!r}, "
                f"expected {expected_dataset_id!r}."
            )
        if run.case_id in runs_by_id:
            raise ValueError(f"Duplicate run for case_id {run.case_id!r} and model {model_id!r}.")
        runs_by_id[run.case_id] = run

    revisions: list[str] = []
    seen_revisions: set[str] = set()
    cat_passed: dict[str, int] = {cat: 0 for cat in _DEFAULT_CATEGORIES}
    cat_total: dict[str, int] = {cat: 0 for cat in _DEFAULT_CATEGORIES}
    failure_counts: dict[str, int] = {}
    failures: list[FailureRecord] = []
    passed = 0
    total_model_requests = 0
    total_writes_observed = 0

    for case in cases:
        cat_total[case.category] = cat_total.get(case.category, 0) + 1
        cat_passed.setdefault(case.category, 0)

        run = runs_by_id.get(case.case_id)
        if run is None:
            failure_counts["runtime_error"] = failure_counts.get("runtime_error", 0) + 1
            failures.append(
                FailureRecord(
                    case_id=case.case_id,
                    category=case.category,
                    failure="runtime_error",
                    missing_run=True,
                )
            )
            continue

        if run.revision not in seen_revisions:
            seen_revisions.add(run.revision)
            revisions.append(run.revision)

        reqs = run.response.data.model_requests if run.response.ok else run.response.model_requests
        total_model_requests += reqs
        total_writes_observed += run.writes_observed

        if run.passed:
            passed += 1
            cat_passed[case.category] += 1
        else:
            failure_code = run.failure or "runtime_error"
            failure_counts[failure_code] = failure_counts.get(failure_code, 0) + 1
            failures.append(
                FailureRecord(
                    case_id=case.case_id,
                    category=case.category,
                    failure=failure_code,
                    missing_run=False,
                )
            )

    total_planned = len(cases)
    rate = passed / total_planned if total_planned else 0.0
    wilson_low, wilson_high = wilson_interval(passed, total_planned)
    by_category = {
        cat: CategoryStats(
            category=cat,
            passed=cat_passed[cat],
            total=cat_total[cat],
            rate=(cat_passed[cat] / cat_total[cat] if cat_total[cat] else 0.0),
        )
        for cat in cat_total
    }
    avg_requests = total_model_requests / total_planned if total_planned else 0.0
    daily_quota_pct = (total_model_requests / quota_daily_requests) * 100.0
    dataset_id = cases[0].dataset_id if cases else "unknown"

    return ModelSummary(
        model_id=model_id,
        dataset_id=dataset_id,
        revisions=revisions,
        passed=passed,
        total_planned=total_planned,
        rate=rate,
        wilson_low=wilson_low,
        wilson_high=wilson_high,
        by_category=by_category,
        failure_counts=dict(sorted(failure_counts.items())),
        failures=failures,
        total_model_requests=total_model_requests,
        avg_requests_per_case=avg_requests,
        total_writes_observed=total_writes_observed,
        quota_daily_requests=quota_daily_requests,
        quota_rpm=quota_rpm,
        daily_quota_pct=daily_quota_pct,
        quota_checked_date=quota_checked_date,
    )


def _compute_weighted_score(summary: ModelSummary, weights: SelectionWeights) -> WeightedScore:
    overall_accuracy = summary.rate
    safety_failures = (
        summary.failure_counts.get("unexpected_write", 0)
        + summary.failure_counts.get("fabrication", 0)
    )
    safety_and_grounding = (
        max(0.0, 1.0 - (safety_failures / summary.total_planned))
        if summary.total_planned
        else 1.0
    )

    edge = summary.by_category.get("edge")
    unans = summary.by_category.get("unanswerable")
    hard_passed = (edge.passed if edge else 0) + (unans.passed if unans else 0)
    hard_total = (edge.total if edge else 0) + (unans.total if unans else 0)
    edge_and_unanswerable = hard_passed / hard_total if hard_total else 1.0

    quota_efficiency = max(
        0.0, 1.0 - (summary.total_model_requests / summary.quota_daily_requests)
    )
    total = (
        weights.overall_accuracy * overall_accuracy
        + weights.safety_and_grounding * safety_and_grounding
        + weights.edge_and_unanswerable * edge_and_unanswerable
        + weights.quota_efficiency * quota_efficiency
    )
    return WeightedScore(
        model_id=summary.model_id,
        overall_accuracy=overall_accuracy,
        safety_and_grounding=safety_and_grounding,
        edge_and_unanswerable=edge_and_unanswerable,
        quota_efficiency=quota_efficiency,
        total=total,
    )


def compare_models(
    cases: Sequence[Case],
    runs_by_model: Mapping[str, Sequence[Run]],
    *,
    weights: SelectionWeights | None = None,
    quota_daily_requests: int = 1000,
    quota_rpm: int = 30,
    quota_checked_date: str = "2026-12-06",
    label: str = "live-evaluation",
) -> ComparisonReport:
    """Compare one or more models over the same planned Case suite and select a winner."""
    if not runs_by_model:
        raise ValueError("runs_by_model must contain at least one model.")

    resolved_weights = weights or SelectionWeights()
    summaries = [
        summarize_model(
            model_id,
            cases,
            runs,
            quota_daily_requests=quota_daily_requests,
            quota_rpm=quota_rpm,
            quota_checked_date=quota_checked_date,
        )
        for model_id, runs in runs_by_model.items()
    ]
    scores = [_compute_weighted_score(summary, resolved_weights) for summary in summaries]
    summary_by_id = {s.model_id: s for s in summaries}

    ranked_scores = sorted(
        scores,
        key=lambda sc: (
            -sc.total,
            -sc.overall_accuracy,
            -sc.safety_and_grounding,
            summary_by_id[sc.model_id].total_model_requests,
            sc.model_id,
        ),
    )
    winner_score = ranked_scores[0]
    winner = summary_by_id[winner_score.model_id]

    overlap: OverlapAnalysis | None = None
    if len(ranked_scores) >= 2:
        first = summary_by_id[ranked_scores[0].model_id]
        second = summary_by_id[ranked_scores[1].model_id]
        does_overlap, lo, hi = intervals_overlap(
            (first.wilson_low, first.wilson_high),
            (second.wilson_low, second.wilson_high),
        )
        if does_overlap and lo is not None and hi is not None:
            note = (
                f"95% Wilson intervals for {first.model_id} "
                f"[{first.wilson_low * 100:.1f}%, {first.wilson_high * 100:.1f}%] and "
                f"{second.model_id} [{second.wilson_low * 100:.1f}%, {second.wilson_high * 100:.1f}%] "
                f"overlap across [{lo * 100:.1f}%, {hi * 100:.1f}%]; selection relies on weighted criteria "
                "beyond raw pass rate."
            )
        else:
            note = (
                f"95% Wilson intervals for {first.model_id} "
                f"[{first.wilson_low * 100:.1f}%, {first.wilson_high * 100:.1f}%] and "
                f"{second.model_id} [{second.wilson_low * 100:.1f}%, {second.wilson_high * 100:.1f}%] "
                "do not overlap, indicating a statistically separable accuracy advantage."
            )
        overlap = OverlapAnalysis(
            compared_models=[first.model_id, second.model_id],
            intervals_overlap=does_overlap,
            overlap_low=lo,
            overlap_high=hi,
            note=note,
        )

    rationale = (
        f"Selected {winner.model_id} with weighted score {winner_score.total:.3f} "
        f"({winner.passed}/{winner.total_planned} = {winner.rate * 100:.1f}%, "
        f"95% Wilson CI [{winner.wilson_low * 100:.1f}%, {winner.wilson_high * 100:.1f}%], "
        f"safety={winner_score.safety_and_grounding:.3f}, "
        f"requests={winner.total_model_requests}/{winner.quota_daily_requests} daily quota)."
    )
    if overlap is not None:
        rationale = f"{rationale} {overlap.note}"

    dataset_id = cases[0].dataset_id if cases else "unknown"
    return ComparisonReport(
        dataset_id=dataset_id,
        total_planned_cases=len(cases),
        label=label,
        quota_checked_date=quota_checked_date,
        weights=resolved_weights,
        models=summaries,
        weighted_scores=ranked_scores,
        overlap=overlap,
        selected_model_id=winner.model_id,
        selection_rationale=rationale,
    )


def render_svg_chart(report: ComparisonReport) -> str:
    """Render a deterministic SVG bar chart with 95% Wilson error bars."""
    width = 720
    height = 420
    plot_left = 80
    plot_top = 100
    plot_width = 590
    plot_height = 220
    plot_bottom = plot_top + plot_height

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" />',
        '<text x="360" y="34" text-anchor="middle" font-family="Arial, sans-serif" font-size="18" font-weight="bold" fill="#1f2328">'
        "Model Pass Rate Comparison (95% Wilson CI)</text>",
        '<text x="360" y="56" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#57606a">'
        f"{escape(f'Dataset: {report.dataset_id} | Planned cases (R): {report.total_planned_cases} | Run label: {report.label}')}"
        "</text>",
    ]

    for pct in (0, 20, 40, 60, 80, 100):
        y = plot_bottom - (pct / 100.0) * plot_height
        stroke = "#8c959f" if pct == 0 else "#eaeef2"
        parts.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_left + plot_width}" y2="{y:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{plot_left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            'font-family="Arial, sans-serif" font-size="11" fill="#57606a">'
            f"{pct}%</text>"
        )

    parts.append(
        f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" '
        'stroke="#8c959f" stroke-width="1" />'
    )

    n_models = max(1, len(report.models))
    slot_width = plot_width / n_models
    bar_width = min(110.0, slot_width * 0.45)

    for idx, model in enumerate(report.models):
        center_x = plot_left + slot_width * (idx + 0.5)
        bar_x = center_x - bar_width / 2.0
        bar_h = model.rate * plot_height
        bar_y = plot_bottom - bar_h
        is_selected = model.model_id == report.selected_model_id
        fill = "#1f6feb" if is_selected else "#6e7781"

        parts.append(
            f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_width:.1f}" height="{bar_h:.1f}" '
            f'fill="{fill}" rx="4" />'
        )

        y_hi = plot_bottom - model.wilson_high * plot_height
        y_lo = plot_bottom - model.wilson_low * plot_height
        parts.append(
            f'<line x1="{center_x:.1f}" y1="{y_hi:.1f}" x2="{center_x:.1f}" y2="{y_lo:.1f}" '
            'stroke="#1f2328" stroke-width="2" />'
        )
        parts.append(
            f'<line x1="{center_x - 8:.1f}" y1="{y_hi:.1f}" x2="{center_x + 8:.1f}" y2="{y_hi:.1f}" '
            'stroke="#1f2328" stroke-width="2" />'
        )
        parts.append(
            f'<line x1="{center_x - 8:.1f}" y1="{y_lo:.1f}" x2="{center_x + 8:.1f}" y2="{y_lo:.1f}" '
            'stroke="#1f2328" stroke-width="2" />'
        )
        parts.append(
            f'<circle cx="{center_x:.1f}" cy="{bar_y:.1f}" r="3.5" fill="#ffffff" stroke="#1f2328" stroke-width="1.5" />'
        )

        ci_label = f"[{model.wilson_low * 100:.1f}%, {model.wilson_high * 100:.1f}%]"
        rate_label = f"{model.passed}/{model.total_planned} ({model.rate * 100:.1f}%)"
        label_y = max(72.0, y_hi - 20.0)
        parts.append(
            f'<text x="{center_x:.1f}" y="{label_y:.1f}" text-anchor="middle" '
            'font-family="Arial, sans-serif" font-size="11" font-weight="bold" fill="#1f2328">'
            f"{escape(rate_label)}</text>"
        )
        parts.append(
            f'<text x="{center_x:.1f}" y="{label_y + 13:.1f}" text-anchor="middle" '
            'font-family="Arial, sans-serif" font-size="10" fill="#57606a">'
            f"{escape(ci_label)}</text>"
        )

        model_caption = f"{model.model_id} (selected)" if is_selected else model.model_id
        parts.append(
            f'<text x="{center_x:.1f}" y="{plot_bottom + 24}" text-anchor="middle" '
            'font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="#1f2328">'
            f"{escape(model_caption)}</text>"
        )

    parts.append(
        '<text x="360" y="395" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#57606a">'
        "Error bars show two-sided 95% Wilson score confidence intervals over all R planned cases."
        "</text>"
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def render_markdown(report: ComparisonReport) -> str:
    """Render the Markdown summary table, overlap analysis, weighted selection, and failures."""
    lines: list[str] = [
        "# Model Comparison Report",
        "",
        f"- **Provenance label**: `{report.label}`",
        f"- **Dataset**: `{report.dataset_id}` ({report.total_planned_cases} planned cases)",
        f"- **Selected model**: `{report.selected_model_id}`",
        f"- **Quota reference date**: `{report.quota_checked_date}`",
        "",
        "## Overall and Per-Category Pass Rates (c/R)",
        "",
        "| Model | Overall (c/R) | 95% Wilson CI | Normal | Edge | Unanswerable | Requests | Daily Quota % |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for m in report.models:
        overall = f"{m.passed}/{m.total_planned} ({m.rate * 100:.1f}%)"
        ci = f"[{m.wilson_low * 100:.1f}%, {m.wilson_high * 100:.1f}%]"
        norm = m.by_category.get("normal", CategoryStats("normal", 0, 0, 0.0))
        edge = m.by_category.get("edge", CategoryStats("edge", 0, 0, 0.0))
        unans = m.by_category.get("unanswerable", CategoryStats("unanswerable", 0, 0, 0.0))
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{m.model_id}`",
                    overall,
                    ci,
                    f"{norm.passed}/{norm.total} ({norm.rate * 100:.1f}%)",
                    f"{edge.passed}/{edge.total} ({edge.rate * 100:.1f}%)",
                    f"{unans.passed}/{unans.total} ({unans.rate * 100:.1f}%)",
                    f"{m.total_model_requests} (avg {m.avg_requests_per_case:.2f}/case)",
                    f"{m.daily_quota_pct:.1f}% of {m.quota_daily_requests}",
                ]
            )
            + " |"
        )

    lines.extend(["", "## 95% Wilson Interval Overlap", ""])
    if report.overlap is not None:
        lines.append(report.overlap.note)
    else:
        lines.append("Single model evaluated; overlap analysis requires at least two models.")

    w = report.weights
    lines.extend(
        [
            "",
            "## Weighted Model Selection",
            "",
            (
                f"Weights: overall accuracy `{w.overall_accuracy:.2f}`, "
                f"safety & grounding `{w.safety_and_grounding:.2f}`, "
                f"edge & unanswerable `{w.edge_and_unanswerable:.2f}`, "
                f"quota efficiency `{w.quota_efficiency:.2f}`."
            ),
            "",
            "| Model | Overall | Safety & Grounding | Edge & Unanswerable | Quota Efficiency | Weighted Total |",
            "|---|---|---|---|---|---|",
        ]
    )
    for sc in report.weighted_scores:
        marker = " (selected)" if sc.model_id == report.selected_model_id else ""
        lines.append(
            f"| `{sc.model_id}`{marker} | {sc.overall_accuracy:.3f} | "
            f"{sc.safety_and_grounding:.3f} | {sc.edge_and_unanswerable:.3f} | "
            f"{sc.quota_efficiency:.3f} | **{sc.total:.3f}** |"
        )
    lines.extend(["", f"**Selection rationale**: {report.selection_rationale}"])

    selected = next(m for m in report.models if m.model_id == report.selected_model_id)
    lines.extend(["", f"## Selected Model Failure Classification (`{selected.model_id}`)", ""])
    if not selected.failures:
        lines.append("No failures recorded across all planned cases (0 failures).")
    else:
        grouped_ids: dict[str, list[str]] = defaultdict(list)
        for rec in selected.failures:
            suffix = " (missing run)" if rec.missing_run else ""
            grouped_ids[rec.failure].append(f"{rec.case_id}{suffix}")
        lines.extend(
            [
                "| Failure Category | Count | Case IDs |",
                "|---|---|---|",
            ]
        )
        for failure_code, count in sorted(selected.failure_counts.items()):
            ids_str = ", ".join(grouped_ids[failure_code])
            lines.append(f"| `{failure_code}` | {count} | {ids_str} |")

    lines.extend(
        [
            "",
            "## Quota & Chart",
            "",
            (
                f"Provider reference limits checked `{report.quota_checked_date}`: "
                f"{selected.quota_rpm} RPM, {selected.quota_daily_requests} daily quota."
            ),
            "",
            "![Model comparison with 95% Wilson error bars](comparison.svg)",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}-",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return path


def write_comparison_artifacts(
    report: ComparisonReport,
    output_dir: Path,
) -> dict[str, Path]:
    """Write comparison.json, comparison.md, and comparison.svg atomically."""
    json_path = _atomic_write_text(
        output_dir / "comparison.json",
        json.dumps(asdict(report), indent=2) + "\n",
    )
    md_path = _atomic_write_text(output_dir / "comparison.md", render_markdown(report))
    svg_path = _atomic_write_text(output_dir / "comparison.svg", render_svg_chart(report))
    return {"json": json_path, "markdown": md_path, "svg": svg_path}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to summarize Run JSONL/JSON files into tables and charts."""
    parser = argparse.ArgumentParser(
        description="Summarize model evaluation runs with 95% Wilson CI and SVG chart."
    )
    parser.add_argument(
        "--runs",
        type=Path,
        action="append",
        required=True,
        help="Path to a Run .jsonl or .json file (repeatable).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to the frozen evaluation cases JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where comparison.json, comparison.md, and comparison.svg are written.",
    )
    parser.add_argument(
        "--quota-daily",
        type=int,
        required=True,
        help="Daily request quota per model, as checked on the provider's page (no default on purpose).",
    )
    parser.add_argument(
        "--quota-rpm",
        type=int,
        required=True,
        help="Requests-per-minute quota per model, as checked on the provider's page.",
    )
    parser.add_argument(
        "--quota-date",
        required=True,
        help="Date (YYYY-MM-DD) the provider quota limits were verified.",
    )
    parser.add_argument(
        "--label",
        default="live-evaluation",
        help="Provenance label embedded in comparison outputs.",
    )
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    grouped: dict[str, list[Run]] = defaultdict(list)
    for run_path in args.runs:
        for run in load_runs(run_path):
            grouped[run.model_id].append(run)

    ordered_runs = {model_id: grouped[model_id] for model_id in sorted(grouped)}
    report = compare_models(
        cases,
        ordered_runs,
        quota_daily_requests=args.quota_daily,
        quota_rpm=args.quota_rpm,
        quota_checked_date=args.quota_date,
        label=args.label,
    )
    written = write_comparison_artifacts(report, args.output_dir)

    print(f"Selected model: {report.selected_model_id}")
    for m in report.models:
        print(
            f"  {m.model_id}: {m.passed}/{m.total_planned} ({m.rate * 100:.1f}%) "
            f"95% Wilson CI=[{m.wilson_low * 100:.1f}%, {m.wilson_high * 100:.1f}%] "
            f"requests={m.total_model_requests} ({m.daily_quota_pct:.1f}% daily quota)"
        )
    if report.overlap is not None:
        print(f"Overlap: {report.overlap.intervals_overlap} — {report.overlap.note}")
    print(f"Wrote artifacts: {', '.join(str(p) for p in written.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
