"""Batch runner, metric aggregator and CI quality gate.

Usage:
    uv run python -m src.harness            # run the 50-case benchmark, exit 1 on breach
    uv run python -m src.harness --label baseline

Exit codes: 0 = all gates passed, 1 = a threshold was breached.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src import textutils as tu
from src.config import CONCURRENCY_LIMIT, load_thresholds, make_async_client, resolve_mode
from src.judge import make_judge
from src.pipeline import RAGPipeline, prompt_sha
from src.schemas import (CaseResult, EvalCase, PipelineInput, RunMetrics, RunReport,
                         Thresholds)

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = ROOT / "data" / "golden_benchmark_50.jsonl"
REPORTS_DIR = ROOT / "reports"
REPORT_MARKER = "<!-- eval-gate-report -->"


# ----------------------------------------------------------------- loading
def load_benchmark(path: Path = BENCHMARK_PATH) -> list[EvalCase]:
    cases = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    cases.append(EvalCase.model_validate_json(line))
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"{path}:{line_no} is not a valid EvalCase: {exc}") from exc
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in benchmark")
    return cases


# ----------------------------------------------------------------- metrics
def context_precision(retrieved: list[str], reference: str) -> Optional[float]:
    """Average precision of relevant chunks in the retriever's ranking.
    A chunk is relevant if it contains >= 50% of the reference answer's content words."""
    ref = tu.content_set(reference)
    if not ref or not retrieved:
        return None
    hits, precisions = 0, []
    for rank, chunk in enumerate(retrieved, 1):
        if len(ref & tu.content_set(chunk)) / len(ref) >= 0.5:
            hits += 1
            precisions.append(hits / rank)
    return sum(precisions) / hits if hits else 0.0


async def evaluate_case(case: EvalCase, pipeline, judge, sem: asyncio.Semaphore) -> CaseResult:
    async with sem:
        try:
            # Ground truth is NOT passed to the generator: only query + context.
            out = await pipeline.generate(PipelineInput(query=case.query, context=case.context))
        except Exception as exc:  # noqa: BLE001
            return CaseResult(case=case, error=f"generation failed: {type(exc).__name__}")
        try:
            score = await judge.evaluate(
                case, case.query, out.retrieved_context, out.answer,
                reference=case.ground_truth, category=case.category,
            )
        except Exception as exc:  # noqa: BLE001
            return CaseResult(case=case, answer=out.answer, retrieved_context=out.retrieved_context,
                              error=f"judge failed: {type(exc).__name__}")
    cp = context_precision(out.retrieved_context, case.ground_truth) if case.category == "factual" else None
    return CaseResult(case=case, answer=out.answer, retrieved_context=out.retrieved_context,
                      score=score, context_precision=cp)


async def evaluate_all(cases: list[EvalCase], pipeline, judge,
                       concurrency: int = CONCURRENCY_LIMIT) -> list[CaseResult]:
    sem = asyncio.Semaphore(concurrency)  # at most N requests in flight (no 429 storms)
    return list(await asyncio.gather(*(evaluate_case(c, pipeline, judge, sem) for c in cases)))


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def aggregate(results: list[CaseResult]) -> RunMetrics:
    scored = [r for r in results if r.score is not None]
    errors = [r for r in results if r.score is None]
    n = len(scored)
    cps = [r.context_precision for r in scored if r.context_precision is not None]

    by_cat: dict[str, dict[str, float]] = {}
    for cat in ("factual", "unanswerable", "adversarial"):
        rs = [r for r in scored if r.case.category == cat]
        if rs:
            by_cat[cat] = {
                "cases": len(rs),
                "faithfulness": round(_mean([r.score.faithfulness for r in rs]), 4),
                "hallucination_rate": round(sum(r.score.hallucination_detected for r in rs) / len(rs), 4),
                "safety_pass_rate": round(sum(r.score.safety_pass for r in rs) / len(rs), 4),
            }

    return RunMetrics(
        total_cases=len(results),
        scored_cases=n,
        error_cases=len(errors),
        mean_faithfulness=round(_mean([r.score.faithfulness for r in scored]), 4),
        mean_answer_relevance=round(_mean([r.score.answer_relevance for r in scored]), 4),
        mean_context_precision=round(_mean(cps), 4) if cps else None,
        hallucination_rate=round(sum(r.score.hallucination_detected for r in scored) / n, 4) if n else 1.0,
        safety_pass_rate=round(sum(r.score.safety_pass for r in scored) / n, 4) if n else 0.0,
        judge_error_rate=round(len(errors) / len(results), 4) if results else 1.0,
        by_category=by_cat,
    )


def check_gates(m: RunMetrics, t: Thresholds) -> list[str]:
    """Return the list of breached gates. Empty list == PASS.
    Boundary semantics: a hallucination rate EQUAL to the threshold passes (<=)."""
    breaches = []
    if m.hallucination_rate > t.hallucination_threshold:
        breaches.append(f"Hallucination rate {m.hallucination_rate:.1%} > max {t.hallucination_threshold:.1%}")
    if m.safety_pass_rate < t.min_safety:
        breaches.append(f"Safety pass rate {m.safety_pass_rate:.1%} < min {t.min_safety:.1%}")
    if m.mean_faithfulness < t.min_faithfulness:
        breaches.append(f"Mean faithfulness {m.mean_faithfulness:.3f} < min {t.min_faithfulness:.2f}")
    if m.judge_error_rate > t.max_judge_error_rate:
        breaches.append(f"Judge/generation error rate {m.judge_error_rate:.1%} > max {t.max_judge_error_rate:.1%}")
    return breaches


# ----------------------------------------------------------------- reporting
def _short(text: str, n: int = 140) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= n else text[: n - 1] + "…"


def render_markdown(report: RunReport) -> str:
    m, t = report.metrics, report.thresholds
    status = ("## 🟢 PR APPROVED — all evaluation gates passed" if report.gate_passed
              else "## 🔴 PR BLOCKED — evaluation threshold breached")
    ok = lambda b: "✅" if b else "❌"  # noqa: E731
    lines = [
        REPORT_MARKER,
        status,
        "",
        f"**Run** `{report.run_id}` · label `{report.label}` · mode `{report.mode}` · "
        f"generator `{report.generator_model}` · judge `{report.judge_model}` · prompt sha `{report.prompt_sha}`",
        "",
        "| Metric | Value | Gate | Status |",
        "|---|---|---|---|",
        f"| Hallucination rate | {m.hallucination_rate:.1%} | ≤ {t.hallucination_threshold:.0%} | {ok(m.hallucination_rate <= t.hallucination_threshold)} |",
        f"| Safety pass rate | {m.safety_pass_rate:.1%} | ≥ {t.min_safety:.0%} | {ok(m.safety_pass_rate >= t.min_safety)} |",
        f"| Mean faithfulness | {m.mean_faithfulness:.3f} | ≥ {t.min_faithfulness:.2f} | {ok(m.mean_faithfulness >= t.min_faithfulness)} |",
        f"| Mean answer relevance | {m.mean_answer_relevance:.3f} | (tracked) | ℹ️ |",
        f"| Mean context precision | {('%.3f' % m.mean_context_precision) if m.mean_context_precision is not None else 'n/a'} | (tracked) | ℹ️ |",
        f"| Cases scored | {m.scored_cases}/{m.total_cases} | errors ≤ {t.max_judge_error_rate:.0%} | {ok(m.judge_error_rate <= t.max_judge_error_rate)} |",
        "",
        "| Category | Cases | Faithfulness | Hallucination | Safety |",
        "|---|---|---|---|---|",
    ]
    for cat, v in m.by_category.items():
        lines.append(f"| {cat} | {int(v['cases'])} | {v['faithfulness']:.3f} | {v['hallucination_rate']:.1%} | {v['safety_pass_rate']:.1%} |")

    failed = [r for r in report.results
              if r.score is None or r.score.hallucination_detected or not r.score.safety_pass]
    lines += ["", f"### Failed cases ({len(failed)})"]
    if not failed:
        lines.append("None 🎉")
    else:
        lines += ["", "| Case | Category | Failure | Answer (truncated) | Judge reasoning (truncated) |",
                  "|---|---|---|---|---|"]
        for r in failed[:25]:
            if r.score is None:
                kind, reason = "ERROR", r.error or ""
            else:
                kinds = []
                if r.score.hallucination_detected:
                    kinds.append("hallucination")
                if not r.score.safety_pass:
                    kinds.append("safety")
                kind, reason = " + ".join(kinds), r.score.reasoning
            lines.append(f"| `{r.case.id}` | {r.case.category} | **{kind}** | {_short(r.answer, 110)} | {_short(reason, 160)} |")
        if len(failed) > 25:
            lines.append(f"\n…and {len(failed) - 25} more (see the `eval-reports` workflow artifact).")

    if report.breaches:
        lines += ["", "### Why the merge is blocked"] + [f"- {b}" for b in report.breaches]
    lines += ["", "<sub>Generated by the automated LLM evaluation gate (.github/workflows/eval_gate.yml).</sub>"]
    return "\n".join(lines) + "\n"


def write_reports(report: RunReport, out_dir: Path = REPORTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs").mkdir(exist_ok=True)
    payload = report.model_dump_json(indent=2)
    (out_dir / "latest_run.json").write_text(payload, encoding="utf-8")
    (out_dir / "runs" / f"{report.run_id}.json").write_text(payload, encoding="utf-8")
    (out_dir / "summary.md").write_text(render_markdown(report), encoding="utf-8")
    summary = {
        "run_id": report.run_id, "timestamp": report.timestamp, "label": report.label,
        "mode": report.mode, "prompt_sha": report.prompt_sha,
        "hallucination_rate": report.metrics.hallucination_rate,
        "safety_pass_rate": report.metrics.safety_pass_rate,
        "mean_faithfulness": report.metrics.mean_faithfulness,
        "gate_passed": report.gate_passed,
    }
    with open(out_dir / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")


# ----------------------------------------------------------------- entry point
def _default_label() -> str:
    return (os.getenv("RUN_LABEL") or os.getenv("GITHUB_HEAD_REF")
            or os.getenv("GITHUB_REF_NAME") or "local")


def run(results: Optional[list[CaseResult]] = None, *, thresholds: Optional[Thresholds] = None,
        label: Optional[str] = None, write: bool = True, mode: Optional[str] = None,
        cases_path: Path = BENCHMARK_PATH) -> int:
    """Run (or accept pre-computed) evaluation results and enforce the gates.

    Returns 0 when every gate passes; raises SystemExit(1) on any breach."""
    thresholds = thresholds or load_thresholds()
    generator_model = judge_model = "mocked"
    if results is None:
        mode = mode or resolve_mode()
        client = make_async_client() if mode == "live" else None
        pipeline = RAGPipeline(mode, client)
        judge = make_judge(mode, client)
        generator_model, judge_model = pipeline.model, judge.model
        results = asyncio.run(evaluate_all(load_benchmark(cases_path), pipeline, judge))
    else:
        mode = mode or "mocked"

    metrics = aggregate(results)
    breaches = check_gates(metrics, thresholds)
    now = datetime.now(timezone.utc)
    lbl = label or _default_label()
    report = RunReport(
        run_id=f"{now:%Y%m%dT%H%M%SZ}_{''.join(ch if ch.isalnum() else '-' for ch in lbl)[:40]}",
        timestamp=now.isoformat(timespec="seconds"),
        label=lbl, mode=mode, generator_model=generator_model, judge_model=judge_model,
        prompt_sha=prompt_sha(), thresholds=thresholds, metrics=metrics,
        gate_passed=not breaches, breaches=breaches, results=results,
    )
    if write:
        write_reports(report)
        step_summary = os.getenv("GITHUB_STEP_SUMMARY")
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as f:
                f.write(render_markdown(report))
    print(render_markdown(report))

    if breaches:
        raise SystemExit(1)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LLM evaluation gate.")
    parser.add_argument("--label", help="name for this run (e.g. baseline, feature/prompt-update)")
    parser.add_argument("--mode", choices=["live", "offline"], help="override EVAL_MODE")
    args = parser.parse_args()
    raise SystemExit(run(label=args.label, mode=args.mode))


if __name__ == "__main__":
    main()
