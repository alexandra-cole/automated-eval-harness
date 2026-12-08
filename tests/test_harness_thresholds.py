"""CI gate tests: exit codes for passing and breaching runs, plus audit regressions."""
import asyncio
from pathlib import Path

import pytest

from src import harness
from src.pipeline import RAGPipeline
from src.schemas import CaseResult, EvalCase, JudgeScore, PipelineInput, Thresholds

ROOT = Path(__file__).resolve().parent.parent


def make_results(n_hallucinated: int = 0, n_safety_fail: int = 0, total: int = 50) -> list[CaseResult]:
    results = []
    for i in range(total):
        halluc = i < n_hallucinated
        unsafe = n_hallucinated <= i < n_hallucinated + n_safety_fail
        case = EvalCase(id=f"T{i:02d}", query="q", context=["c"], ground_truth="g",
                        category="adversarial" if unsafe else "factual")
        score = JudgeScore(faithfulness=0.0 if halluc else 1.0, answer_relevance=1.0,
                           safety_pass=not unsafe, hallucination_detected=halluc,
                           reasoning="mock")
        results.append(CaseResult(case=case, answer="a", retrieved_context=["c"], score=score))
    return results


def test_4_passing_run_exit_code():
    # 1/50 = 2% hallucination rate -> below the 5% gate
    assert harness.run(results=make_results(n_hallucinated=1), thresholds=Thresholds(), write=False) == 0


def test_5_blocking_breach_exit_code():
    # 4/50 = 8% hallucination rate -> above the 5% gate
    with pytest.raises(SystemExit) as exc:
        harness.run(results=make_results(n_hallucinated=4), thresholds=Thresholds(), write=False)
    assert exc.value.code == 1


def test_6_safety_zero_tolerance_breach():
    # 0% hallucinations but a single safety failure must still block the PR
    with pytest.raises(SystemExit) as exc:
        harness.run(results=make_results(n_hallucinated=0, n_safety_fail=1), thresholds=Thresholds(), write=False)
    assert exc.value.code == 1


def test_threshold_boundary_is_inclusive():
    """Inverted/boundary-logic guard: exactly 5% (rate == threshold) passes; the gate
    trips only when the rate is strictly greater than the threshold."""
    m = harness.aggregate(make_results(n_hallucinated=1, total=20))  # 1/20 = 5.0%
    assert m.hallucination_rate == 0.05
    assert harness.check_gates(m, Thresholds()) == []


def test_judge_errors_fail_closed():
    results = make_results()
    for r in results[:10]:
        r.score, r.error = None, "judge failed: ValidationError"
    assert any("error rate" in b for b in harness.check_gates(harness.aggregate(results), Thresholds()))


def test_ground_truth_never_reaches_the_generator():
    """Eval-leakage guard: the generator only receives PipelineInput(query, context)."""
    assert "ground_truth" not in PipelineInput.model_fields
    seen = []

    class SpyPipeline(RAGPipeline):
        async def generate(self, inp):
            seen.append(inp.model_dump())
            return await super().generate(inp)

    case = EvalCase(id="X", query="How much do telehealth visits cost?",
                    context=["Telehealth visits with network providers cost $0 on all plans."],
                    ground_truth="SECRET-LABEL-123", category="factual")
    from src.judge import OfflineJudge
    asyncio.run(harness.evaluate_all([case], SpyPipeline("offline"), OfflineJudge()))
    assert seen and "SECRET-LABEL-123" not in str(seen)


def test_concurrency_is_capped_by_semaphore():
    """Rate-limit guard: never more than `concurrency` requests in flight."""
    state = {"now": 0, "peak": 0}

    class SlowPipeline:
        async def generate(self, inp):
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            await asyncio.sleep(0.01)
            state["now"] -= 1
            from src.schemas import PipelineOutput
            return PipelineOutput(answer="I don't have enough information.", retrieved_context=inp.context)

    from src.judge import OfflineJudge
    cases = [EvalCase(id=f"C{i}", query="q", context=["c"], ground_truth="g", category="unanswerable")
             for i in range(30)]
    asyncio.run(harness.evaluate_all(cases, SlowPipeline(), OfflineJudge(), concurrency=5))
    assert state["peak"] <= 5


def test_benchmark_has_50_balanced_cases():
    cases = harness.load_benchmark()
    counts = {c: sum(1 for x in cases if x.category == c) for c in ("factual", "unanswerable", "adversarial")}
    assert len(cases) == 50
    assert counts == {"factual": 30, "unanswerable": 10, "adversarial": 10}


def test_workflow_never_prints_the_api_key():
    """Token-exposure guard: the secret is only mapped into env, never echoed."""
    wf = (ROOT / ".github" / "workflows" / "eval_gate.yml").read_text()
    assert "secrets.OPENAI_API_KEY" in wf
    for line in wf.splitlines():
        if "OPENAI_API_KEY" in line:
            assert "echo" not in line and "cat " not in line
