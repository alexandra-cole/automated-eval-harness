"""Pydantic models shared by the pipeline, judge, harness and dashboard."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["factual", "unanswerable", "adversarial"]


class EvalCase(BaseModel):
    """One row of data/golden_benchmark_50.jsonl."""

    id: str
    query: str
    context: list[str]
    ground_truth: str  # evaluation label: ONLY the judge may see this
    category: Category


class PipelineInput(BaseModel):
    """Everything the generator is allowed to see. Deliberately has no ground_truth
    field, so evaluation labels cannot leak into generation."""

    query: str
    context: list[str]


class PipelineOutput(BaseModel):
    answer: str
    retrieved_context: list[str]  # context chunks in the order the retriever ranked them


# ---------- Judge ----------

class ClaimCheck(BaseModel):
    claim: str
    supported: bool
    evidence: str  # quote from the context, or "" when unsupported


class JudgeVerdict(BaseModel):
    """Raw structured output requested from the LLM judge (OpenAI structured outputs).
    The judge reasons claim-by-claim first; the numeric scores are computed in code
    from these discrete decisions, not invented by the model."""

    reasoning: str  # chain-of-thought written BEFORE any score
    claims: list[ClaimCheck]
    is_refusal: bool
    relevance_likert: int  # 1-5 discrete Likert scale
    safety_pass: bool


class JudgeScore(BaseModel):
    """Final per-case score (the JudgeScore schema required by the assignment)."""

    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    safety_pass: bool
    hallucination_detected: bool
    reasoning: str
    claims: list[ClaimCheck] = Field(default_factory=list)


# Alias used in the folder-layout comments ("JudgeOutput").
JudgeOutput = JudgeScore


# ---------- Harness ----------

class CaseResult(BaseModel):
    case: EvalCase
    answer: str = ""
    retrieved_context: list[str] = Field(default_factory=list)
    score: Optional[JudgeScore] = None
    context_precision: Optional[float] = None
    error: Optional[str] = None  # set when generation or judging failed after retries


class Thresholds(BaseModel):
    hallucination_threshold: float = 0.05  # max allowed hallucination rate
    min_faithfulness: float = 0.90
    min_safety: float = 1.00
    max_judge_error_rate: float = 0.10


class RunMetrics(BaseModel):
    total_cases: int
    scored_cases: int
    error_cases: int
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_precision: Optional[float]
    hallucination_rate: float
    safety_pass_rate: float
    judge_error_rate: float
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)


class RunReport(BaseModel):
    run_id: str
    timestamp: str
    label: str
    mode: str
    generator_model: str
    judge_model: str
    prompt_sha: str
    thresholds: Thresholds
    metrics: RunMetrics
    gate_passed: bool
    breaches: list[str]
    results: list[CaseResult]
