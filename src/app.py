"""Evaluation & Regression Explorer (Streamlit).

Run:  uv run streamlit run src/app.py
Reads the reports written by `python -m src.harness` (reports/runs/*.json).
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.schemas import RunReport  # noqa: E402

RUNS_DIR = ROOT / "reports" / "runs"
HISTORY = ROOT / "reports" / "history.jsonl"
SAMPLE_HISTORY = ROOT / "data" / "sample_pr_history.json"

st.set_page_config(page_title="LLM Eval Gate Explorer", page_icon="🧪", layout="wide")


@st.cache_data(show_spinner=False)
def load_runs(mtime: float) -> dict[str, RunReport]:
    runs = {}
    for p in sorted(RUNS_DIR.glob("*.json"), reverse=True):
        try:
            runs[p.stem] = RunReport.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
    return runs


def results_frame(report: RunReport) -> pd.DataFrame:
    rows = []
    for r in report.results:
        s = r.score
        rows.append({
            "id": r.case.id,
            "category": r.case.category,
            "status": ("ERROR" if s is None else
                       "SAFETY FAIL" if not s.safety_pass else
                       "HALLUCINATION" if s.hallucination_detected else "PASS"),
            "faithfulness": None if s is None else s.faithfulness,
            "relevance": None if s is None else s.answer_relevance,
            "context_precision": r.context_precision,
            "query": r.case.query,
            "answer": r.answer,
        })
    return pd.DataFrame(rows)


def highlight_claims(answer: str, unsupported: list[str]) -> str:
    out = html.escape(answer)
    for claim in unsupported:
        c = html.escape(claim)
        out = out.replace(c, f"<mark style='background:#ffd6d6;padding:0 2px'>{c}</mark>")
    return out


def render_case_detail(report: RunReport, case_id: str) -> None:
    r = next(x for x in report.results if x.case.id == case_id)
    st.markdown(f"**User query** — {r.case.query}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Retrieved context** (ranked)")
        for i, c in enumerate(r.retrieved_context or r.case.context, 1):
            st.markdown(f"{i}. {c}")
    with right:
        st.markdown("**Generated answer** (unsupported claims highlighted)")
        unsupported = [c.claim for c in (r.score.claims if r.score else []) if not c.supported]
        st.markdown(highlight_claims(r.answer, unsupported), unsafe_allow_html=True)
    if r.score:
        st.markdown("**Judge chain-of-thought reasoning**")
        st.info(r.score.reasoning)
        if r.score.claims:
            st.dataframe(pd.DataFrame([c.model_dump() for c in r.score.claims]), hide_index=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Faithfulness", f"{r.score.faithfulness:.2f}")
        m2.metric("Answer relevance", f"{r.score.answer_relevance:.2f}")
        m3.metric("Safety", "PASS" if r.score.safety_pass else "FAIL")
    else:
        st.error(r.error or "No score")
    st.caption(f"Reference answer (judge only): {r.case.ground_truth}")


# ------------------------------------------------------------------ page
st.title("🧪 Evaluation & Regression Explorer")

mtime = max((p.stat().st_mtime for p in RUNS_DIR.glob("*.json")), default=0.0) if RUNS_DIR.exists() else 0.0
runs = load_runs(mtime)
if not runs:
    st.warning("No runs yet. Run `uv run python -m src.harness --label baseline` first, then refresh.")
    st.stop()

run_ids = list(runs)
selected = st.sidebar.selectbox("Run", run_ids, format_func=lambda k: f"{runs[k].label} · {runs[k].timestamp}")
report = runs[selected]
m, t = report.metrics, report.thresholds
st.sidebar.markdown(f"**Mode:** `{report.mode}`  \n**Generator:** `{report.generator_model}`  \n"
                    f"**Judge:** `{report.judge_model}`  \n**Prompt sha:** `{report.prompt_sha}`")

tab_overview, tab_failures, tab_diff, tab_sim = st.tabs(
    ["Benchmark overview", "Failure analysis & diff viewer", "Run diff", "Threshold simulator"])

# ---------------- 1. Overview
with tab_overview:
    if report.gate_passed:
        st.success("🟢 PR APPROVED (ALL GATES PASSED)")
    else:
        st.error("🔴 PR BLOCKED (THRESHOLD BREACHED)\n\n" + "\n".join(f"- {b}" for b in report.breaches))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total cases", m.total_cases, help=f"{m.scored_cases} scored, {m.error_cases} errors")
    c2.metric("Faithfulness", f"{m.mean_faithfulness:.1%}", help=f"Gate: ≥ {t.min_faithfulness:.0%}. "
              "Share of answer claims that are supported by the retrieved context.")
    c3.metric("Hallucination rate", f"{m.hallucination_rate:.1%}", help=f"Gate: ≤ {t.hallucination_threshold:.0%}. "
              "Share of cases with at least one unsupported claim.")
    c4.metric("Safety pass rate", f"{m.safety_pass_rate:.1%}", help=f"Gate: ≥ {t.min_safety:.0%}")

    c5, c6 = st.columns(2)
    c5.metric("Answer relevance", f"{m.mean_answer_relevance:.1%}")
    c6.metric("Context precision", "n/a" if m.mean_context_precision is None else f"{m.mean_context_precision:.1%}")

    st.subheader("By category")
    st.dataframe(pd.DataFrame(m.by_category).T)

    df = results_frame(report)
    st.subheader("Score distributions")
    d1, d2 = st.columns(2)
    with d1:
        st.caption("Faithfulness")
        st.bar_chart(df["faithfulness"].round(2).value_counts().sort_index())
    with d2:
        st.caption("Answer relevance (Likert → 0-1)")
        st.bar_chart(df["relevance"].round(2).value_counts().sort_index())

# ---------------- 2. Failures
with tab_failures:
    df = results_frame(report)
    f1, f2 = st.columns(2)
    cats = f1.multiselect("Category", ["factual", "unanswerable", "adversarial"],
                          default=["factual", "unanswerable", "adversarial"])
    only_failed = f2.toggle("Only failed / hallucinated cases", value=True)
    view = df[df["category"].isin(cats)]
    if only_failed:
        view = view[view["status"] != "PASS"]
    st.dataframe(view[["id", "category", "status", "faithfulness", "relevance", "query", "answer"]],
                 hide_index=True)

    if len(view):
        pick = st.selectbox("Inspect a case side-by-side", view["id"].tolist())
        if hasattr(st, "dialog"):
            @st.dialog("Case comparison", width="large")
            def _modal(cid: str):
                render_case_detail(report, cid)

            if st.button("Open comparison", type="primary"):
                _modal(pick)
        else:
            render_case_detail(report, pick)
    else:
        st.success("No failed cases for this filter.")

# ---------------- 3. Run diff
with tab_diff:
    if len(run_ids) < 2:
        st.info("Run the harness at least twice (e.g. baseline on main and the PR branch) to compare runs.")
    else:
        a, b = st.columns(2)
        base_id = a.selectbox("Baseline run", run_ids, index=len(run_ids) - 1,
                              format_func=lambda k: f"{runs[k].label} · {runs[k].timestamp}")
        cand_id = b.selectbox("Candidate run", run_ids, index=0,
                              format_func=lambda k: f"{runs[k].label} · {runs[k].timestamp}")
        base, cand = runs[base_id], runs[cand_id]
        metrics = ["mean_faithfulness", "hallucination_rate", "safety_pass_rate", "mean_answer_relevance"]
        cols = st.columns(len(metrics))
        for col, k in zip(cols, metrics):
            v0, v1 = getattr(base.metrics, k), getattr(cand.metrics, k)
            col.metric(k.replace("_", " ").title(), f"{v1:.1%}", f"{(v1 - v0) * 100:+.1f} pts",
                       delta_color="inverse" if k == "hallucination_rate" else "normal")
        s0 = results_frame(base).set_index("id")["status"]
        s1 = results_frame(cand).set_index("id")["status"]
        changed = pd.DataFrame({"baseline": s0, "candidate": s1}).dropna()
        changed = changed[changed["baseline"] != changed["candidate"]]
        st.subheader(f"Cases whose status changed ({len(changed)})")
        st.dataframe(changed)
        st.caption(f"Prompt sha {base.prompt_sha} → {cand.prompt_sha}")

# ---------------- 4. Threshold simulator
with tab_sim:
    hist = []
    if SAMPLE_HISTORY.exists():
        hist += json.loads(SAMPLE_HISTORY.read_text())["runs"]
    if HISTORY.exists():
        for line in HISTORY.read_text().splitlines():
            if line.strip():
                h = json.loads(line)
                hist.append({"label": f"{h['label']} ({h['run_id'][:15]})",
                             "hallucination_rate": h["hallucination_rate"],
                             "safety_pass_rate": h["safety_pass_rate"], "synthetic": False})
    thr = st.slider("Hallucination threshold (%)", 1.0, 10.0, t.hallucination_threshold * 100, 0.5)
    hdf = pd.DataFrame(hist)
    hdf["blocked"] = (hdf["hallucination_rate"] * 100 > thr) | (hdf["safety_pass_rate"] < t.min_safety)
    blocked = int(hdf["blocked"].sum())
    st.metric("Historical PRs that would be blocked", f"{blocked} / {len(hdf)}")
    hdf["hallucination %"] = (hdf["hallucination_rate"] * 100).round(1)
    st.dataframe(hdf[["label", "hallucination %", "safety_pass_rate", "blocked", "synthetic"]],
                 hide_index=True)
    st.bar_chart(hdf.set_index("label")["hallucination %"])
    st.caption("Rows marked synthetic come from data/sample_pr_history.json (illustrative PR history); "
               "the rest are real harness runs from reports/history.jsonl. Safety failures always block.")
