"""
ui/components/results.py
=========================
Responsibility: render grading results in the right column.

Functions:
  render_grade_button(cfg)   — triggers the grading pipeline
  render_result(result, cfg) — displays marks, key points, feedback, timings
  render_placeholder()       — shown when no result exists yet
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime

import streamlit as st


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _badge(label: str, cls: str) -> str:
    return f'<span class="badge badge-{cls}">{label}</span>'


def _confidence_bar(conf: float) -> str:
    pct   = int(conf * 100)
    color = "#22c55e" if conf >= 0.75 else "#f59e0b" if conf >= 0.45 else "#ef4444"
    return (
        f'<div style="font-size:0.75rem;color:#4b6080;margin-top:0.6rem;">'
        f'Grading confidence: <strong style="color:{color}">{pct}%</strong></div>'
        f'<div class="conf-bar-wrap">'
        f'<div class="conf-bar-fill" style="width:{pct}%;background:{color};"></div></div>'
    )


def _timing_table(timings: dict) -> str:
    rows = "".join(
        f'<div class="timing-row">'
        f'<span class="timing-label">{k}</span>'
        f'<span>{v:.2f}s</span></div>'
        for k, v in timings.items()
    )
    return f'<div style="margin-top:0.5rem">{rows}</div>'


# ─── Grade button + pipeline trigger ──────────────────────────────────────────

def render_grade_button(cfg: dict) -> None:
    """
    Show the grade button.  When clicked, runs the full grading pipeline
    and writes the result into st.session_state["grading_result"].
    """
    can_grade = (
        bool(st.session_state.get("question_text"))
        and bool(st.session_state.get("answer_text"))
        and cfg["groq_key_set"]
    )

    if not cfg["groq_key_set"]:
        st.warning("⚠️ Enter a Groq API key in the sidebar to enable grading.")

    if not st.button(
        "🚀 Grade Automatically",
        type="primary", use_container_width=True, disabled=not can_grade,
    ):
        return

    progress = st.progress(0, "Initialising…")
    try:
        from rag      import retrieve_context
        from grading  import grade
        from storage  import save_result, save_session

        # BUG 4 FIX: guard timings dict before writing into it
        if not isinstance(st.session_state.get("timings"), dict):
            st.session_state["timings"] = {}

        progress.progress(20, "📚 Retrieving reference context…")
        t0      = time.time()
        context = retrieve_context(
            st.session_state["question_text"],
            top_k=cfg.get("top_k_rag", 5),    # BUG 6 FIX: .get() with default
        )
        st.session_state["timings"]["RAG retrieval"] = round(time.time() - t0, 2)

        progress.progress(55, "🤖 LLM evaluation…")
        t0     = time.time()
        result = grade(
            question=st.session_state["question_text"],
            student_answer=st.session_state["answer_text"],
            reference_context=context,
            max_marks=st.session_state.get("max_marks"),
        )
        st.session_state["timings"]["LLM grading"] = round(time.time() - t0, 2)
        st.session_state["grading_result"]         = result

        progress.progress(85, "💾 Saving…")
        sid    = st.session_state["session_id"]
        row_id = save_result(
            session_id=sid,
            question=st.session_state["question_text"],
            answer_text=st.session_state["answer_text"],
            evaluation_result=result,
            ocr_quality=st.session_state.get("ocr_quality", "ok"),
        )
        save_session(
            session_id=sid,
            question_paper_name=st.session_state.get("q_filename", "Manual"),
            answer_sheet_name=st.session_state.get("a_filename",   "Manual"),
            total_marks=result.get("max_marks",    0),
            awarded_marks=result.get("marks_awarded", 0),
            avg_confidence=result.get("grading_confidence", 0.7),
            pass_threshold=cfg.get("pass_threshold", 35.0),  # BUG 6 FIX
        )

        progress.progress(100, "✅ Done")
        time.sleep(0.3)
        progress.empty()
        st.success(f"Grading complete (record ID {row_id}).")

    except Exception as exc:
        progress.empty()
        st.error(f"Grading failed: {exc}")
        st.session_state["grading_result"] = {
            "_error": str(exc),
            "max_marks":    st.session_state.get("max_marks", 10),
            "marks_awarded": 0,
        }


# ─── Result display ───────────────────────────────────────────────────────────

def render_result(result: dict, cfg: dict) -> None:
    """Render the full grading result panel."""
    awarded = result.get("marks_awarded", 0)
    max_m   = result.get("max_marks",     10)
    pct     = (awarded / max_m * 100) if max_m > 0 else 0.0
    conf    = result.get("grading_confidence", 0.7)

    # Grade colour + label
    if pct >= 75:   grade_clr, grade_label = "#22c55e", "Excellent"
    elif pct >= 55: grade_clr, grade_label = "#3b82f6", "Good"
    elif pct >= 35: grade_clr, grade_label = "#f59e0b", "Satisfactory"
    else:           grade_clr, grade_label = "#ef4444", "Needs Improvement"

    pass_cls   = "pass" if pct >= cfg.get("pass_threshold", 35.0) else "fail"
    pass_label = "PASS" if pct >= cfg.get("pass_threshold", 35.0) else "FAIL"

    # Marks card
    st.markdown(
        f'<div class="marks-big" style="border-color:{grade_clr}55">'
        f'<div class="num" style="color:{grade_clr}">{awarded}</div>'
        f'<div class="denom">/ {max_m}</div>'
        f'<div class="pct">{pct:.1f}% — {grade_label} &nbsp;'
        + _badge(pass_label, pass_cls)
        + f'</div>{_confidence_bar(conf)}</div>',
        unsafe_allow_html=True,
    )
    st.progress(min(pct / 100, 1.0))  # BUG: clamp so pct=100 doesn't raise ValueError

    # Marks breakdown
    if result.get("marks_breakdown"):
        st.markdown(
            f'<div class="rblock rblock-blue">📊 <strong>Marks breakdown:</strong> '
            f'{result["marks_breakdown"]}</div>',
            unsafe_allow_html=True,
        )

    # Evaluation + feedback
    st.markdown(
        f'<div class="rblock rblock-grey">📋 <strong>Evaluation:</strong><br>'
        f'{result.get("evaluation", "—")}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="rblock rblock-orange">💡 <strong>Feedback:</strong><br>'
        f'{result.get("feedback", "—")}</div>',
        unsafe_allow_html=True,
    )

    # Key points breakdown
    with st.expander("🔑 Key Points Analysis", expanded=True):
        for point in result.get("points_covered", []):
            st.markdown(f'<div class="rblock rblock-green">✅ {point}</div>',
                        unsafe_allow_html=True)
        for point in result.get("points_partially_covered", []):
            st.markdown(f'<div class="rblock rblock-orange">🔶 {point}</div>',
                        unsafe_allow_html=True)
        for point in result.get("points_missing", []):
            st.markdown(f'<div class="rblock rblock-red">❌ {point}</div>',
                        unsafe_allow_html=True)
        if not any([result.get("points_covered"),
                    result.get("points_partially_covered"),
                    result.get("points_missing")]):
            for kp in result.get("key_points", []):
                st.markdown(f'<div class="rblock rblock-grey">• {kp}</div>',
                            unsafe_allow_html=True)

    # Timings
    timings = st.session_state.get("timings", {})
    if timings:
        with st.expander("⏱ Pipeline timing"):
            st.markdown(_timing_table(timings), unsafe_allow_html=True)

    # Downloads + reset
    c_dl, c_rst = st.columns(2)
    c_dl.download_button(
        "📥 Download JSON",
        data=json.dumps(result, indent=2),
        file_name=(
            f"grade_{st.session_state.get('session_id', 'x')}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        ),
        mime="application/json",
        use_container_width=True,
    )
    if c_rst.button("🔄 New Session", use_container_width=True):
        _reset_session()
        st.rerun()


def render_placeholder() -> None:
    """Empty-state placeholder shown before any grading."""
    st.markdown(
        '<div style="background:#05090f;border:2px dashed #1e2d45;border-radius:14px;'
        'padding:3.5rem 2rem;text-align:center;color:#2d4566;margin-top:1.5rem">'
        '<div style="font-size:2.5rem">🤖</div>'
        '<div style="font-size:1rem;font-weight:600;color:#3d5a7a;margin-top:0.8rem">'
        'Results will appear here</div>'
        '<div style="font-size:0.82rem;margin-top:0.3rem">'
        'Complete steps 1–3, then click Grade</div></div>',
        unsafe_allow_html=True,
    )


# ─── Session reset ────────────────────────────────────────────────────────────

def _reset_session() -> None:
    """Wipe per-session state keys while keeping persistent settings."""
    for key in ("question_text", "max_marks", "answer_text",
                "ocr_quality", "grading_result", "timings",
                "kb_built", "q_filename", "a_filename"):
        st.session_state.pop(key, None)
    st.session_state["session_id"] = str(uuid.uuid4())[:8]
    st.session_state["timings"]    = {}
