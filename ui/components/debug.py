"""
ui/components/debug.py
=======================
Responsibility: render the Debug tab — raw JSON, parse stage info,
model used, confidence warnings, and per-stage timings.
"""

from __future__ import annotations

import streamlit as st


def render() -> None:
    """Render the full debug/diagnostics tab."""
    st.markdown("### 🔍 Debug & Diagnostics")

    result  = st.session_state.get("grading_result")
    timings = st.session_state.get("timings", {})

    if not result:
        st.info("Run a grading first to see diagnostics here.")
        return

    # ── Parse stage banner ────────────────────────────────────────────────
    stage = result.get("_parse_stage", "unknown")
    if stage == "json":
        st.success("✅ JSON parsed cleanly (Stage 1 — standard parse).")
    elif stage == "repaired":
        st.warning("⚠️ JSON required structural repair (Stage 2 — trailing commas / unquoted keys).")
    elif stage == "regex_fallback":
        st.error("❌ JSON required field-level regex extraction (Stage 3 — LLM output was malformed). "
                 "Consider checking the raw response below.")
    elif stage == "error":
        st.error("❌ Grading pipeline error — no LLM response was received.")
    elif stage == "skipped":
        st.info("ℹ️ LLM was not called (blank or too-short answer detected).")

    # ── Error details ──────────────────────────────────────────────────────
    if result.get("_error"):
        st.error(f"**Error:** {result['_error']}")

    # ── Model used ────────────────────────────────────────────────────────
    model = result.get("_model", "unknown")
    st.info(f"Model used: `{model}`")

    # ── Confidence warning ────────────────────────────────────────────────
    conf = result.get("grading_confidence", 0.0)
    st.metric("Grading Confidence", f"{conf * 100:.0f}%")
    if conf < 0.5:
        st.warning(
            "Low confidence score — recommend manual review of this grade. "
            "The LLM was uncertain about the marks awarded."
        )

    st.divider()

    # ── Timings ───────────────────────────────────────────────────────────
    if timings:
        st.markdown("#### ⏱ Stage Timings")
        for stage_name, duration in timings.items():
            st.markdown(f"- **{stage_name}**: `{duration:.2f}s`")
        st.divider()

    # ── Raw result JSON ───────────────────────────────────────────────────
    with st.expander("📄 Raw grading result (full JSON)"):
        st.json(result)
