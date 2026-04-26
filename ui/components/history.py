"""
ui/components/history.py
=========================
Responsibility: render the History tab — stats cards, session table,
and per-session JSON export.
"""

from __future__ import annotations

import streamlit as st


def render() -> None:
    """Render the full history tab."""
    st.markdown("### 📋 Grading History")

    try:
        from storage import get_all_sessions, get_statistics, export_session_json

        stats    = get_statistics()
        sessions = get_all_sessions()

        # ── Stats row ─────────────────────────────────────────────────────
        cols = st.columns(5)
        metrics = [
            (stats["total_sessions"],              "Sessions"),
            (stats["total_evaluations"],           "Evaluations"),
            (f"{stats['avg_percentage']:.1f}%",    "Avg Score"),
            (f"{stats['pass_rate']:.1f}%",         "Pass Rate"),
            (f"{stats['avg_confidence']*100:.0f}%","Avg Confidence"),
        ]
        for col, (val, lbl) in zip(cols, metrics):
            col.markdown(
                f'<div class="metric-card">'
                f'<div class="val">{val}</div>'
                f'<div class="lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # ── Session table ─────────────────────────────────────────────────
        if sessions:
            import pandas as pd
            df = pd.DataFrame(sessions)[[
                "session_id", "question_paper_name", "answer_sheet_name",
                "awarded_marks", "total_marks", "percentage",
                "pass_status", "created_at",
            ]]
            df.columns = [
                "Session", "Question Paper", "Answer Sheet",
                "Awarded", "Total", "Score %", "Status", "Date",
            ]
            df["Status"] = df["Status"].apply(
                lambda s: "✅ PASS" if s == "PASS" else "❌ FAIL"
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Export
            sid = st.text_input("Session ID to export:")
            if sid and st.button("Export session JSON"):
                json_data = export_session_json(sid)
                st.download_button(
                    "📥 Download",
                    data=json_data,
                    file_name=f"session_{sid}.json",
                    mime="application/json",
                )
        else:
            st.info("No history yet. Grade some papers first!")

    except Exception as exc:
        st.warning(f"Could not load history: {exc}")
