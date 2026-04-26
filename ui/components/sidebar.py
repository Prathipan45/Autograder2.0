"""
ui/components/sidebar.py
=========================
Responsibility: render the entire Streamlit sidebar.
Returns a config dict consumed by the main app.

Keeps all st.sidebar.* calls in one place so app.py stays clean.
"""

from __future__ import annotations

import os
import streamlit as st
from config.settings import APP


def render() -> dict:
    """
    Render sidebar controls and return current settings as a dict.

    Returns:
        {
          "groq_key_set": bool,
          "use_easyocr":  bool,
          "use_trocr":    bool,
          "use_paddleocr": bool,
          "combine_method": str,
          "top_k_rag":    int,
          "force_rebuild": bool,
          "use_mmr":      bool,
          "pass_threshold": float,
        }
    """
    with st.sidebar:
        # ── API Key ───────────────────────────────────────────────────────
        st.markdown("### 🔑 API Key")
        key = st.text_input(
            "Groq API Key", type="password", placeholder="gsk_…",
            help="Free key at console.groq.com"
        )
        if key:
            os.environ["GROQ_API_KEY"] = key
            st.success("✓ Key set")

        st.divider()

        # ── OCR settings ──────────────────────────────────────────────────
        st.markdown("### 🔧 OCR Settings")
        use_trocr     = st.checkbox("TrOCR (handwriting transformer)", value=True)
        use_easyocr   = st.checkbox("EasyOCR (fast, reliable)",        value=True)
        use_paddleocr = st.checkbox("PaddleOCR (optional)",            value=False)
        combine_method = st.selectbox(
            "Combination method",
            ["confidence_weighted", "smart_merge", "vote"],
            help="confidence_weighted selects the engine with the best quality×length score",
        )

        # ── Advanced ──────────────────────────────────────────────────────
        with st.expander("⚙️ Advanced"):
            top_k_rag      = st.slider("RAG context chunks", 2, 10, APP.default_top_k)
            force_rebuild  = st.checkbox("Force KB rebuild on upload", value=False)
            use_mmr        = st.checkbox("MMR diversity retrieval",    value=True)
            pass_threshold = st.slider("Pass mark %", 25, 60, int(APP.pass_threshold))

        st.divider()

        # ── Pipeline progress ─────────────────────────────────────────────
        st.markdown("### 📋 Pipeline")
        steps = [
            ("Knowledge Base",   st.session_state.get("kb_built",         False)),
            ("Question Parsed",  bool(st.session_state.get("question_text", ""))),
            ("Answer Extracted", bool(st.session_state.get("answer_text",   ""))),
            ("Graded",           st.session_state.get("grading_result") is not None),
        ]
        for name, done in steps:
            st.markdown(f"{'✅' if done else '⬜'} {name}")

        st.divider()

        # ── Cache controls ────────────────────────────────────────────────
        c1, c2 = st.columns(2)
        if c1.button("🗑 OCR cache",  use_container_width=True):
            try:
                from ocr import clear_page_cache
                clear_page_cache()
                st.success("OCR cache cleared.")
            except Exception as exc:
                st.error(str(exc))

        if c2.button("🗑 Eval cache", use_container_width=True):
            try:
                from grading import clear_cache
                clear_cache()
                st.success("Eval cache cleared.")
            except Exception as exc:
                st.error(str(exc))

        st.caption(f"Session: `{st.session_state.get('session_id', '—')}`")

    return {
        "groq_key_set":   bool(os.environ.get("GROQ_API_KEY")),
        "use_easyocr":    use_easyocr,
        "use_trocr":      use_trocr,
        "use_paddleocr":  use_paddleocr,
        "combine_method": combine_method,
        "top_k_rag":      top_k_rag,
        "force_rebuild":  force_rebuild,
        "use_mmr":        use_mmr,
        "pass_threshold": float(pass_threshold),
    }
