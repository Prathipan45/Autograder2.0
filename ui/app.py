"""
ui/app.py
==========
Streamlit application entry point.

Responsibilities (ONLY):
  - Page configuration
  - Session state initialisation
  - Header render
  - Sidebar render  → settings dict
  - Tab routing     → delegate to component modules
  - About tab content

All business logic, API calls, and DOM rendering live in ui/components/*.
"""

from __future__ import annotations

import uuid
import streamlit as st

from config.settings import APP
from ui.components import styles, sidebar, inputs, results, history, debug

# ─── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP.page_title,
    page_icon=APP.page_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Inject CSS ───────────────────────────────────────────────────────────────
styles.inject()

# ─── Session state defaults ───────────────────────────────────────────────────
_DEFAULTS: dict = {
    "session_id":     lambda: str(uuid.uuid4())[:8],
    "kb_built":       False,
    "question_text":  "",
    "max_marks":      10,
    "answer_text":    "",
    "ocr_quality":    "ok",
    "grading_result": None,
    "timings":        {},
    "q_filename":     "Manual",
    "a_filename":     "Manual",
}
for key, default in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default() if callable(default) else default

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    f'<div class="main-header">'
    f'<h1>{APP.page_icon} {APP.page_title} '
    f'<span style="font-size:1rem;color:#3b82f6;font-weight:400">v2</span></h1>'
    f'<p>Automated handwritten answer evaluation · '
    f'LLM + RAG + Multi-Model OCR · Modular architecture</p>'
    f'</div>',
    unsafe_allow_html=True,
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
cfg = sidebar.render()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_grade, tab_history, tab_debug, tab_about = st.tabs(
    ["🚀 Grade", "📋 History", "🔍 Debug", "ℹ️ About"]
)

# ── Tab 1: Grade ──────────────────────────────────────────────────────────────
with tab_grade:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        inputs.render_kb_upload(cfg)
        st.divider()
        inputs.render_question_input(cfg)
        st.divider()
        inputs.render_answer_input(cfg)

    with col_out:
        st.markdown("#### 🎯 Automated Grading Result")
        results.render_grade_button(cfg)

        result = st.session_state.get("grading_result")
        if result:
            results.render_result(result, cfg)
        else:
            results.render_placeholder()

# ── Tab 2: History ────────────────────────────────────────────────────────────
with tab_history:
    history.render()

# ── Tab 3: Debug ──────────────────────────────────────────────────────────────
with tab_debug:
    debug.render()

# ── Tab 4: About ──────────────────────────────────────────────────────────────
with tab_about:
    st.markdown("""
### ℹ️ AutoGrader AI — Modular Architecture

```
autograder/
├── config/
│   └── settings.py          ← All constants (KB, OCR, RAG, GRADING, DB, APP)
├── utils/
│   ├── logger.py            ← Centralised logging factory
│   ├── retry.py             ← @retry decorator with exponential back-off
│   └── text.py              ← Shared text helpers (marks extraction, trim, jaccard)
├── knowledge/
│   ├── pdf_loader.py        ← PDF → raw text
│   ├── chunker.py           ← Semantic text chunking
│   ├── embedder.py          ← Embedding computation + disk cache + cosine sim
│   ├── vector_store.py      ← ChromaDB read/write + MMR selection
│   └── knowledge_base.py   ← Public façade: build(), retrieve(), stats()
├── ocr/
│   ├── image_processor.py  ← All OpenCV preprocessing
│   ├── engines.py           ← EasyOCREngine, TrOCREngine, PaddleOCREngine
│   ├── combiner.py          ← Multi-engine result merging strategies
│   └── pipeline.py          ← Public façade: process_question_image(), process_answer_pdf()
├── rag/
│   └── retriever.py         ← Multi-query expansion + dedup + keyword scoring
├── grading/
│   ├── quality_checker.py  ← Pre-flight: blank / garbled / too_short detection
│   ├── prompt_builder.py   ← LLM prompt construction + token budgeting
│   ├── llm_client.py       ← Groq API + model waterfall + rate-limit retry
│   ├── response_parser.py  ← 3-stage JSON repair + validation
│   └── grader.py           ← Public façade: grade(), grade_batch(), clear_cache()
├── storage/
│   ├── connection.py        ← WAL-mode context manager + lock-retry decorator
│   ├── schema.py            ← CREATE TABLE + migrations
│   ├── writer.py            ← INSERT / UPDATE operations
│   ├── reader.py            ← SELECT / aggregate queries
│   └── database.py          ← Public façade (auto-inits schema on import)
└── ui/
    ├── components/
    │   ├── styles.py        ← All CSS injected once at startup
    │   ├── sidebar.py       ← Sidebar controls → settings dict
    │   ├── inputs.py        ← KB / question / answer upload widgets
    │   ├── results.py       ← Marks display, key points, feedback, timings
    │   ├── history.py       ← Session table, stats cards, JSON export
    │   └── debug.py         ← Parse stage, raw JSON, model info
    └── app.py               ← Entry point: page config + tab routing only
```

---
**Get Groq API Key (free):** https://console.groq.com
""")
