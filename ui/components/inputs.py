"""
ui/components/inputs.py
========================
Responsibility: render the three upload/input widgets (Steps 1–3)
and update st.session_state when the user interacts.

ROOT CAUSES OF BLANK SCREEN (all fixed here)
---------------------------------------------

CAUSE 1 — Stale __pycache__ .pyc files (most likely cause on Windows)
  Python checks pyc timestamp against .py mtime. On Windows, file copies
  sometimes don't update mtime, so Python loads the OLD compiled bytecode
  even though the .py file is correct on disk.

  *** SOLUTION: Delete your entire __pycache__ folder before running ***
      Windows:  rd /s /q ui\components\__pycache__
      Mac/Linux: rm -rf ui/components/__pycache__
  Then restart: streamlit run run.py

CAUSE 2 — File bytes lost between Streamlit reruns (code fix)
  Every button click triggers a full Streamlit rerun. Local variables like
  `img_bytes = q_img.read()` are re-evaluated from scratch each rerun.
  On the rerun AFTER a button click, `q_img.read()` returns b"" (empty)
  because the UploadedFile buffer was already consumed in the previous run.

  Fix: store bytes in st.session_state["_kb_bytes"], ["_img_bytes"],
  ["_ans_bytes"] immediately on upload. These keys survive reruns.
  Only re-read when the uploader returns a NEW file object (detected by
  comparing file name + size against what's stored).

CAUSE 3 — use_column_width removed in Streamlit ≥ 1.30
  Fix: use_container_width=True everywhere.

CAUSE 4 — timings dict popped by _reset_session() without recreating
  Fix: _record_timing() always recreates the dict if missing.

CAUSE 5 — Temp files leaked on exception
  Fix: all cleanup in finally blocks.
"""

from __future__ import annotations

import io
import os
import tempfile
import time

import streamlit as st

def _safe_import_check():
    missing = []
    try:
        import knowledge
    except ImportError:
        missing.append("knowledge")
    try:
        import ocr
    except ImportError:
        missing.append("ocr")
    try:
        import grading
    except ImportError:
        missing.append("grading")
    return missing



# ─── Helpers ──────────────────────────────────────────────────────────────────

def _record_timing(key: str, elapsed: float) -> None:
    """Write a timing entry — recreates the dict if it was wiped by reset."""
    if not isinstance(st.session_state.get("timings"), dict):
        st.session_state["timings"] = {}
    st.session_state["timings"][key] = round(elapsed, 2)


def _file_tag(f) -> str:
    """
    A stable string that changes only when a different file is uploaded.
    Guards against f.size being None (happens on some Streamlit versions).
    """
    if f is None:
        return ""
    try:
        size = f.size if f.size is not None else len(f.getvalue())
    except Exception:
        size = 0
    return f"{f.name}_{size}"


def _get_bytes(f, state_key: str) -> bytes:
    """
    Return the file's bytes from session_state cache.

    On the FIRST upload (or when a different file is selected), reads the
    buffer and caches it. On every subsequent rerun the cached bytes are
    returned, so the image/PDF is never blank even after button clicks.

    FIX: Wraps read in try/except so a failed/exhausted buffer never
    causes an unhandled exception that blanks the entire page.
    """
    tag_key = state_key + "_tag"
    current_tag = _file_tag(f)

    if st.session_state.get(tag_key) != current_tag:
        # New file — read and cache
        try:
            f.seek(0)          # reset buffer pointer before reading
            data = f.read()
        except Exception:
            data = st.session_state.get(state_key, b"")
        st.session_state[state_key] = data
        st.session_state[tag_key]   = current_tag
    else:
        # Same file — return cached bytes (buffer may already be exhausted)
        data = st.session_state.get(state_key, b"")

    return data


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Reference Knowledge Base
# ══════════════════════════════════════════════════════════════════════════════

def render_kb_upload(cfg: dict) -> None:
    """Upload reference book PDF and build the ChromaDB knowledge base."""

    st.markdown("#### 1️⃣ Reference Knowledge Base")

    book_pdf = st.file_uploader(
        "Reference book PDF",
        type=["pdf"],
        key="book_up",
        help="Builds the RAG vector store used for intelligent evaluation",
    )

    if book_pdf is not None:
        # CAUSE 2 FIX: persist bytes in session_state so they survive reruns
        pdf_bytes = _get_bytes(book_pdf, "_kb_bytes")

        if not pdf_bytes:
            st.warning("⚠️ Could not read file — please re-upload.")
            return

        c1, c2 = st.columns([2, 1])
        c1.info(f"📚 {book_pdf.name}  ({len(pdf_bytes) // 1024} KB)")

        if c2.button("Build KB", type="primary", use_container_width=True, key="btn_build_kb"):
            with st.spinner("Building knowledge base…"):
                tmp_path = None
                try:
                    from knowledge import build

                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp.write(pdf_bytes)
                        tmp_path = tmp.name

                    t0         = time.time()
                    count, msg = build(tmp_path, force_rebuild=cfg.get("force_rebuild", False))
                    _record_timing("KB build", time.time() - t0)

                    st.session_state["kb_built"] = True
                    st.success(f"✓ {msg}")

                except Exception as exc:
                    st.error(f"KB build failed: {exc}")

                finally:
                    # CAUSE 5 FIX: always clean up temp file
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

    # Show live KB stats — never reads the file buffer
    try:
        from knowledge import stats
        kb = stats()
        if kb["chunks"] > 0:
            st.session_state["kb_built"] = True
            src = kb.get("source", "")
            st.caption(
                f"📦 KB ready: {kb['chunks']} chunks"
                + (f" · {src}" if src else "")
            )
        elif not book_pdf:
            st.caption("📦 No knowledge base yet — upload a PDF above.")
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Question Paper
# ══════════════════════════════════════════════════════════════════════════════

def render_question_input(cfg: dict) -> None:
    """Upload question-paper image or enter question text manually."""

    st.markdown("#### 2️⃣ Question Paper")

    q_img = st.file_uploader(
        "Question paper image (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        key="q_up",
    )

    if q_img is not None:
        # CAUSE 2 FIX: persist bytes in session_state so image survives reruns
        img_bytes = _get_bytes(q_img, "_img_bytes")

        if not img_bytes:
            st.warning("⚠️ Could not read image — please re-upload.")
            return

        # CAUSE 3 FIX: use_container_width=True (use_column_width removed ≥1.30)
        st.image(
            io.BytesIO(img_bytes),          # fresh seekable stream every render
            caption="Question paper preview",
            use_container_width=True,
        )

        if st.button("Extract question", use_container_width=True, key="btn_extract_q"):
            with st.spinner("Running OCR on question paper…"):
                tmp_path = None
                try:
                    from ocr import process_question_image

                    ext = q_img.name.rsplit(".", 1)[-1].lower()
                    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
                        tmp.write(img_bytes)
                        tmp_path = tmp.name

                    t0              = time.time()
                    q_text, q_marks = process_question_image(tmp_path)
                    _record_timing("Question OCR", time.time() - t0)

                    st.session_state["question_text"] = q_text
                    st.session_state["max_marks"]     = q_marks
                    st.session_state["q_filename"]    = q_img.name
                    st.success(f"✓ Extracted. Detected max marks: **{q_marks}**")

                except Exception as exc:
                    st.error(f"Question OCR failed: {exc}")

                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

    # Manual entry fallback
    with st.expander("✍️ Enter / edit question manually"):
        man_q = st.text_area(
            "Question text",
            value=st.session_state.get("question_text", ""),
            height=100,
            placeholder="e.g.  Explain memory management. (10 marks)",
            key="manual_q_text",
        )
        man_m = st.number_input(
            "Max marks",
            min_value=1,
            max_value=100,
            value=int(st.session_state.get("max_marks", 10)),
            key="manual_q_marks",
        )
        if st.button("Save manual question", key="save_manual_q"):
            st.session_state["question_text"] = man_q
            st.session_state["max_marks"]     = int(man_m)
            st.success("Question saved.")

    # Live question preview
    q_text = st.session_state.get("question_text", "")
    if q_text:
        preview = q_text[:300] + ("…" if len(q_text) > 300 else "")
        st.markdown(
            f'<div class="rblock rblock-blue">'
            f'<strong>Question:</strong> {preview}<br>'
            f'<strong>Max marks:</strong> {st.session_state.get("max_marks", "?")}'
            f'</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Answer Sheet
# ══════════════════════════════════════════════════════════════════════════════

def render_answer_input(cfg: dict) -> None:
    """Upload handwritten answer-sheet PDF or paste answer text manually."""

    st.markdown("#### 3️⃣ Answer Sheet PDF")

    a_pdf = st.file_uploader(
        "Handwritten answer sheet",
        type=["pdf"],
        key="ans_up",
    )

    if a_pdf is not None:
        # CAUSE 2 FIX: persist bytes in session_state so they survive reruns
        pdf_bytes = _get_bytes(a_pdf, "_ans_bytes")

        if not pdf_bytes:
            st.warning("⚠️ Could not read file — please re-upload.")
            return

        st.info(f"📄 {a_pdf.name}  ({len(pdf_bytes) // 1024} KB)")

        if st.button("Extract answer text", use_container_width=True, key="btn_extract_ans"):
            with st.spinner("Running multi-model OCR… (1–2 minutes)"):
                tmp_path = None
                try:
                    from ocr import process_answer_pdf, clear_page_cache
                    from grading import check_answer_quality

                    clear_page_cache()

                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp.write(pdf_bytes)
                        tmp_path = tmp.name

                    t0       = time.time()
                    ans_text = process_answer_pdf(
                        tmp_path,
                        use_easyocr    = cfg.get("use_easyocr",    True),
                        use_trocr      = cfg.get("use_trocr",      True),
                        use_paddleocr  = cfg.get("use_paddleocr",  False),
                        combine_method = cfg.get("combine_method", "confidence_weighted"),
                    )
                    _record_timing("Answer OCR", time.time() - t0)

                    quality, reason = check_answer_quality(ans_text)
                    st.session_state["answer_text"] = ans_text
                    st.session_state["ocr_quality"] = quality
                    st.session_state["a_filename"]  = a_pdf.name

                    badge_map = {"ok": "ok", "garbled": "garbled", "too_short": "warn"}
                    badge_cls = badge_map.get(quality, "warn")
                    st.markdown(
                        f"✓ Extracted {len(ans_text):,} chars &nbsp;"
                        f'<span class="badge badge-{badge_cls}">{quality.upper()}</span>'
                        f' &nbsp;<span style="font-size:0.8rem;color:#8892a4">{reason}</span>',
                        unsafe_allow_html=True,
                    )

                except Exception as exc:
                    st.error(f"Answer OCR failed: {exc}")

                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

    # Manual paste fallback
    with st.expander("✍️ Paste answer text manually"):
        man_a = st.text_area(
            "Student answer",
            value=st.session_state.get("answer_text", ""),
            height=150,
            key="manual_ans_text",
        )
        if st.button("Save manual answer", key="save_manual_ans"):
            st.session_state["answer_text"] = man_a
            st.session_state["ocr_quality"] = "ok"
            st.success("Answer saved.")

    # Live OCR text preview
    ans_text = st.session_state.get("answer_text", "")
    if ans_text:
        preview = ans_text[:600] + ("…" if len(ans_text) > 600 else "")
        st.markdown(
            f'<div class="ocr-pre">{preview}</div>',
            unsafe_allow_html=True,
        )
# At the top of inputs.py, after imports
