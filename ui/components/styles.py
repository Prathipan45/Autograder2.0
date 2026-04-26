"""
ui/components/styles.py
========================
Responsibility: inject the application CSS into Streamlit.
All visual styling lives here — no style strings scattered across other components.
"""

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* ── Header ── */
.main-header {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1f3c 50%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    padding: 2.2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute; top:-50%; left:-50%;
    width:200%; height:200%;
    background: radial-gradient(circle at 60% 40%, rgba(59,130,246,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.main-header h1 { color:#f0f6ff; font-size:2rem; font-weight:700; margin:0 0 0.3rem 0; letter-spacing:-0.5px; }
.main-header p  { color:#7ba3cc; font-size:0.9rem; margin:0; }

/* ── Metric cards ── */
.metric-card { background:#0d1421; border:1px solid #1e2d45; border-radius:10px; padding:1rem; text-align:center; }
.metric-card .val { font-size:1.8rem; font-weight:700; color:#3b82f6; font-family:'DM Mono',monospace; }
.metric-card .lbl { font-size:0.75rem; color:#4b6080; text-transform:uppercase; letter-spacing:1px; margin-top:0.25rem; }

/* ── Marks display ── */
.marks-big { background:linear-gradient(135deg,#071520,#0d2137); border:2px solid #1e4d82; border-radius:14px; padding:1.8rem; text-align:center; }
.marks-big .num   { font-size:3.2rem; font-weight:700; font-family:'DM Mono',monospace; line-height:1; }
.marks-big .denom { font-size:1.4rem; color:#3d5a7a; font-family:'DM Mono',monospace; }
.marks-big .pct   { font-size:0.8rem; color:#5a7a9a; text-transform:uppercase; letter-spacing:1.5px; margin-top:0.4rem; }

/* ── Badges ── */
.badge { display:inline-block; border-radius:20px; padding:0.2rem 0.7rem; font-size:0.75rem; font-weight:600; letter-spacing:0.5px; }
.badge-ok      { background:#052e16; color:#4ade80; border:1px solid #166534; }
.badge-garbled { background:#431407; color:#fb923c; border:1px solid #7c2d12; }
.badge-warn    { background:#2d2006; color:#fbbf24; border:1px solid #78350f; }
.badge-error   { background:#2d0a0a; color:#f87171; border:1px solid #7f1d1d; }
.badge-pass    { background:#052e16; color:#4ade80; border:1px solid #166534; }
.badge-fail    { background:#2d0a0a; color:#f87171; border:1px solid #7f1d1d; }
.badge-blue    { background:#0c1e38; color:#93c5fd; border:1px solid #1e4d82; }

/* ── Result blocks ── */
.rblock        { border-radius:8px; padding:0.85rem 1.1rem; margin:0.4rem 0; font-size:0.88rem; }
.rblock-green  { background:#041f0e; border-left:3px solid #22c55e; color:#86efac; }
.rblock-orange { background:#1c1200; border-left:3px solid #f59e0b; color:#fcd34d; }
.rblock-red    { background:#1a0505; border-left:3px solid #ef4444; color:#fca5a5; }
.rblock-blue   { background:#040e1f; border-left:3px solid #3b82f6; color:#93c5fd; }
.rblock-grey   { background:#0f1420; border-left:3px solid #374151; color:#9ca3af; }

/* ── OCR pre-block ── */
.ocr-pre { background:#080c14; border:1px solid #1e2d45; border-radius:8px; padding:0.9rem;
           font-family:'DM Mono',monospace; font-size:0.78rem; color:#7ba3cc;
           white-space:pre-wrap; max-height:180px; overflow-y:auto; }

/* ── Confidence bar ── */
.conf-bar-wrap { background:#0d1421; border-radius:6px; height:8px; overflow:hidden; margin-top:4px; }
.conf-bar-fill { height:100%; border-radius:6px; transition:width 0.4s; }

/* ── Timing row ── */
.timing-row  { display:flex; justify-content:space-between; padding:0.25rem 0;
               border-bottom:1px solid #0f1e31; font-size:0.82rem; color:#7ba3cc; }
.timing-label { color:#4b6080; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] { background:#080c14; border-right:1px solid #111e2e; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width:5px; }
::-webkit-scrollbar-track { background:#0d1421; }
::-webkit-scrollbar-thumb { background:#1e3a5f; border-radius:3px; }
</style>
"""


def inject() -> None:
    """Call once at app startup to inject all styles."""
    st.markdown(CSS, unsafe_allow_html=True)
