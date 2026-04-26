import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("PYTHONPATH", ROOT)

# ── DO NOT use "from ui.app import *" ──
# That only imports names, it doesn't re-execute the Streamlit render tree.
# Instead, exec the app file directly so every st.* call runs on each rerun.

app_path = os.path.join(ROOT, "ui", "app.py")
with open(app_path, "r", encoding="utf-8") as f:
    exec(compile(f.read(), app_path, "exec"), {"__file__": app_path, "__name__": "__main__"})