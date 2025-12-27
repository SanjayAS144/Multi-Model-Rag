#!/usr/bin/env python3

import sys
import subprocess
import os
from pathlib import Path

project_root = Path(__file__).parent

venv_python = project_root / ".venv" / "bin" / "python3"
if venv_python.exists():
    python_executable = str(venv_python)
    print("✅ Using virtual environment at .venv/")
else:
    python_executable = sys.executable
    print("ℹ️  Using system Python (no .venv found)")

os.environ['PYTHONPATH'] = str(project_root) + os.pathsep + os.environ.get('PYTHONPATH', '')

streamlit_app = project_root / "src" / "app" / "streamlit_app.py"

print("🚀 Starting Multi-Modal RAG Application...")
print(f"📂 Project root: {project_root}")
print(f"🐍 Python: {python_executable}")
print(f"📄 App: {streamlit_app}")
print()

subprocess.run([
    python_executable, 
    "-m", 
    "streamlit", 
    "run", 
    str(streamlit_app)
])
