from __future__ import annotations

"""
Convenience runner for the return-prediction pipeline.

Why this exists:
- The code imports from the `app` package, which lives under `backend/app/`.
- When running with uvicorn we use `--app-dir backend`, but for a simple CLI run
  we need to add `backend/` to PYTHONPATH.
"""

import os
import sys


def _ensure_backend_on_path() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    backend_dir = os.path.join(repo_root, "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)


def main() -> None:
    _ensure_backend_on_path()
    from app.returns_ml.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()











