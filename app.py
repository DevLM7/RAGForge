"""Public playground entry point for Vercel."""

import os
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from ragforge.api import create_app

ROOT = Path(__file__).resolve().parent
hosts = ["localhost", "127.0.0.1", "testserver"]
for name in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
    if host := os.getenv(name):
        hosts.append(host)

app = create_app(public_demo=True, docs_root=ROOT / "docs" / "learn", allowed_hosts=hosts)
app.mount("/", StaticFiles(directory=ROOT / "public", html=True, check_dir=False), name="frontend")
