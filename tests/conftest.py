from __future__ import annotations
import os
import sys
from pathlib import Path

import pytest

# 让测试使用独立的 SQLite 库，避免污染本地开发库
os.environ.setdefault("DATABASE_URL", "sqlite:///./data/test_medical_rag.db")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def app():
    from app.api.app import create_app

    return create_app(mount_mcp=False)


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient

    return TestClient(app)
