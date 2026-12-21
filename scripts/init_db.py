from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse


def init_db() -> None:
    from app.infra.db import ensure_tables

    ensure_tables()
    print("[OK] 数据库表已创建")


def seed_admin(username: str = "admin", password: str = "admin123") -> None:
    from app.infra.db import ensure_tables, get_session_factory
    from app.system.auth.jwt import hash_password
    from app.system.dao import UserDAO

    ensure_tables()
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        dao = UserDAO(db)
        if dao.get_by_username(username) is None:
            dao.create_user(username, hash_password(password), roles=["admin"])
            print(f"[OK] 创建管理员用户: {username} / {password}")
        else:
            print(f"[SKIP] 用户已存在: {username}")
    finally:
        db.close()


def seed_terms() -> None:
    import json

    path = Path("data/medical_terms.json")
    if not path.exists():
        print("[WARN] data/medical_terms.json 不存在")
        return
    terms = json.loads(path.read_text(encoding="utf-8"))
    print(f"[OK] 医学术语表已就绪: {len(terms)} 条")


def main() -> None:
    parser = argparse.ArgumentParser(description="数据库初始化 + Seed 数据")
    parser.add_argument("--seed-admin", action="store_true")
    parser.add_argument("--seed-terms", action="store_true")
    args = parser.parse_args()
    init_db()
    if args.seed_admin:
        seed_admin()
    if args.seed_terms:
        seed_terms()


if __name__ == "__main__":
    main()
