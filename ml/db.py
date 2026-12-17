"""PostgreSQL / SQLAlchemy 2.x connection and session management for EduGuard Member 3."""
from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class DatabaseError(RuntimeError):
    """Raised when database configuration or connectivity fails."""


class Base(DeclarativeBase):
    """SQLAlchemy 2.x declarative base for Member 3 tables."""


def get_database_url(override_url: str | None = None) -> str:
    """Resolve DATABASE_URL from argument or environment, normalizing psycopg3 driver and special chars."""
    url = (override_url or os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        raise DatabaseError(
            "DATABASE_URL is not configured. Set DATABASE_URL in .env or environment variables."
        )
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    elif url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    if "://" in url:
        scheme, rest = url.split("://", 1)
        if "@" in rest and scheme.startswith("postgresql"):
            userinfo, hostpart = rest.rsplit("@", 1)
            if ":" in userinfo:
                user, password = userinfo.split(":", 1)
                encoded_pw = quote(unquote(password), safe="")
                url = f"{scheme}://{user}:{encoded_pw}@{hostpart}"
    return url


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine(override_url: str | None = None) -> Engine:
    """Return a cached SQLAlchemy Engine (or build one for an explicit override URL)."""
    global _engine
    url = get_database_url(override_url)
    if override_url is not None:
        return create_engine(url, pool_pre_ping=True, future=True)
    if _engine is None:
        _engine = create_engine(url, pool_pre_ping=True, future=True)
    return _engine


def get_session_factory(override_url: str | None = None) -> sessionmaker[Session]:
    """Return a SQLAlchemy sessionmaker bound to the configured engine."""
    global _SessionLocal
    if override_url is not None:
        return sessionmaker(bind=get_engine(override_url), autoflush=False, autocommit=False, expire_on_commit=False)
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    return _SessionLocal


def reset_engine_cache() -> None:
    """Dispose and clear cached engine/session factory (useful in tests)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def init_db(override_url: str | None = None) -> None:
    """Verify database connectivity and create all Member 3 tables if missing."""
    from ml import db_models  # noqa: F401 - ensures ORM models are registered on Base.metadata

    engine = None
    try:
        engine = get_engine(override_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        Base.metadata.create_all(bind=engine)
    except DatabaseError:
        raise
    except Exception as exc:
        raise DatabaseError(f"PostgreSQL connection/initialization failed: {type(exc).__name__}") from exc
    finally:
        if override_url is not None and engine is not None:
            engine.dispose()


def check_db_connection(override_url: str | None = None) -> dict[str, Any]:
    """Check whether PostgreSQL is reachable without leaking credentials."""
    try:
        engine = get_engine(override_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"connected": True, "error": None}
    except Exception as exc:
        return {"connected": False, "error": f"{type(exc).__name__}"}


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy Session."""
    try:
        factory = get_session_factory()
    except DatabaseError as exc:
        raise DatabaseError(str(exc)) from exc
    session = factory()
    try:
        yield session
    finally:
        session.close()
