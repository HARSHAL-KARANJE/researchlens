# Database engine and sessions (SQLAlchemy 2.0).
#
# One engine per process (it owns the connection pool). A Session is one unit of work:
# the `session_scope()` context manager commits on success and rolls back on any error,
# so a request either saves everything or nothing.
#
# The same code runs on SQLite (a laptop, the tests) and PostgreSQL (Docker, production);
# only DATABASE_URL changes.

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import config.settings as cfg

_engine: Engine | None = None
_factory: sessionmaker[Session] | None = None


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        # A file path: make its folder. ":memory:" needs one shared connection
        path = url.split("///", 1)[-1]
        if path and path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        in_memory = path in ("", ":memory:")
        engine = create_engine(
            url,
            echo=cfg.DB_ECHO,
            connect_args={"check_same_thread": False},
            **({"poolclass": StaticPool} if in_memory else {}),
        )

        # SQLite ignores foreign keys unless asked, and needs WAL for a reader + a writer
        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(connection, _record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if not in_memory:
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        return engine
    # PostgreSQL: a small pool per process; pre_ping drops connections the server closed
    return create_engine(
        url,
        echo=cfg.DB_ECHO,
        pool_size=cfg.DB_POOL_SIZE,
        max_overflow=cfg.DB_POOL_SIZE,
        pool_pre_ping=True,
        future=True,
    )


def configure(url: str | None = None) -> Engine:
    """(Re)create the process-wide engine. Tests call it with their own database."""
    global _engine, _factory
    if _engine is not None:
        _engine.dispose()
    _engine = make_engine(url or cfg.DATABASE_URL)
    _factory = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def engine() -> Engine:
    if _engine is None:
        configure()
    assert _engine is not None
    return _engine


def new_session() -> Session:
    if _factory is None:
        configure()
    assert _factory is not None
    return _factory()


@contextmanager
def session_scope() -> Iterator[Session]:
    """One transaction: commit if the block succeeds, roll back if it raises."""
    session = new_session()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session (and transaction) per request."""
    with session_scope() as session:
        yield session
