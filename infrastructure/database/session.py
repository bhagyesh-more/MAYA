"""MAYA Database Engine and Session Lifecycle Manager."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from infrastructure.database.models import Base


class DatabaseManager:
    """Manages SQLAlchemy Engine, session factory, and schema initialization."""

    def __init__(self, database_url: str, echo: bool = False):
        self.database_url = database_url
        connect_args = {}
        if database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
            # Ensure directory exists for file-backed SQLite
            if ":///" in database_url and not database_url.endswith(":memory:"):
                raw_path = database_url.split(":///", 1)[1]
                db_path = Path(raw_path)
                if db_path.parent:
                    db_path.parent.mkdir(parents=True, exist_ok=True)

        self.engine: Engine = create_engine(
            database_url,
            echo=echo,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )

        if database_url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _enable_sqlite_fk(dbapi_conn, _connection_record):
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def create_all(self) -> None:
        """Creates all ORM tables (and enables pgvector extension when using PostgreSQL)."""
        if self.database_url.startswith("postgres"):
            try:
                with self.engine.begin() as conn:
                    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            except Exception:
                # Non-superuser managed Postgres may disallow extension creation or lack pgvector
                pass
        Base.metadata.create_all(bind=self.engine)

    def health_check(self) -> bool:
        """Executes lightweight SELECT 1 health probe."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Transactional session context manager."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
