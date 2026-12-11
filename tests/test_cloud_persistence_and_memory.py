"""Database Persistence, Memory Policy, Recovery, and Migration Tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest

from capabilities.memory.store import MemoryStore
from core.conversation.service import ConversationService
from infrastructure.backups.backup_db import backup_sqlite, restore_sqlite
from infrastructure.database.models import OwnerAccount
from infrastructure.database.session import DatabaseManager
from security.authentication.auth import hash_password


def test_alembic_migrations_upgrade_head(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "alembic_test.db"
    monkeypatch.setenv("MAYA_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    cfg = Config("alembic.ini")
    command.upgrade(cfg, "head")
    db = DatabaseManager(f"sqlite:///{db_file.as_posix()}")
    assert db.health_check() is True


def test_conversation_persistence_across_restarts(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'persist.db').as_posix()}"
    db1 = DatabaseManager(db_url)
    db1.create_all()

    conv_svc = ConversationService()
    with db1.session_scope() as s:
        owner = OwnerAccount(username="owner", password_hash=hash_password("pw"))
        s.add(owner)
        s.flush()
        conv = conv_svc.create_conversation(s, owner.id, title="Project Plan", language="en")
        conv_svc.append_message(s, conv, "user", "Plan my sprint", language="en")
        conv_svc.append_message(s, conv, "assistant", "Here is a 3-step sprint plan.", language="en", provider="mock")
        conv_id = conv.id
        owner_id = owner.id

    # Re-open fresh DatabaseManager simulating container restart
    db2 = DatabaseManager(db_url)
    with db2.session_scope() as s:
        msgs = conv_svc.get_messages(s, owner_id, conv_id)
        assert len(msgs) == 2
        assert msgs[0].content == "Plan my sprint"
        assert msgs[1].provider == "mock"
        summary = conv_svc.summarize_locally(s, owner_id, conv_id)
        assert summary is not None and "Plan my sprint" in summary


def test_memory_crud_retrieval_privacy_and_retention(tmp_path: Path):
    db = DatabaseManager(f"sqlite:///{(tmp_path / 'mem.db').as_posix()}")
    db.create_all()
    mem = MemoryStore()

    with db.session_scope() as s:
        owner = OwnerAccount(username="owner", password_hash=hash_password("pw"))
        s.add(owner)
        s.flush()

        m1 = mem.add_memory(s, owner.id, "I prefer concise technical answers", category="preference", user_approved=True)
        m_unapproved = mem.add_memory(
            s, owner.id, "Unapproved guess", category="fact", provenance="assistant_proposed", user_approved=False
        )
        m_sensitive = mem.add_memory(
            s, owner.id, "Passport reminder", category="fact", privacy_level="sensitive", user_approved=True
        )
        m_expired = mem.add_memory(s, owner.id, "Old temporary note", category="fact", user_approved=True)
        m_expired.retention_expires_at = datetime.now(timezone.utc) - timedelta(days=1)
        s.flush()

        # Default retrieval excludes unapproved, sensitive, and expired memories
        recalled = mem.retrieve_relevant(s, owner.id, "technical answers passport", limit=10)
        recalled_ids = {x.id for x in recalled}
        assert m1.id in recalled_ids
        assert m_unapproved.id not in recalled_ids
        assert m_sensitive.id not in recalled_ids
        assert m_expired.id not in recalled_ids

        # Correction & soft deletion
        updated = mem.update_memory(s, owner.id, m1.id, content="I prefer concise Python answers")
        assert updated is not None and "Python" in updated.content
        assert mem.delete_memory(s, owner.id, m1.id, hard_delete=False) is True
        assert all(x.id != m1.id for x in mem.list_memories(s, owner.id))

        # Retention purge
        purged = mem.purge_expired(s, owner.id)
        assert purged == 1


def test_sqlite_backup_and_recovery(tmp_path: Path):
    db_file = tmp_path / "live.db"
    db = DatabaseManager(f"sqlite:///{db_file.as_posix()}")
    db.create_all()
    with db.session_scope() as s:
        s.add(OwnerAccount(username="owner", password_hash=hash_password("pw")))

    backup_file = backup_sqlite(db_file, tmp_path / "backups")
    assert backup_file.exists()
    db.engine.dispose()

    # Simulate corruption/data wipe on live db then restore
    db_file.write_bytes(b"corrupted")
    restore_sqlite(backup_file, db_file)

    restored_db = DatabaseManager(f"sqlite:///{db_file.as_posix()}")
    assert restored_db.health_check() is True
    with restored_db.session_scope() as s:
        assert s.query(OwnerAccount).count() == 1
