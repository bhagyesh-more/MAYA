"""MAYA Database Backup & Recovery Utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sqlite3
import subprocess


def backup_sqlite(source_db: Path, backup_dir: Path) -> Path:
    """Performs an online hot-backup of a SQLite database using sqlite3.backup()."""
    if not source_db.exists():
        raise FileNotFoundError(f"Source database not found: {source_db}")
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = backup_dir / f"maya_sqlite_{ts}.db"
    src_conn = sqlite3.connect(str(source_db))
    dst_conn = sqlite3.connect(str(dest))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dest


def restore_sqlite(backup_file: Path, target_db: Path) -> None:
    """Restores a SQLite backup file atomically."""
    if not backup_file.exists():
        raise FileNotFoundError(f"Backup file not found: {backup_file}")
    target_db.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_db.with_suffix(".restore.tmp")
    shutil.copy2(backup_file, tmp)
    tmp.replace(target_db)


def build_pg_dump_command(database_url: str, output_file: Path) -> list[str]:
    """Builds a pg_dump invocation for PostgreSQL backups (without executing automatically)."""
    clean_url = database_url.replace("postgresql+psycopg://", "postgresql://")
    return ["pg_dump", "--format=custom", f"--file={output_file}", clean_url]
