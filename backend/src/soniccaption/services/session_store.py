"""
Relational Session, Audio BLOB, Reminder, and Alert Store (MySQL / SQLite).

Uses SQLAlchemy Core so production defaults cleanly to MySQL (`SONICCAPTION_DATABASE_URL`,
e.g. `mysql+pymysql://...`) while keeping zero-config SQLite fallback (`SONICCAPTION_DB_PATH`
or `backend/data/soniccaption.db`) for offline execution and isolated test runs.

Recorded WAV audio bytes are persisted directly inside the `session_audio` child table
(`FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE`) so audio storage
and deletion are completely transactional with zero loose `.wav` files on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    case,
    create_engine,
    delete,
    event,
    exists,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.mysql import LONGBLOB, LONGTEXT
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.pool import NullPool

DEFAULT_DB_PATH = Path(__file__).resolve().parents[3] / "data" / "soniccaption.db"

_LONG_TEXT = Text().with_variant(LONGTEXT(), "mysql")
_LONG_BLOB = LargeBinary().with_variant(LONGBLOB(), "mysql")

metadata = MetaData()

sessions_table = Table(
    "sessions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", String(64), nullable=False),
    Column("filename", String(255), nullable=False),
    Column("source_type", String(64), nullable=False, index=True),
    Column("duration", Float, nullable=False),
    Column("speech_source", String(128), nullable=False),
    Column("vad_speech_ratio", Float, nullable=False, default=0.0),
    Column("snr_before_db", Float, nullable=False, default=0.0),
    Column("snr_after_db", Float, nullable=False, default=0.0),
    Column("denoised", Integer, nullable=False, default=0),
    Column("summary", _LONG_TEXT, nullable=False, default=""),
    Column("agent_reply", _LONG_TEXT, nullable=False, default=""),
    Column("timeline_json", _LONG_TEXT, nullable=False),
    Column("metrics_json", _LONG_TEXT, nullable=False),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4",
)

session_audio_table = Table(
    "session_audio",
    metadata,
    Column(
        "session_id",
        Integer,
        ForeignKey("sessions.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("mime_type", String(64), nullable=False, default="audio/wav"),
    Column("sample_rate", Integer, nullable=False, default=16000),
    Column("channels", Integer, nullable=False, default=1),
    Column("duration_s", Float, nullable=False, default=0.0),
    Column("size_bytes", Integer, nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("audio_bytes", _LONG_BLOB, nullable=False),
    Column("created_at", String(64), nullable=False),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4",
)

reminders_table = Table(
    "reminders",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column(
        "session_id",
        Integer,
        ForeignKey("sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    ),
    Column("title", String(512), nullable=False),
    Column("due_time", String(128), nullable=False, default="Soon"),
    Column("priority", String(32), nullable=False, default="medium"),
    Column("trigger_source", String(64), nullable=False, default="speech_action"),
    Column("status", String(32), nullable=False, default="pending"),
    Column("created_at", String(64), nullable=False),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4",
)

alerts_table = Table(
    "alerts",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", String(64), nullable=False),
    Column("event_label", String(128), nullable=False),
    Column("confidence", Float, nullable=False),
    Column("severity", String(32), nullable=False, default="medium"),
    Column("snippet_text", _LONG_TEXT, nullable=False, default=""),
    mysql_engine="InnoDB",
    mysql_charset="utf8mb4",
)

_ENGINE_LOCK = threading.Lock()
_ENGINE_CACHE: Dict[str, Engine] = {}
_INITIALIZED_URLS: set[str] = set()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _resolve_url(db_path: Path | str | None = None, db_url: Optional[str] = None) -> str:
    """Resolve target SQLAlchemy URL while keeping explicit/test SQLite paths isolated."""
    if db_url:
        return str(db_url).strip()
    if db_path is not None:
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{p.resolve().as_posix()}"

    env_db_path = (os.environ.get("SONICCAPTION_DB_PATH") or "").strip()
    if env_db_path:
        p = Path(env_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{p.resolve().as_posix()}"

    env_url = (
        os.environ.get("SONICCAPTION_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or ""
    ).strip()
    if env_url:
        return env_url

    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.resolve().as_posix()}"


def _ensure_mysql_database_exists(url_str: str) -> None:
    url = make_url(url_str)
    db_name = url.database
    if not db_name or not url.drivername.startswith("mysql"):
        return
    import pymysql

    safe_db = db_name.replace("`", "``")
    conn = pymysql.connect(
        host=url.host or "127.0.0.1",
        port=int(url.port or 3306),
        user=url.username or "root",
        password=url.password or "",
        charset="utf8mb4",
        connect_timeout=5,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{safe_db}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        conn.commit()
    finally:
        conn.close()


def _get_engine(db_path: Path | str | None = None, db_url: Optional[str] = None) -> Engine:
    url_str = _resolve_url(db_path=db_path, db_url=db_url)
    url = make_url(url_str)
    is_sqlite = url.get_backend_name() == "sqlite"

    with _ENGINE_LOCK:
        engine = _ENGINE_CACHE.get(url_str)
        if engine is None:
            if url.get_backend_name() == "mysql":
                _ensure_mysql_database_exists(url_str)
                engine = create_engine(
                    url_str,
                    pool_pre_ping=True,
                    pool_recycle=1800,
                    future=True,
                )
            elif is_sqlite:
                engine = create_engine(
                    url_str,
                    connect_args={"check_same_thread": False},
                    poolclass=NullPool,
                    future=True,
                )

                @event.listens_for(engine, "connect")
                def _enable_sqlite_fk(dbapi_conn, _record):
                    cur = dbapi_conn.cursor()
                    cur.execute("PRAGMA foreign_keys = ON")
                    cur.close()
            else:
                engine = create_engine(url_str, pool_pre_ping=True, future=True)

            _ENGINE_CACHE[url_str] = engine

        if is_sqlite or url_str not in _INITIALIZED_URLS:
            metadata.create_all(engine)
            _INITIALIZED_URLS.add(url_str)

        return engine


def get_database_info(
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Return non-secret metadata describing the active relational storage backend."""
    url_str = _resolve_url(db_path=db_path, db_url=db_url)
    url = make_url(url_str)
    backend = url.get_backend_name()
    if backend == "sqlite":
        target = str(url.database or DEFAULT_DB_PATH)
    else:
        host = url.host or "127.0.0.1"
        port = url.port or 3306
        target = f"{host}:{port}/{url.database}"
    return {
        "backend": backend,
        "target": target,
        "audio_storage": "session_audio_blob_cascade",
    }


def _row_to_session(row: Any) -> Dict[str, Any]:
    item = dict(row)
    item["denoised"] = bool(item["denoised"])
    item["has_audio"] = bool(item.get("has_audio", False))
    item["timeline"] = json.loads(item.pop("timeline_json"))
    item["metrics"] = json.loads(item.pop("metrics_json"))
    return item


def _upsert_audio_on_conn(
    conn: Any,
    session_id: int,
    audio_bytes: bytes,
    *,
    mime_type: str = "audio/wav",
    sample_rate: int = 16000,
    channels: int = 1,
    duration_s: float = 0.0,
) -> None:
    payload = bytes(audio_bytes)
    digest = hashlib.sha256(payload).hexdigest()
    conn.execute(delete(session_audio_table).where(session_audio_table.c.session_id == int(session_id)))
    conn.execute(
        insert(session_audio_table).values(
            session_id=int(session_id),
            mime_type=mime_type,
            sample_rate=int(sample_rate),
            channels=int(channels),
            duration_s=float(duration_s),
            size_bytes=len(payload),
            sha256=digest,
            audio_bytes=payload,
            created_at=_utc_now(),
        )
    )


def save_session(
    *,
    filename: str,
    source_type: str,
    duration: float,
    speech_source: str,
    vad_speech_ratio: float,
    snr_before_db: float,
    snr_after_db: float,
    denoised: bool,
    summary: str,
    agent_reply: str = "",
    timeline: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    audio_bytes: Optional[bytes] = None,
    audio_sample_rate: int = 16000,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> int:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        res = conn.execute(
            insert(sessions_table).values(
                created_at=_utc_now(),
                filename=filename,
                source_type=source_type,
                duration=float(duration),
                speech_source=speech_source,
                vad_speech_ratio=float(vad_speech_ratio),
                snr_before_db=float(snr_before_db),
                snr_after_db=float(snr_after_db),
                denoised=1 if denoised else 0,
                summary=summary,
                agent_reply=agent_reply,
                timeline_json=json.dumps(timeline),
                metrics_json=json.dumps(metrics),
            )
        )
        session_id = int(res.inserted_primary_key[0])
        if audio_bytes:
            _upsert_audio_on_conn(
                conn,
                session_id,
                audio_bytes,
                sample_rate=int(audio_sample_rate),
                duration_s=float(duration),
            )
        return session_id


def save_session_audio(
    session_id: int,
    audio_bytes: bytes,
    *,
    mime_type: str = "audio/wav",
    sample_rate: int = 16000,
    channels: int = 1,
    duration_s: float = 0.0,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> None:
    if not audio_bytes:
        return
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        _upsert_audio_on_conn(
            conn,
            int(session_id),
            audio_bytes,
            mime_type=mime_type,
            sample_rate=int(sample_rate),
            channels=int(channels),
            duration_s=float(duration_s),
        )


def get_session_audio(
    session_id: int,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.connect() as conn:
        row = conn.execute(
            select(session_audio_table).where(session_audio_table.c.session_id == int(session_id))
        ).mappings().first()
    if not row:
        return None
    item = dict(row)
    item["audio_bytes"] = bytes(item["audio_bytes"])
    return item


def has_session_audio(
    session_id: int,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> bool:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.connect() as conn:
        row = conn.execute(
            select(session_audio_table.c.session_id).where(
                session_audio_table.c.session_id == int(session_id)
            )
        ).first()
    return row is not None


def list_sessions(
    search: str = "",
    limit: int = 50,
    exclude_source_types: Optional[tuple[str, ...]] = None,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    q = f"%{search.strip().lower()}%"
    has_audio_expr = exists(
        select(session_audio_table.c.session_id).where(
            session_audio_table.c.session_id == sessions_table.c.id
        )
    ).label("has_audio")
    stmt = (
        select(sessions_table, has_audio_expr)
        .where(
            func.lower(sessions_table.c.filename).like(q)
            | func.lower(sessions_table.c.summary).like(q)
            | func.lower(sessions_table.c.timeline_json).like(q)
        )
        .order_by(sessions_table.c.id.desc())
        .limit(int(limit))
    )
    if exclude_source_types:
        stmt = stmt.where(~sessions_table.c.source_type.in_(list(exclude_source_types)))

    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [_row_to_session(r) for r in rows]


def get_session(
    session_id: int,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    has_audio_expr = exists(
        select(session_audio_table.c.session_id).where(
            session_audio_table.c.session_id == sessions_table.c.id
        )
    ).label("has_audio")
    with engine.connect() as conn:
        row = conn.execute(
            select(sessions_table, has_audio_expr).where(sessions_table.c.id == int(session_id))
        ).mappings().first()
    return _row_to_session(row) if row else None


def rename_session(
    session_id: int,
    filename: str,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    clean = str(filename or "").strip()
    if not clean:
        return None
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        conn.execute(
            update(sessions_table)
            .where(sessions_table.c.id == int(session_id))
            .values(filename=clean)
        )
    return get_session(session_id, db_path=db_path, db_url=db_url)


def delete_session(
    session_id: int,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> bool:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        res = conn.execute(delete(sessions_table).where(sessions_table.c.id == int(session_id)))
        return res.rowcount > 0


def add_reminder(
    *,
    title: str,
    due_time: str = "Today",
    priority: str = "medium",
    trigger_source: str = "speech_action",
    session_id: Optional[int] = None,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    fk_session_id = int(session_id) if session_id and int(session_id) > 0 else None
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        res = conn.execute(
            insert(reminders_table).values(
                session_id=fk_session_id,
                title=title.strip(),
                due_time=due_time.strip() or "Soon",
                priority=priority,
                trigger_source=trigger_source,
                status="pending",
                created_at=now,
            )
        )
        rid = int(res.inserted_primary_key[0])
        row = conn.execute(
            select(reminders_table).where(reminders_table.c.id == rid)
        ).mappings().first()
    return dict(row)


def list_reminders(
    status: Optional[str] = None,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    stmt = select(reminders_table)
    if status:
        stmt = stmt.where(reminders_table.c.status == status).order_by(reminders_table.c.id.desc())
    else:
        pending_first = case((reminders_table.c.status == "pending", 0), else_=1)
        stmt = stmt.order_by(pending_first, reminders_table.c.id.desc())
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [dict(r) for r in rows]


def update_reminder_status(
    reminder_id: int,
    status: str,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if status not in ("pending", "completed"):
        raise ValueError("status must be 'pending' or 'completed'")
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        conn.execute(
            update(reminders_table)
            .where(reminders_table.c.id == int(reminder_id))
            .values(status=status)
        )
        row = conn.execute(
            select(reminders_table).where(reminders_table.c.id == int(reminder_id))
        ).mappings().first()
    return dict(row) if row else None


def delete_reminder(
    reminder_id: int,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> bool:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        res = conn.execute(delete(reminders_table).where(reminders_table.c.id == int(reminder_id)))
        return res.rowcount > 0


def log_alert(
    *,
    event_label: str,
    confidence: float,
    severity: str,
    snippet_text: str,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now()
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.begin() as conn:
        res = conn.execute(
            insert(alerts_table).values(
                created_at=now,
                event_label=event_label,
                confidence=float(confidence),
                severity=severity,
                snippet_text=snippet_text,
            )
        )
        aid = int(res.inserted_primary_key[0])
        row = conn.execute(select(alerts_table).where(alerts_table.c.id == aid)).mappings().first()
    return dict(row)


def list_alerts(
    limit: int = 40,
    db_path: Path | str | None = None,
    db_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    engine = _get_engine(db_path=db_path, db_url=db_url)
    with engine.connect() as conn:
        rows = conn.execute(
            select(alerts_table).order_by(alerts_table.c.id.desc()).limit(int(limit))
        ).mappings().all()
    return [dict(r) for r in rows]
