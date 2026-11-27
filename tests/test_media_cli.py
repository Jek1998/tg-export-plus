"""Офлайн команды каталога медиа не открывают Telegram-соединение."""

from __future__ import annotations

import contextlib
import sqlite3

import pytest
from conftest import make_message

from tg_export.cli import media as media_cli
from tg_export.config import Config, OutputConfig
from tg_export.state import SCHEMA_SQL, UNKNOWN_MONTH_KEY, ExportState, month_reader


@pytest.mark.asyncio
async def test_render_rebuilds_chat_from_sqlite_without_api(tmp_path, monkeypatch):
    """Повторный HTML-рендер использует только каталог и сообщения на диске."""
    async with ExportState(tmp_path / "state.db") as state:
        await state.cache_catalog(7, "Chat", "personal", None, None, 1, None, False, False, False, False)
        await state.store_message(make_message(id=11, chat_id=7, text="offline"))
        await state.commit()

        @contextlib.asynccontextmanager
        async def opened(*_args, **_kwargs):
            yield state, tmp_path, "acc"

        monkeypatch.setattr(media_cli.common, "opened_state", opened)
        cfg = Config(output=OutputConfig(path=str(tmp_path)))
        monkeypatch.setattr(media_cli.common, "resolve_output", lambda *_: ("acc", cfg, tmp_path))
        assert await media_cli._render(None, None, None, 7) == 0
        html = (tmp_path / "unfiled" / "Chat_7" / "messages_2024-01.html").read_text()
        assert "offline" in html


@pytest.mark.asyncio
async def test_backfill_dry_run_reads_db_without_connecting(tmp_path, monkeypatch):
    """Предварительная оценка backfill не создаёт сессию и не меняет БД."""
    async with ExportState(tmp_path / "state.db") as state:

        @contextlib.asynccontextmanager
        async def opened(*_args, **_kwargs):
            yield state, tmp_path, "acc"

        def forbidden(*_args, **_kwargs):
            raise AssertionError("Telegram connection was opened")

        monkeypatch.setattr(media_cli.common, "opened_state", opened)
        monkeypatch.setattr(media_cli.common, "connected_api", forbidden)
        assert await media_cli._backfill(None, None, None, 7, dry_run=True, yes=False) == 0


@pytest.mark.asyncio
async def test_retry_dry_run_does_not_connect_or_change_jobs(tmp_path, monkeypatch):
    from test_history_capture import _tl

    from tg_export.history_capture import capture_message

    async with ExportState(tmp_path / "state.db") as state:
        await state.store_history_batch(
            [(make_message(id=11, chat_id=7), capture_message(_tl(11), account_id=42, chat_id=7))]
        )
        await state.db.execute("UPDATE media_jobs SET status='failed'")
        await state.commit()

        @contextlib.asynccontextmanager
        async def opened(*_args, **_kwargs):
            yield state, tmp_path, "acc"

        monkeypatch.setattr(media_cli.common, "opened_state", opened)
        monkeypatch.setattr(
            media_cli.common, "connected_api", lambda *_: pytest.fail("Telegram connection was opened")
        )
        assert await media_cli._retry(None, None, None, 7, dry_run=True, yes=False) == 0
        async with state.db.execute("SELECT status FROM media_jobs") as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == "failed"


@pytest.mark.asyncio
async def test_legacy_backfill_count_is_read_only(tmp_path):
    """Оценка старой v1 базы не создаёт схему v2 или резервную копию."""
    path = tmp_path / "old.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute("PRAGMA user_version=1")
        conn.execute("INSERT INTO messages(chat_id,msg_id,media_type) VALUES (7,11,'photo')")
        conn.commit()
    async with ExportState(path, read_only=True) as state:
        assert await state.count_backfill_candidates(7) == 1
        with pytest.raises(sqlite3.OperationalError):
            await state.db.execute("INSERT INTO messages(chat_id,msg_id) VALUES (7,12)")
    with month_reader(path, 7) as load_month:
        assert [message.id for message in load_month(UNKNOWN_MONTH_KEY)] == [11]
    assert not (tmp_path / "old.db.pre-v2.bak").exists()
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
