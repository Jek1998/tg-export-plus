"""Согласованная запись истории, Raw и очереди миниатюр."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from conftest import make_chat, make_message
from telethon import types

from tg_export.history_capture import capture_message
from tg_export.state import ExportState
from tg_export.variant_worker import VariantWorker


def _tl(msg_id: int, *, bad_raw: bool = False):
    photo = types.Photo(
        id=99,
        access_hash=20,
        file_reference=b"reference",
        date=None,
        sizes=[
            types.PhotoSize(type="m", w=160, h=160, size=12_000),
            types.PhotoSize(type="x", w=800, h=800, size=100_000),
        ],
        dc_id=2,
    )
    return SimpleNamespace(
        id=msg_id,
        media=SimpleNamespace(photo=photo),
        to_dict=lambda: {
            "_": "Message",
            "id": msg_id,
            "date": datetime(2024, 1, 1, tzinfo=UTC),
            "bytes": object() if bad_raw else b"\x00\xff",
        },
    )


async def _count(state, table: str) -> int:
    async with state.db.execute(f"SELECT count(*) FROM {table}") as cur:
        row = await cur.fetchone()
    assert row is not None
    return row[0]


def _record(msg_id: int, tl=None):
    tl = _tl(msg_id) if tl is None else tl
    return make_message(id=msg_id, chat_id=7), capture_message(tl, account_id=42, chat_id=7)


@pytest.mark.asyncio
async def test_history_batch_writes_raw_sources_requests_and_one_static_job(tmp_path):
    """Два сообщения об одном фото дают один asset, variant и job."""
    async with ExportState(tmp_path / "state.db") as state:
        records = [_record(n) for n in (11, 12)]
        await state.store_history_batch(records)
        await state.store_history_batch(records)
        for table, expected in (
            ("messages", 2),
            ("message_raw", 2),
            ("media_assets", 1),
            ("media_sources", 2),
            ("media_variants", 1),
            ("media_requests", 2),
            ("media_jobs", 1),
        ):
            assert await _count(state, table) == expected
        async with state.db.execute("SELECT variant_key,role,thumb_type FROM media_variants") as cur:
            row = await cur.fetchone()
        assert row is not None
        assert tuple(row) == ("static:PhotoSize:m:160x160", "static", "m")
        async with state.db.execute("SELECT raw_json FROM message_raw WHERE msg_id=11") as cur:
            row = await cur.fetchone()
        assert row is not None
        assert json.loads(row[0])["bytes"] == {"$type": "bytes", "base64": "AP8="}
        async with state.db.execute("PRAGMA foreign_key_check") as cur:
            assert await cur.fetchall() == []


@pytest.mark.asyncio
async def test_history_batch_failure_rolls_back_all_rows(tmp_path, monkeypatch):
    """Сбой после первой записи откатывает сообщения и весь каталог."""
    async with ExportState(tmp_path / "state.db") as state:
        original = state._store_capture
        seen = 0

        async def fail_second(item):
            nonlocal seen
            seen += 1
            if seen == 2:
                raise RuntimeError("injected failure")
            await original(item)

        monkeypatch.setattr(state, "_store_capture", fail_second)
        with pytest.raises(RuntimeError, match="injected failure"):
            await state.store_history_batch([_record(n) for n in (11, 12)])
        for table in (
            "messages",
            "message_raw",
            "media_assets",
            "media_sources",
            "media_variants",
            "media_requests",
            "media_jobs",
        ):
            assert await _count(state, table) == 0


@pytest.mark.asyncio
async def test_file_registration_cannot_commit_half_written_history(tmp_path, monkeypatch):
    """Параллельный legacy commit ждёт завершения пакета Raw и каталога."""
    path = tmp_path / "state.db"
    async with ExportState(path) as state:
        entered = asyncio.Event()
        release = asyncio.Event()
        original = state._store_capture

        async def pause(item):
            entered.set()
            await release.wait()
            await original(item)

        monkeypatch.setattr(state, "_store_capture", pause)
        batch_task = asyncio.create_task(state.store_history_batch([_record(11)]))
        await asyncio.wait_for(entered.wait(), timeout=2)
        file_task = asyncio.create_task(state.register_file(99, 7, 11, 10, 10, "photo.jpg"))
        await asyncio.sleep(0)
        assert not file_task.done()
        with contextlib.closing(sqlite3.connect(path)) as reader:
            assert reader.execute("SELECT count(*) FROM messages").fetchone()[0] == 0
        release.set()
        await asyncio.gather(batch_task, file_task)
        assert await _count(state, "messages") == 1
        assert await _count(state, "message_raw") == 1
        assert await _count(state, "files") == 1


@pytest.mark.asyncio
async def test_raw_serialization_failure_is_explicit_and_history_survives(tmp_path):
    """Неизвестное поле Raw сохраняется как raw_failed без потери сообщения."""
    capture = capture_message(_tl(11, bad_raw=True), account_id=42, chat_id=7)
    assert capture.raw_json is None and capture.error_code == "raw_serialization_failed"
    async with ExportState(tmp_path / "state.db") as state:
        await state.store_history_batch([_record(11, _tl(11, bad_raw=True))])
        assert await _count(state, "messages") == 1
        async with state.db.execute("SELECT raw_status,error_code FROM message_raw") as cur:
            row = await cur.fetchone()
        assert row is not None
        assert tuple(row) == ("raw_failed", "raw_serialization_failed")


@pytest.mark.asyncio
async def test_no_safe_thumbnail_creates_no_download_job(tmp_path):
    """Единственный размер фото считается оригиналом и не попадает в очередь."""
    tl = _tl(11)
    tl.media.photo.sizes = [types.PhotoSize(type="x", w=800, h=800, size=100_000)]
    async with ExportState(tmp_path / "state.db") as state:
        await state.store_history_batch([_record(11, tl)])
        assert await _count(state, "media_variants") == 0
        assert await _count(state, "media_jobs") == 0
        async with state.db.execute("SELECT result,variant_id FROM media_requests") as cur:
            row = await cur.fetchone()
        assert row is not None and tuple(row) == ("no_thumbnail", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["legacy", "thumbnail_archive"])
async def test_history_walker_passes_preconversion_raw_to_batch(tmp_path, monkeypatch, profile):
    """Обход истории снимает Raw до конвертации и передаёт его в пакет."""
    import tg_export.exporter as exporter_module
    from tg_export.exporter import Exporter, ExportStats

    tl = SimpleNamespace(id=11, date=datetime(2024, 1, 1, tzinfo=UTC), media=None)
    tl.to_dict = lambda: {"_": "Message", "id": 11}

    calls = []

    async def messages(*_args, **kwargs):
        calls.append(kwargs)
        yield tl

    api = MagicMock()
    api.iter_messages = messages
    state = MagicMock()
    state.store_history_batch = AsyncMock()
    downloader = MagicMock()
    exporter = Exporter(
        api, state, MagicMock(), MagicMock(), downloader, "acc", account_id=42, profile=profile
    )

    def convert(value, chat_id):
        assert value is tl and chat_id == 7
        assert captured_before_conversion[0]
        return make_message(id=11, chat_id=7)

    original_capture = exporter_module.capture_message
    captured_before_conversion = [False]

    def capture(*args, **kwargs):
        captured_before_conversion[0] = True
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(exporter_module, "capture_message", capture)
    monkeypatch.setattr(exporter_module, "convert_message", convert)
    stats = ExportStats()
    await exporter._walk_messages(
        make_chat(id=7, name="Chat"),
        tmp_path,
        stats,
        iter_kwargs={},
        before_date_from=lambda _: False,
        progress_line=lambda: "",
        keep_service=True,
        media_config=MagicMock(),
        note_message=lambda _: None,
        stored_line=lambda: "",
    )
    state.store_history_batch.assert_awaited_once()
    saved = state.store_history_batch.await_args.args[0]
    assert saved[0][1].raw_json == '{"_":"Message","id":11}'
    assert calls == ([{"range_mode": True}] if profile == "thumbnail_archive" else [{}])


@pytest.mark.asyncio
async def test_worker_downloads_exact_thumbnail_and_verify_stays_offline(tmp_path):
    """Очередь запрашивает только m, а verify сверяет локальные байты без сети."""
    state_path = tmp_path / "state.db"
    async with ExportState(state_path) as state:
        await state.store_history_batch([_record(11)])
        client = MagicMock()
        client.get_messages = AsyncMock(return_value=_tl(11))
        client.download_file = AsyncMock(return_value=b"\xff\xd8photo\xff\xd9")
        worker = VariantWorker(SimpleNamespace(client=client), state, tmp_path)
        completed, byte_count, errors = await worker.run(7)
        assert (completed, byte_count, errors) == (1, 9, [])
        location = client.download_file.await_args.args[0]
        assert isinstance(location, types.InputPhotoFileLocation)
        assert location.thumb_size == "m"
        assert await worker.verify() == []
        assert client.download_file.await_count == 1
        (tmp_path / "media_variants" / "1.jpg").write_bytes(b"tampered")
        assert await worker.verify() == ["variant 1: corrupted"]
        assert client.download_file.await_count == 1
        assert await worker.retry_failed(7) == 1
        assert (await worker.run(7))[0] == 1
        assert await worker.verify() == []
        assert client.download_file.await_count == 2


@pytest.mark.asyncio
async def test_thumbnail_worker_tries_another_saved_source_without_changing_variant(tmp_path):
    """При недоступности первого сообщения повторяется только тот же размер миниатюры."""
    async with ExportState(tmp_path / "state.db") as state:
        await state.store_history_batch([_record(11), _record(12)])
        client = MagicMock()
        client.download_file = AsyncMock(return_value=b"\xff\xd8photo\xff\xd9")
        worker = VariantWorker(SimpleNamespace(client=client), state, tmp_path)
        first = (await worker.pending(7))[0].msg_id

        async def get_message(_chat_id, *, ids):
            return None if ids == first else _tl(ids)

        client.get_messages = get_message
        assert (await worker.run(7))[0] == 1
        assert client.download_file.await_count == 1
        assert client.download_file.await_args.args[0].thumb_size == "m"


@pytest.mark.asyncio
async def test_thumbnail_profile_never_calls_legacy_original_downloader(tmp_path):
    """Профиль миниатюр не передаёт вложение legacy-загрузчику оригинала."""
    from tg_export.exporter import Exporter, ExportStats
    from tg_export.models import FileInfo, MediaType, PhotoMedia

    downloader = MagicMock()
    downloader.download = AsyncMock()
    exporter = Exporter(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        downloader,
        "acc",
        account_id=42,
        profile="thumbnail_archive",
    )
    media = PhotoMedia(type=MediaType.photo, file=FileInfo(99, 100_000, "photo.jpg", "image/jpeg", None))
    await exporter._process_media(
        make_message(id=11, chat_id=7, media=media), _tl(11), tmp_path, ExportStats(), chat_id=7
    )
    downloader.download.assert_not_awaited()


def test_thumbnail_profile_selects_only_individually_named_chats():
    from tg_export.config import ChatRule, Config
    from tg_export.exporter import Exporter, ExportStats

    cfg = Config(chats=[ChatRule(id=7)])
    exporter = Exporter(
        MagicMock(), MagicMock(), cfg, MagicMock(), MagicMock(), "acc", profile="thumbnail_archive"
    )
    stats = ExportStats()
    chosen = exporter._select_chats([make_chat(id=7), make_chat(id=8)], stats)
    assert [chat.id for chat, _ in chosen] == [7]
    assert stats.chats_skipped == 1


@pytest.mark.asyncio
async def test_interrupted_ranged_history_does_not_advance_legacy_cursor(tmp_path, monkeypatch):
    """Прерывание между диапазонами сохраняет прежний курсор для повтора."""
    from tg_export.exporter import Exporter, ExportStats

    state = MagicMock()
    state.commit_phase_progress = AsyncMock()
    exporter = Exporter(
        MagicMock(), state, MagicMock(), MagicMock(), MagicMock(), "acc", profile="thumbnail_archive"
    )

    async def interrupted(*_args, **_kwargs):
        exporter._shutdown = True
        return False

    monkeypatch.setattr(exporter, "_walk_messages", interrupted)
    await exporter._fetch_old_messages(
        make_chat(id=7),
        tmp_path,
        ExportStats(),
        last_msg_id=20,
        oldest_msg_id=10,
        iter_kwargs={},
        before_date_from=lambda _: False,
        progress_line=lambda: "",
        media_config=MagicMock(),
    )
    state.commit_phase_progress.assert_not_awaited()


class _ChunkStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_original_fetch_requires_exact_source_and_enforces_stream_limit(tmp_path):
    """Явный original сверяет ID и останавливает поток на превышении лимита."""
    async with ExportState(tmp_path / "state.db") as state:
        await state.store_history_batch([_record(11)])
        client = MagicMock()
        changed = _tl(11)
        changed.media.photo.id = 100
        client.get_messages = AsyncMock(return_value=changed)
        client.iter_download = MagicMock()
        worker = VariantWorker(SimpleNamespace(client=client), state, tmp_path)
        with pytest.raises(ValueError, match="source_changed"):
            await worker.fetch_original(7, 11, max_bytes=100)
        client.iter_download.assert_not_called()

        unknown_size = _tl(11)
        unknown_size.media.photo.sizes = [types.PhotoSizeEmpty(type="x")]
        client.get_messages.return_value = unknown_size
        stream = _ChunkStream([b"1234", b"5678"])
        client.iter_download.return_value = stream
        with pytest.raises(ValueError, match="exceeds max_bytes"):
            await worker.fetch_original(7, 11, max_bytes=5)
        assert stream.closed
        assert not list((tmp_path / "media_variants").glob("*_original*"))
        async with state.db.execute("SELECT status FROM media_variants WHERE role='original'") as cur:
            failed = await cur.fetchone()
        assert failed is not None and failed[0] == "failed"

        client.iter_download.return_value = _ChunkStream([b"1234", b"5678"])
        target, size = await worker.fetch_original(7, 11, max_bytes=10)
        assert size == 8 and target.read_bytes() == b"12345678"
        location = client.iter_download.call_args.args[0]
        assert isinstance(location, types.InputPhotoFileLocation)
        assert location.thumb_size == "x"
        async with state.db.execute(
            "SELECT role,status,actual_size FROM media_variants WHERE role='original'"
        ) as cur:
            row = await cur.fetchone()
        assert row is not None and tuple(row) == ("original", "done", 8)


@pytest.mark.asyncio
async def test_backfill_uses_stored_message_ids_and_rejects_changed_media(tmp_path):
    """Backfill читает старую БД и не привязывает изменённое вложение."""
    from tg_export.models import FileInfo, MediaType, PhotoMedia

    async with ExportState(tmp_path / "state.db") as state:
        for msg_id in (11, 12):
            media = PhotoMedia(type=MediaType.photo, file=FileInfo(99, 100_000, None, None, None))
            await state.store_message(make_message(id=msg_id, chat_id=7, media=media))
        await state.commit()
        assert await state.count_backfill_candidates(7) == 2
        same = _tl(11)
        changed = _tl(12)
        changed.media.photo.id = 100
        client = MagicMock()
        client.get_messages = AsyncMock(return_value=[same, changed])
        worker = VariantWorker(SimpleNamespace(client=client), state, tmp_path)
        assert await worker.backfill(7, 42) == (1, 1)
        assert await state.count_backfill_candidates(7) == 1
        assert await _count(state, "media_sources") == 1
        assert await _count(state, "media_jobs") == 1


@pytest.mark.asyncio
async def test_offline_html_uses_saved_thumbnail_without_original(tmp_path):
    """HTML для видео показывает локальную картинку без тега video и сети."""
    from tg_export.config import OutputConfig
    from tg_export.html.renderer import HtmlRenderer
    from tg_export.models import DocumentMedia, FileInfo, MediaType
    from tg_export.state import month_reader

    doc = types.Document(
        id=99,
        access_hash=20,
        file_reference=b"ref",
        date=None,
        mime_type="video/mp4",
        size=10_000,
        dc_id=2,
        attributes=[],
        thumbs=[types.PhotoSize(type="m", w=160, h=160, size=100)],
    )
    tl = _tl(11)
    tl.media = SimpleNamespace(document=doc)
    media = DocumentMedia(type=MediaType.video, file=FileInfo(99, 10_000, "clip.mp4", "video/mp4", None))
    async with ExportState(tmp_path / "state.db") as state:
        await state.store_history_batch(
            [(make_message(id=11, chat_id=7, media=media), capture_message(tl, account_id=42, chat_id=7))]
        )
        client = MagicMock()
        client.get_messages = AsyncMock(return_value=tl)
        client.download_file = AsyncMock(return_value=b"\xff\xd8photo\xff\xd9")
        worker = VariantWorker(SimpleNamespace(client=client), state, tmp_path)
        assert (await worker.run(7))[0] == 1
        chat_dir = tmp_path / "unfiled" / "Chat_7"
        renderer = HtmlRenderer(output_dir=tmp_path, config=OutputConfig(path=str(tmp_path)))
        renderer.setup()
        with month_reader(state.db_path, 7) as load_month:
            renderer.render_chat_streaming(make_chat(id=7), ["2024-01"], load_month, chat_dir)
        html = (chat_dir / "messages_2024-01.html").read_text()
        assert "video preview" in html
        assert 'src="../../media_variants/1.jpg"' in html
        assert "Original not downloaded" in html
        assert "<video" not in html
        assert client.download_file.await_count == 1
