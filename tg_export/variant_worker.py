"""Download queued, revalidated thumbnail variants without original fallback."""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from telethon import types

from tg_export.api import one_message
from tg_export.history_capture import capture_message
from tg_export.thumbnails import ThumbnailUnavailable, fetch_thumbnail, select_thumbnail


@dataclass(frozen=True)
class PendingVariant:
    variant_id: int
    variant_key: str
    asset_kind: str
    telegram_id: int
    chat_id: int
    msg_id: int


def _source_media(message: Any) -> types.Photo | types.Document | None:
    wrapper = getattr(message, "media", None)
    photo = getattr(wrapper, "photo", None)
    if isinstance(photo, types.Photo):
        return photo
    document = getattr(wrapper, "document", None)
    return document if isinstance(document, types.Document) else None


def variant_key(selection) -> str:
    """Use the same stable key as the history catalog writer."""
    return (
        f"{selection.kind}:{selection.constructor}:{selection.thumb_type}:"
        f"{selection.width}x{selection.height}"
    )


class VariantWorker:
    """Materialize only the exact static or embedded variant already queued."""

    def __init__(self, api: Any, state: Any, archive_root: Path) -> None:
        self.api = api
        self.state = state
        self.archive_root = archive_root

    def _safe_target(self, relative: Path) -> Path:
        root = self.archive_root.resolve()
        target = root / relative
        if not target.parent.resolve().is_relative_to(root):
            raise ValueError("media directory escapes archive root")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    async def pending(self, chat_id: int | None = None, *, limit: int = 1000) -> list[PendingVariant]:
        where = "AND s.chat_id=?" if chat_id is not None else ""
        args = (chat_id, limit) if chat_id is not None else (limit,)
        async with self.state.db.execute(
            "SELECT j.variant_id,v.variant_key,a.asset_kind,a.telegram_id,s.chat_id,s.msg_id "
            "FROM media_jobs j JOIN media_variants v ON v.variant_id=j.variant_id "
            "JOIN media_assets a ON a.asset_id=v.asset_id "
            "JOIN media_sources s ON s.asset_id=a.asset_id "
            "WHERE j.status='pending' AND v.role IN ('static','embedded') "
            f"{where} GROUP BY j.variant_id ORDER BY j.priority DESC,j.variant_id LIMIT ?",
            args,
        ) as cur:
            rows = await cur.fetchall()
        return [PendingVariant(*row) for row in rows]

    async def run(self, chat_id: int | None = None) -> tuple[int, int, list[str]]:
        """Drain a bounded page of jobs and return count, bytes and failures."""
        errors = []
        completed = 0
        byte_count = 0
        while jobs := await self.pending(chat_id):
            for job in jobs:
                try:
                    byte_count += await self._run_one(job)
                    completed += 1
                except Exception as exc:
                    code = (
                        str(exc).replace(" ", "_")
                        if isinstance(exc, ThumbnailUnavailable)
                        else type(exc).__name__
                    )
                    await self.state.db.execute(
                        "UPDATE media_jobs SET status='failed',last_error_code=?,"
                        "updated_at=? WHERE variant_id=?",
                        (code, datetime.now(UTC).isoformat(), job.variant_id),
                    )
                    await self.state.commit()
                    errors.append(f"variant {job.variant_id}: {code}")
        return completed, byte_count, errors

    async def run_into_stats(self, chat_id: int, stats: Any) -> bool:
        """Drain one chat and account for its completed previews."""
        completed, byte_count, errors = await self.run(chat_id)
        stats.files_downloaded += completed
        stats.data_size += byte_count
        stats.errors.extend(errors)
        return bool(completed)

    async def verify(self) -> list[str]:
        """Check completed variants against local bytes, without network calls."""
        async with self.state.db.execute(
            "SELECT variant_id,local_path,actual_size,sha256 FROM media_variants WHERE status='done'"
        ) as cur:
            rows = await cur.fetchall()
        root = self.archive_root.resolve()
        errors = []
        for variant_id, relative, size, digest in rows:
            target = (root / relative).resolve() if relative else root
            if not relative or not target.is_relative_to(root) or not target.is_file():
                code = "missing"
            elif size != target.stat().st_size or digest != await asyncio.to_thread(self._sha256, target):
                code = "corrupted"
            else:
                continue
            await self.state.db.execute(
                "UPDATE media_variants SET status='failed',last_error_code=? WHERE variant_id=?",
                (code, variant_id),
            )
            errors.append(f"variant {variant_id}: {code}")
        if errors:
            await self.state.commit()
        return errors

    async def backfill(self, chat_id: int, account_id: int) -> tuple[int, int]:
        """Reinspect stored legacy message IDs in bounded metadata batches."""
        captured = 0
        unavailable = 0
        after_id = 0
        while candidates := await self.state.backfill_candidates(chat_id, after_id=after_id):
            after_id = candidates[-1].id
            answered = await self.api.client.get_messages(chat_id, ids=[msg.id for msg in candidates])
            if not isinstance(answered, list):
                answered = [answered]
            found = {item.id: item for item in answered if item is not None}
            records = []
            for saved in candidates:
                tl_msg = found.get(saved.id)
                media = _source_media(tl_msg)
                old_file = getattr(saved.media, "file", None)
                if media is None or old_file is None or old_file.id != media.id:
                    unavailable += 1
                    continue
                records.append(
                    (
                        saved,
                        await asyncio.to_thread(
                            capture_message, tl_msg, account_id=account_id, chat_id=chat_id
                        ),
                    )
                )
            if records:
                await self.state.store_history_batch(records)
                captured += len(records)
        return captured, unavailable

    async def retry_failed(self, chat_id: int) -> int:
        """Requeue failed thumbnails only; originals require a fresh explicit fetch."""
        ids = await self.failed_thumbnail_ids(chat_id)
        for variant_id in ids:
            await self.state.db.execute(
                "UPDATE media_jobs SET status='pending',last_error_code=NULL WHERE variant_id=?",
                (variant_id,),
            )
            await self.state.db.execute(
                "UPDATE media_variants SET status='pending',last_error_code=NULL WHERE variant_id=?",
                (variant_id,),
            )
        if ids:
            await self.state.commit()
        return len(ids)

    async def failed_thumbnail_ids(self, chat_id: int) -> list[int]:
        """List retry candidates without modifying the archive."""
        async with self.state.db.execute(
            "SELECT DISTINCT j.variant_id FROM media_jobs j "
            "JOIN media_variants v ON v.variant_id=j.variant_id "
            "JOIN media_sources s ON s.asset_id=v.asset_id "
            "WHERE s.chat_id=? AND v.role IN ('static','embedded') "
            "AND (j.status='failed' OR v.status='failed')",
            (chat_id,),
        ) as cur:
            return [row[0] for row in await cur.fetchall()]

    async def fetch_original(self, chat_id: int, msg_id: int, *, max_bytes: int) -> tuple[Path, int]:
        """Download one explicitly requested original, enforcing a stream cap."""
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        async with self.state.db.execute(
            "SELECT a.asset_id,a.account_id,a.asset_kind,a.telegram_id,a.original_size "
            "FROM media_sources s JOIN media_assets a ON a.asset_id=s.asset_id "
            "WHERE s.chat_id=? AND s.msg_id=? ORDER BY s.source_id DESC LIMIT 1",
            (chat_id, msg_id),
        ) as cur:
            asset = await cur.fetchone()
        if asset is None:
            raise ValueError("message has no catalog source; run media backfill first")
        asset_id, account_id, kind, telegram_id, expected_size = asset
        if expected_size is not None and expected_size > max_bytes:
            raise ValueError("known original exceeds max_bytes")
        message = one_message(await self.api.client.get_messages(chat_id, ids=msg_id))
        source = _source_media(message)
        if (
            source is None
            or source.id != telegram_id
            or ("photo" if isinstance(source, types.Photo) else "document") != kind
        ):
            raise ValueError("source_changed")
        if isinstance(source, types.Photo):
            sizes = source.sizes or []
            if not sizes or not getattr(sizes[-1], "type", None):
                raise ValueError("photo original size unavailable")
            last = sizes[-1]
            if isinstance(last, types.PhotoSize):
                expected_size = last.size
            elif isinstance(last, types.PhotoSizeProgressive) and last.sizes:
                expected_size = max(last.sizes)
            if expected_size is not None and expected_size > max_bytes:
                raise ValueError("known original exceeds max_bytes")
            location = types.InputPhotoFileLocation(
                source.id, source.access_hash, source.file_reference, sizes[-1].type
            )
            suffix = ".jpg"
        else:
            location = types.InputDocumentFileLocation(
                source.id, source.access_hash, source.file_reference, ""
            )
            suffix = ".mp4" if source.mime_type == "video/mp4" else ".bin"
        await self.state.db.execute(
            "INSERT INTO media_variants(asset_id,variant_key,role,status) "
            "VALUES (?,'original','original','pending') "
            "ON CONFLICT(asset_id,variant_key) DO NOTHING",
            (asset_id,),
        )
        async with self.state.db.execute(
            "SELECT variant_id FROM media_variants WHERE asset_id=? AND variant_key='original'", (asset_id,)
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        variant_id = row[0]
        now = datetime.now(UTC).isoformat()
        await self.state.db.execute(
            "INSERT INTO media_requests(asset_id,variant_id,desired_role,requested_by,policy_digest,"
            "dedupe_key,result,requested_at,updated_at) "
            "VALUES (?,?,'original','explicit_fetch',?,?,'selected',?,?)",
            (asset_id, variant_id, f"explicit:max:{max_bytes}", uuid.uuid4().hex, now, now),
        )
        await self.state.commit()
        relative = Path("media_variants") / f"{variant_id}_original{suffix}"
        target = self._safe_target(relative)
        try:
            count, digest = await self._stream_original(
                location, source.dc_id, target, max_bytes=max_bytes, expected_size=expected_size
            )
        except Exception as exc:
            await self.state.db.execute(
                "UPDATE media_variants SET status='failed',last_error_code=? WHERE variant_id=?",
                (type(exc).__name__, variant_id),
            )
            await self.state.db.execute(
                "UPDATE media_requests SET result='blocked',updated_at=? "
                "WHERE variant_id=? AND requested_by='explicit_fetch' AND result='selected'",
                (datetime.now(UTC).isoformat(), variant_id),
            )
            await self.state.commit()
            raise
        now = datetime.now(UTC).isoformat()
        await self.state.db.execute(
            "UPDATE media_variants SET status='done',local_path=?,actual_size=?,sha256=?,"
            "downloaded_at=?,last_error_code=NULL WHERE variant_id=?",
            (str(relative), count, digest, now, variant_id),
        )
        await self.state.db.execute(
            "UPDATE media_requests SET result='satisfied',updated_at=? "
            "WHERE variant_id=? AND requested_by='explicit_fetch' AND result='selected'",
            (now, variant_id),
        )
        await self.state.commit()
        return target, count

    async def _stream_original(
        self, location: Any, dc_id: int, target: Path, *, max_bytes: int, expected_size: int | None
    ) -> tuple[int, str]:
        fd, name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".partial", dir=target.parent)
        staging = Path(name)
        stream = None
        count = 0
        digest = hashlib.sha256()
        try:
            stream = self.api.client.iter_download(
                location,
                request_size=min(64 * 1024, max_bytes + 1),
                file_size=expected_size,
                dc_id=dc_id,
            )
            with os.fdopen(fd, "wb") as output:
                fd = -1
                async for chunk in stream:
                    count += len(chunk)
                    if count > max_bytes:
                        raise ValueError("original exceeds max_bytes during download")
                    output.write(chunk)
                    digest.update(chunk)
                output.flush()
                os.fsync(output.fileno())
            if not count or (expected_size is not None and count != expected_size):
                raise ValueError("original size mismatch")
            os.replace(staging, target)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                if stream is not None:
                    close = getattr(stream, "close", None)
                    if close is not None:
                        await close()
            finally:
                staging.unlink(missing_ok=True)
        return count, digest.hexdigest()

    async def _run_one(self, job: PendingVariant) -> int:
        data = await self._exact_thumbnail_bytes(job)
        if not data:
            raise ThumbnailUnavailable("empty thumbnail")
        if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
            raise ThumbnailUnavailable("thumbnail is not a JPEG")
        digest = hashlib.sha256(data).hexdigest()
        relative = Path("media_variants") / f"{job.variant_id}.jpg"
        target = self._safe_target(relative)
        fd, name = tempfile.mkstemp(prefix=f".{job.variant_id}.", suffix=".partial", dir=target.parent)
        staging = Path(name)
        try:
            await asyncio.to_thread(self._write_private, fd, data)
            os.replace(staging, target)
        finally:
            staging.unlink(missing_ok=True)
        now = datetime.now(UTC).isoformat()
        await self.state.db.execute(
            "UPDATE media_variants SET status='done',local_path=?,actual_size=?,sha256=?,"
            "downloaded_at=?,last_error_code=NULL WHERE variant_id=?",
            (str(relative), len(data), digest, now, job.variant_id),
        )
        await self.state.db.execute(
            "UPDATE media_jobs SET status='done',updated_at=?,last_error_code=NULL WHERE variant_id=?",
            (now, job.variant_id),
        )
        await self.state.commit()
        return len(data)

    async def _exact_thumbnail_bytes(self, job: PendingVariant) -> bytes:
        async with self.state.db.execute(
            "SELECT s.chat_id,s.msg_id FROM media_sources s "
            "JOIN media_variants v ON v.asset_id=s.asset_id "
            "WHERE v.variant_id=? ORDER BY s.source_id LIMIT 100",
            (job.variant_id,),
        ) as cur:
            sources = [(row[0], row[1]) for row in await cur.fetchall()]
        preferred = (job.chat_id, job.msg_id)
        sources = [preferred, *(source for source in sources if source != preferred)]
        last_error: Exception = ThumbnailUnavailable("source unavailable")
        for chat_id, msg_id in sources:
            try:
                message = one_message(await self.api.client.get_messages(chat_id, ids=msg_id))
                media = _source_media(message)
                if media is None:
                    raise ThumbnailUnavailable("source unavailable")
                kind = "photo" if isinstance(media, types.Photo) else "document"
                if kind != job.asset_kind or media.id != job.telegram_id:
                    raise ThumbnailUnavailable("source changed")
                chosen = select_thumbnail(media)
                if chosen is None or variant_key(chosen) != job.variant_key:
                    raise ThumbnailUnavailable("selected variant changed")
                # Telethon's file sender bypasses its Takeout proxy; strict mode is not claimed.
                return await fetch_thumbnail(self.api.client, media, chosen)
            except Exception as exc:
                last_error = exc
        raise last_error

    @staticmethod
    def _write_private(fd: int, data: bytes) -> None:
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
