"""Commands for the bounded media catalog, backfill and offline verification."""

from __future__ import annotations

import asyncio

import click

from tg_export.cli import common
from tg_export.errors import EXIT_FAILURE


@click.group("media")
def media() -> None:
    """Inspect and fill the variant catalog of an existing export."""


@media.command("backfill")
@common.over_an_export
@click.option("--chat", "chat_id", type=int, required=True, help="Stored chat ID to inspect")
@click.option("--dry-run", is_flag=True, help="Count candidates without Telegram access or writes")
@click.option("--yes", is_flag=True, help="Confirm thumbnail downloads without a prompt")
def backfill(account, config, output, chat_id: int, dry_run: bool, yes: bool) -> None:
    """Reinspect one stored chat and fetch safe queued thumbnails."""
    result = asyncio.run(_backfill(account, config, output, chat_id, dry_run=dry_run, yes=yes))
    if result:
        common.fail(code=result)


async def _backfill(account, config, output, chat_id: int, *, dry_run: bool, yes: bool) -> int:
    from tg_export.variant_worker import VariantWorker

    async with common.opened_state(account, config, output, read_only=dry_run) as (state, root, account):
        count = await state.count_backfill_candidates(chat_id)
        common.diag(f"Chat {chat_id}: {count} legacy media messages without catalog sources", essential=True)
        if dry_run or count == 0:
            return 0
        from tg_export.console import confirm

        if not yes and not confirm(
            f"Inspect {count} messages and download safe thumbnails?", without_an_answer="--yes"
        ):
            return 0
        async with common.connected_api(account) as (api, _):
            me = await api.client.get_me()
            if me is None or not isinstance(me.id, int):
                common.error("Telegram account ID is unavailable")
                return EXIT_FAILURE
            worker = VariantWorker(api, state, root)
            captured, unavailable = await worker.backfill(chat_id, me.id)
            completed, downloaded_bytes, errors = await worker.run(chat_id)
        common.diag(
            f"Captured: {captured}; unavailable or changed: {unavailable}; "
            f"thumbnails: {completed} ({downloaded_bytes} bytes)",
            essential=True,
        )
        for error in errors:
            common.error(error)
        return EXIT_FAILURE if errors or unavailable else 0


@media.command("verify")
@common.over_an_export
def verify(account, config, output) -> None:
    """Verify saved variants offline; never repair or request originals."""
    result = asyncio.run(_verify(account, config, output))
    if result:
        common.fail(code=result)


async def _verify(account, config, output) -> int:
    from tg_export.variant_worker import VariantWorker

    async with common.opened_state(account, config, output) as (state, root, _):
        errors = await VariantWorker(None, state, root).verify()
    for error in errors:
        common.error(error)
    common.diag(f"Variant verification: {len(errors)} damaged", essential=True)
    return EXIT_FAILURE if errors else 0


@media.command("fetch")
@common.over_an_export
@click.option("--chat", "chat_id", type=int, required=True, help="Stored chat ID")
@click.option("--message", "msg_id", type=int, required=True, help="Stored message ID")
@click.option("--variant", type=click.Choice(["original"]), required=True, help="Exact quality to fetch")
@click.option("--max-bytes", type=click.IntRange(min=1), required=True, help="Hard download limit in bytes")
def fetch(account, config, output, chat_id: int, msg_id: int, variant: str, max_bytes: int) -> None:
    """Fetch an explicitly named original under a hard byte limit."""
    result = asyncio.run(_fetch(account, config, output, chat_id, msg_id, max_bytes=max_bytes))
    if result:
        common.fail(code=result)


async def _fetch(account, config, output, chat_id: int, msg_id: int, *, max_bytes: int) -> int:
    from tg_export.variant_worker import VariantWorker

    async with (
        common.opened_state(account, config, output) as (state, root, account),
        common.connected_api(account) as (api, _),
    ):
        try:
            target, size = await VariantWorker(api, state, root).fetch_original(
                chat_id, msg_id, max_bytes=max_bytes
            )
        except (ValueError, OSError) as exc:
            common.error(f"Original fetch failed: {exc}")
            return EXIT_FAILURE
    common.diag(f"Original saved: {target} ({size} bytes)", essential=True)
    return 0


@media.command("retry")
@common.over_an_export
@click.option("--chat", "chat_id", type=int, required=True, help="Stored chat ID")
@click.option("--dry-run", is_flag=True, help="Count failed thumbnails without network or writes")
@click.option("--yes", is_flag=True, help="Confirm retry without a prompt")
def retry(account, config, output, chat_id: int, dry_run: bool, yes: bool) -> None:
    """Retry only failed thumbnail jobs in one chat."""
    result = asyncio.run(_retry(account, config, output, chat_id, dry_run=dry_run, yes=yes))
    if result:
        common.fail(code=result)


async def _retry(account, config, output, chat_id: int, *, dry_run: bool, yes: bool) -> int:
    from tg_export.console import confirm
    from tg_export.variant_worker import VariantWorker

    async with common.opened_state(account, config, output, read_only=dry_run) as (state, root, account):
        worker = VariantWorker(None, state, root)
        count = len(await worker.failed_thumbnail_ids(chat_id))
        common.diag(f"Chat {chat_id}: {count} failed thumbnails", essential=True)
        if dry_run or count == 0:
            return 0
        if not yes and not confirm(f"Retry {count} thumbnails?", without_an_answer="--yes"):
            return 0
        async with common.connected_api(account) as (api, _):
            worker.api = api
            queued = await worker.retry_failed(chat_id)
            completed, byte_count, errors = await worker.run(chat_id)
    common.diag(f"Requeued: {queued}; downloaded: {completed} ({byte_count} bytes)", essential=True)
    for error in errors:
        common.error(error)
    return EXIT_FAILURE if errors else 0


@media.command("render")
@common.over_an_export
@click.option("--chat", "chat_id", type=int, required=True, help="Stored chat ID")
def render(account, config, output, chat_id: int) -> None:
    """Rebuild one chat's HTML entirely from its local archive."""
    result = asyncio.run(_render(account, config, output, chat_id))
    if result:
        common.fail(code=result)


async def _render(account, config, output, chat_id: int) -> int:
    from tg_export.exporter import resolve_chat_dir
    from tg_export.html.renderer import HtmlRenderer, render_chat_from_state
    from tg_export.models import Chat, ChatType

    async with common.opened_state(account, config, output, read_only=True) as (state, root, _):
        entry = await state.get_catalog_entry(chat_id)
        if entry is None:
            common.error(f"No cached chat {chat_id}")
            return EXIT_FAILURE
        _, cfg, _ = common.resolve_output(account, config, output)
        chat_type = entry["type"] if entry["type"] in ChatType._value2member_map_ else "personal"
        chat = Chat(
            id=chat_id,
            name=entry["name"] or str(chat_id),
            type=ChatType(chat_type),
            username=None,
            folder=entry["folder"],
            members_count=entry["members_count"],
            last_message_date=None,
            messages_count=entry["messages_count"],
            is_left=bool(entry["is_left"]),
            is_archived=bool(entry["is_archived"]),
            is_forum=bool(entry["is_forum"]),
            migrated_to_id=None,
            migrated_from_id=None,
            is_monoforum=bool(entry["is_monoforum"]),
        )
        chat_dir = resolve_chat_dir(root, chat.name, chat.id, chat.folder, chat.is_left, chat.is_archived)
        months = await state.list_message_months(chat_id)
        renderer = HtmlRenderer(output_dir=root, config=cfg.output)

        renderer.setup()
        await render_chat_from_state(renderer, state.db_path, chat, months, chat_dir)
    common.diag(f"Rendered: {chat_dir / 'messages.html'}", essential=True)
    return 0
