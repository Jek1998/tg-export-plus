"""Range-wrap the history RPCs of explicitly selected chats in Takeout."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from telethon import functions, types


class _RangeClient:
    """RequestIter client facade; only history pages may cross this boundary."""

    def __init__(self, takeout: Any, message_range: types.MessageRange) -> None:
        self.takeout = takeout
        self.message_range = message_range

    def __getattr__(self, name: str) -> Any:
        return getattr(self.takeout, name)

    async def __call__(self, request: Any, ordered: bool = False) -> Any:
        if not isinstance(
            request, (functions.messages.GetHistoryRequest, functions.messages.GetMessagesRequest)
        ):
            raise ValueError(f"unsupported ranged history request: {type(request).__name__}")
        return await self.takeout(
            functions.InvokeWithMessagesRangeRequest(self.message_range, request), ordered=ordered
        )


async def iter_selected_history(takeout: Any, chat_id: Any, **kwargs: Any) -> AsyncIterator[Any]:
    """Iterate each split range independently; failure never falls back to ordinary RPC."""
    result = await takeout(functions.messages.GetSplitRangesRequest())
    ranges = list(result)
    if not ranges or any(not isinstance(item, types.MessageRange) for item in ranges):
        raise ValueError("Takeout returned no usable history ranges")
    for message_range in sorted(ranges, key=lambda item: item.max_id, reverse=True):
        iterator = takeout.iter_messages(chat_id, **kwargs)
        iterator.client = _RangeClient(takeout, message_range)
        async for message in iterator:
            yield message
