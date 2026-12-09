"""Cursor pagination: ``{data, has_more, next_cursor}`` pages and item iterators."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Iterator, Mapping
from typing import Any

from ._errors import APIResponseError
from ._models import ResponseMeta

__all__ = ["SyncPage", "AsyncPage", "AsyncPaginator"]


def parse_page_data[T](
    parse_item: Callable[[Mapping[str, Any]], T], data: Any
) -> tuple[list[T], bool, str | None]:
    items = [parse_item(x) for x in data.get("data") or []]
    has_more = bool(data.get("has_more"))
    next_cursor = data.get("next_cursor")
    return items, has_more, next_cursor if isinstance(next_cursor, str) else None


class _PageBase[T]:
    def __init__(
        self,
        data: list[T],
        has_more: bool,
        next_cursor: str | None,
        meta: ResponseMeta,
        cursor: str | None,
    ) -> None:
        self.data = data
        self.has_more = has_more
        self.next_cursor = next_cursor
        self.meta = meta
        self._cursor = cursor

    @property
    def request_id(self) -> str | None:
        return self.meta.request_id

    def has_next_page(self) -> bool:
        return self.has_more

    def _check_progress(self) -> str:
        # The contract guarantees next_cursor is a string exactly when has_more is true.
        if self.next_cursor is None:
            raise APIResponseError(
                "server returned has_more: true without a next_cursor",
                status_code=self.meta.status_code,
                request_id=self.meta.request_id,
            )
        if self.next_cursor == self._cursor:
            raise APIResponseError(
                "server returned the same cursor twice; stopping to avoid an endless loop",
                status_code=self.meta.status_code,
                request_id=self.meta.request_id,
            )
        return self.next_cursor

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(items={len(self.data)}, has_more={self.has_more})"


class SyncPage[T](_PageBase[T]):
    """One page. Iterating it yields every item of this page and of the following ones
    (fetched lazily); ``.data`` is this page's items only."""

    def __init__(
        self,
        data: list[T],
        has_more: bool,
        next_cursor: str | None,
        meta: ResponseMeta,
        cursor: str | None,
        fetch: Callable[[str], SyncPage[T]],
    ) -> None:
        super().__init__(data, has_more, next_cursor, meta, cursor)
        self._fetch = fetch

    def next_page(self) -> SyncPage[T] | None:
        """The next page, or ``None`` after the last one."""
        if not self.has_next_page():
            return None
        return self._fetch(self._check_progress())

    def iter_pages(self) -> Iterator[SyncPage[T]]:
        page: SyncPage[T] | None = self
        while page is not None:
            yield page
            page = page.next_page()

    def __iter__(self) -> Iterator[T]:
        for page in self.iter_pages():
            yield from page.data


class AsyncPage[T](_PageBase[T]):
    """One page. ``async for`` over it yields every item of this page and the following ones."""

    def __init__(
        self,
        data: list[T],
        has_more: bool,
        next_cursor: str | None,
        meta: ResponseMeta,
        cursor: str | None,
        fetch: Callable[[str], Awaitable[AsyncPage[T]]],
    ) -> None:
        super().__init__(data, has_more, next_cursor, meta, cursor)
        self._fetch = fetch

    async def next_page(self) -> AsyncPage[T] | None:
        if not self.has_next_page():
            return None
        return await self._fetch(self._check_progress())

    async def iter_pages(self) -> AsyncIterator[AsyncPage[T]]:
        page: AsyncPage[T] | None = self
        while page is not None:
            yield page
            page = await page.next_page()

    async def __aiter__(self) -> AsyncIterator[T]:
        async for page in self.iter_pages():
            for item in page.data:
                yield item


class AsyncPaginator[T]:
    """What async ``list()`` methods return: ``await`` it for the first page, or ``async for``
    over it for every item across pages."""

    def __init__(self, first: Callable[[], Awaitable[AsyncPage[T]]]) -> None:
        self._first = first

    def __await__(self) -> Generator[Any, None, AsyncPage[T]]:
        return self._first().__await__()

    async def __aiter__(self) -> AsyncIterator[T]:
        page = await self._first()
        async for item in page:
            yield item
