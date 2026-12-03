"""Auto-pagination for every list, sync and async."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from breadbowl import APIResponseError, AsyncBreadBowl, BreadBowl, SyncPage
from tests.conftest import INDEX_ID, OPERATION_ID, MockAPI, item_body, operation_body, page_body
from tests.spec import response_body


def _item(op_id: str) -> dict[str, Any]:
    return response_body(op_id)["data"][0]  # type: ignore[no-any-return]


# list call, item factory (n -> body), attribute that identifies an item
LISTS: dict[str, tuple[Callable[[Any], Any], Callable[[int], dict[str, Any]], str]] = {
    "listModels": (lambda c: c.models.list(limit=2), lambda n: {**_item("listModels"), "id": f"m{n}"}, "id"),
    "listIndexes": (
        lambda c: c.indexes.list(limit=2),
        lambda n: {**_item("listIndexes"), "id": f"i{n}"},
        "id",
    ),
    "listDocuments": (
        lambda c: c.indexes.documents.list(INDEX_ID, limit=2),
        lambda n: {**_item("listDocuments"), "doc_id": f"d{n}"},
        "doc_id",
    ),
    "listOperations": (
        lambda c: c.operations.list(limit=2),
        lambda n: operation_body(op_id=f"op{n}"),
        "id",
    ),
    "listOperationItems": (
        lambda c: c.operations.list_items(OPERATION_ID, limit=2),
        lambda n: item_body(n, f"d{n}"),
        "doc_id",
    ),
    "listApiKeys": (
        lambda c: c.api_keys.list(limit=2),
        lambda n: {**_item("listApiKeys"), "id": f"k{n}"},
        "id",
    ),
}


@pytest.mark.parametrize("op_id", sorted(LISTS))
def test_iterating_a_page_walks_every_page(op_id: str, api: MockAPI, client: BreadBowl) -> None:
    call, make, attr = LISTS[op_id]
    api.add(page_body([make(0), make(1)], "c1"))
    api.add(page_body([make(2), make(3)], "c2"))
    api.add(page_body([make(4)]))
    page = call(client)
    assert isinstance(page, SyncPage) and len(page) == 2 and page.has_more and page.next_cursor == "c1"
    assert [getattr(x, attr) for x in page] == [make(n)[attr] for n in range(5)]
    assert [r.params.get("cursor") for r in api.requests] == [None, "c1", "c2"]
    assert all(r.params["limit"] == "2" for r in api.requests)


def test_pages_one_at_a_time(api: MockAPI, client: BreadBowl) -> None:
    make = LISTS["listIndexes"][1]
    api.add(page_body([make(0)], "c1")).add(page_body([make(1)]))
    first = client.indexes.list()
    second = first.next_page()
    assert second is not None and [i.id for i in second.data] == ["i1"]
    assert second.next_page() is None and not second.has_next_page()
    assert len(api.requests) == 2
    assert "limit" not in api.requests[0].params  # the server's default page size


def test_iter_pages(api: MockAPI, client: BreadBowl) -> None:
    make = LISTS["listModels"][1]
    api.add(page_body([make(0)], "c1")).add(page_body([make(1)]))
    pages = list(client.models.list().iter_pages())
    assert [len(p) for p in pages] == [1, 1]
    assert pages[0].request_id == "req-test-1"


def test_empty_list(api: MockAPI, client: BreadBowl) -> None:
    api.add(page_body([]))
    assert list(client.api_keys.list()) == []


def test_list_filters_are_sent(api: MockAPI, client: BreadBowl) -> None:
    api.add(page_body([])).add(page_body([])).add(page_body([])).add(page_body([]))
    list(client.indexes.list(name="kb"))
    list(client.operations.list(index=client.index("kb"), status="failed"))
    list(client.operations.list_items(OPERATION_ID, status="failed"))
    list(client.indexes.documents.list("kb", doc_id_prefix="a/"))
    assert api.requests[0].params == {"name": "kb"}
    assert api.requests[1].params == {"index": "kb", "status": "failed"}
    assert api.requests[2].path == f"/v2/operations/{OPERATION_ID}/items"
    assert api.requests[3].params == {"doc_id_prefix": "a/"}


def test_list_items_accepts_an_operation_object(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("running")).add(page_body([item_body(0, "d0")]))
    op = client.operations.get(OPERATION_ID)
    assert [i.doc_id for i in op.list_items()] == ["d0"]


def test_has_more_without_cursor_is_an_error(api: MockAPI, client: BreadBowl) -> None:
    api.add({"data": [], "has_more": True, "next_cursor": None})
    page = client.indexes.list()
    with pytest.raises(APIResponseError, match="next_cursor"):
        page.next_page()


def test_a_repeated_cursor_stops_the_loop(api: MockAPI, client: BreadBowl) -> None:
    make = LISTS["listIndexes"][1]
    api.add(page_body([make(0)], "same")).add(page_body([make(1)], "same"))
    with pytest.raises(APIResponseError, match="same cursor"):
        list(client.indexes.list())


def test_invalid_limit_is_the_servers_call(api: MockAPI, client: BreadBowl) -> None:
    api.error("validation_error")
    with pytest.raises(Exception):  # noqa: B017
        client.indexes.list(limit=1000)
    assert api.last.params["limit"] == "1000"


@pytest.mark.anyio
async def test_async_paginator(api: MockAPI, aclient: AsyncBreadBowl) -> None:
    make = LISTS["listIndexes"][1]
    api.add(page_body([make(0), make(1)], "c1")).add(page_body([make(2)]))
    ids = [i.id async for i in aclient.indexes.list(limit=2)]
    assert ids == ["i0", "i1", "i2"]
    api.add(page_body([make(0)], "c1")).add(page_body([make(1)]))
    first = await aclient.indexes.list()
    assert [i.id for i in first.data] == ["i0"] and first.has_more
    second = await first.next_page()
    assert second is not None and [i.id for i in second.data] == ["i1"]
    assert await second.next_page() is None
    api.add(page_body([make(0)], "c1")).add(page_body([make(1)]))
    pages = [p async for p in (await aclient.models.list()).iter_pages()]
    assert len(pages) == 2


@pytest.mark.anyio
@pytest.mark.parametrize("op_id", sorted(LISTS))
async def test_async_lists(op_id: str, api: MockAPI, aclient: AsyncBreadBowl) -> None:
    call, make, attr = LISTS[op_id]
    api.add(page_body([make(0)], "c1")).add(page_body([make(1)]))
    items = [x async for x in call(aclient)]
    assert len(items) == 2 and [r.params.get("cursor") for r in api.requests] == [None, "c1"]
