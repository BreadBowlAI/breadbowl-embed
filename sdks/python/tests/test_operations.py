"""Operations: Prefer: wait (200 vs 202), waiting by long poll or polling, failed items, cancel."""

from __future__ import annotations

import pytest

from breadbowl import (
    AsyncBreadBowl,
    AsyncOperation,
    BreadBowl,
    Operation,
    OperationFailedError,
    OperationFinishedError,
    OperationTimeoutError,
)
from tests.conftest import INDEX_ID, OPERATION_ID, MockAPI, error_body, item_body, operation_body, page_body

DOCS = [{"doc_id": "a", "text": "x"}]
ACCEPTED = {"Location": f"/v2/operations/{OPERATION_ID}", "Retry-After": "2"}


def test_without_wait_a_202_operation_is_returned(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("queued"), 202, headers=ACCEPTED)
    op = client.indexes.documents.upsert(INDEX_ID, DOCS)
    assert isinstance(op, Operation) and op.status == "queued" and not op.done
    assert "prefer" not in api.last.headers
    assert op.meta is not None and op.meta.status_code == 202
    assert op.meta.location == f"/v2/operations/{OPERATION_ID}" and op.meta.retry_after == 2.0


def test_wait_sends_prefer_and_a_finished_operation_is_200(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("completed"), 200, headers={"Preference-Applied": "wait=30"})
    op = client.indexes.documents.upsert(INDEX_ID, DOCS, wait=30)
    assert api.last.headers["prefer"] == "wait=30"
    assert op.done and op.succeeded and op.meta is not None and op.meta.preference_applied == "wait=30"


def test_wait_that_runs_out_returns_202(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("running"), 202, headers={**ACCEPTED, "Preference-Applied": "wait=5"})
    op = client.indexes.documents.delete_many(INDEX_ID, doc_ids=["a"], wait=5)
    assert op.status == "running" and op.meta is not None and op.meta.status_code == 202


@pytest.mark.parametrize("wait, header", [(0, "wait=0"), (0.2, "wait=1"), (59.5, "wait=60"), (60, "wait=60")])
def test_wait_is_rounded_up_to_whole_seconds(
    api: MockAPI, client: BreadBowl, wait: float, header: str
) -> None:
    api.add(operation_body())
    client.operations.get(OPERATION_ID, wait=wait)
    assert api.last.headers["prefer"] == header


@pytest.mark.parametrize("wait", [-1, 61, 3600])
def test_wait_out_of_range_is_refused(client: BreadBowl, wait: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 60"):
        client.indexes.documents.upsert(INDEX_ID, DOCS, wait=wait)


@pytest.mark.parametrize("wait", [True, "30", float("nan")])
def test_wait_must_be_a_number(client: BreadBowl, wait: object) -> None:
    with pytest.raises(TypeError):
        client.operations.get(OPERATION_ID, wait=wait)  # type: ignore[arg-type]


def test_put_document_waits_server_side_by_default(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("completed", items=[item_body(0, "doc-1")]))
    op = client.indexes.documents.put(INDEX_ID, "doc-1", text="hello")
    assert "prefer" not in api.last.headers and api.last.method == "PUT"
    assert op.items is not None and op.items[0].status == "upserted"


def test_operation_wait_long_polls(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("queued"), 202, headers=ACCEPTED)
    api.add(operation_body("running"), headers={"Preference-Applied": "wait=60"})
    api.add(operation_body("completed"), headers={"Preference-Applied": "wait=60"})
    op = client.indexes.documents.upsert(INDEX_ID, DOCS)
    done = op.wait()
    assert done.status == "completed" and done.done
    assert [r.headers.get("prefer") for r in api.requests[1:]] == ["wait=60", "wait=60"]
    assert api.sleeps == []  # the server held each request; no client-side sleeping


def test_wait_caps_the_long_poll_at_the_remaining_timeout(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("completed"), headers={"Preference-Applied": "wait=10"})
    client.operations.wait(Operation.from_dict(operation_body("running")), timeout=9.5)
    assert api.last.headers["prefer"] == "wait=10"


def test_wait_falls_back_to_polling_when_the_server_does_not_hold(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("running"), headers={"Retry-After": "3"})
    api.add(operation_body("running"))
    api.add(operation_body("completed"))
    op = client.operations.wait(Operation.from_dict(operation_body("running")))
    assert op.status == "completed"
    assert api.sleeps[0] == 3.0  # never sooner than Retry-After
    assert len(api.sleeps) == 2 and api.sleeps[1] >= 1.0


def test_wait_with_poll_interval_polls_and_honours_retry_after(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("running"))
    api.add(operation_body("running"), headers={"Retry-After": "7"})
    api.add(operation_body("completed"))
    first = Operation.from_dict(operation_body("queued"))
    op = client.operations.wait(first, poll_interval=0.5)
    assert op.status == "completed"
    assert all("prefer" not in r.headers for r in api.requests)
    assert api.sleeps == [0.5, 0.5, 7.0]


def test_wait_times_out(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("running"), 200)
    op = Operation.from_dict(operation_body("running"))
    with pytest.raises(OperationTimeoutError) as info:
        client.operations.wait(op, timeout=0, poll_interval=1)
    assert info.value.operation.id == OPERATION_ID and "still running" in str(info.value)
    assert isinstance(info.value, TimeoutError)


def test_wait_by_id_fetches_first(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("completed"))
    op = client.operations.wait(OPERATION_ID)
    assert op.done and len(api.requests) == 1 and "prefer" not in api.requests[0].headers


def test_wait_on_a_finished_operation_makes_no_request(api: MockAPI, client: BreadBowl) -> None:
    op = Operation.from_dict(operation_body("completed"))
    assert client.operations.wait(op) is op
    api.add(operation_body("completed"))
    bound = client.operations.get(OPERATION_ID)
    assert bound.wait() is bound and len(api.requests) == 1


def test_wait_validates_its_arguments(client: BreadBowl) -> None:
    op = Operation.from_dict(operation_body("running"))
    with pytest.raises(ValueError):
        client.operations.wait(op, timeout=-1)
    with pytest.raises(ValueError):
        client.operations.wait(op, poll_interval=0)


def test_refresh_and_cancel(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("running"), 202, headers=ACCEPTED)
    api.add(operation_body("running"))
    api.add(operation_body("cancelled", upserted=3, cancelled=7))
    op = client.indexes.documents.upsert(INDEX_ID, DOCS)
    assert op.refresh().status == "running"
    cancelled = op.cancel()
    assert api.last.path == f"/v2/operations/{OPERATION_ID}/cancel" and api.last.method == "POST"
    assert "idempotency-key" in api.last.headers
    assert cancelled.status == "cancelled" and cancelled.counts.cancelled == 7 and cancelled.cancel_requested


def test_cancel_of_a_finished_operation(api: MockAPI, client: BreadBowl) -> None:
    api.add(error_body("operation_finished", "already done", status="completed"), 409)
    with pytest.raises(OperationFinishedError) as info:
        client.operations.cancel(OPERATION_ID)
    assert info.value.status == "completed"


def test_failed_items_inline(api: MockAPI, client: BreadBowl) -> None:
    items = [item_body(0, "a"), item_body(1, "b", "failed", "metadata_invalid")]
    api.add(operation_body("completed", items=items, upserted=1, failed=1))
    op = client.indexes.documents.upsert(
        INDEX_ID, [{"doc_id": "a", "text": "x"}, {"doc_id": "b", "text": "y"}], wait=10
    )
    failed = op.failed_items()
    assert [(i.doc_id, i.error.code if i.error else None) for i in failed] == [("b", "metadata_invalid")]
    assert len(api.requests) == 1  # no paging needed
    with pytest.raises(OperationFailedError) as info:
        op.raise_for_failures()
    assert info.value.failed_items == failed and "1 of 2 items failed" in str(info.value)
    assert "b (metadata_invalid)" in str(info.value)


def test_failed_items_are_paged_when_not_inline(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("completed", upserted=998, failed=3))
    api.add(page_body([item_body(5, "e5", "failed"), item_body(9, "e9", "failed")], "c1"))
    api.add(page_body([item_body(12, "e12", "failed")]))
    op = client.operations.get(OPERATION_ID)
    assert [i.doc_id for i in op.failed_items()] == ["e5", "e9", "e12"]
    assert api.requests[1].params == {"status": "failed", "limit": "100"}
    assert api.requests[2].params == {"status": "failed", "limit": "100", "cursor": "c1"}


def test_raise_for_failures(api: MockAPI, client: BreadBowl) -> None:
    ok = Operation.from_dict(operation_body("completed"))
    assert ok.raise_for_failures() is ok and ok.succeeded
    failed = Operation.from_dict(operation_body("failed"))
    with pytest.raises(OperationFailedError, match="index_deleted"):
        failed.raise_for_failures()


def test_delete_many_by_ids_or_filter(api: MockAPI, client: BreadBowl) -> None:
    api.add(operation_body("queued"), 202).add(operation_body("queued"), 202)
    client.indexes.documents.delete_many(INDEX_ID, doc_ids=["a", "b"])
    assert api.last.body == {"doc_ids": ["a", "b"]} and api.last.path.endswith("/documents/delete")
    flt = {"field": "source", "op": "eq", "value": "old"}
    client.indexes.documents.delete_many(INDEX_ID, filter=flt)
    assert api.last.body == {"filter": flt}
    with pytest.raises(ValueError):
        client.indexes.documents.delete_many(INDEX_ID)
    with pytest.raises(ValueError):
        client.indexes.documents.delete_many(INDEX_ID, doc_ids=["a"], filter=flt)


def test_update_document_modes(api: MockAPI, client: BreadBowl) -> None:
    from tests.spec import response_body

    api.add(response_body("updateDocument")).add(response_body("updateDocument"))
    client.indexes.documents.update(INDEX_ID, "d", metadata={"year": 2027}, remove=["draft"])
    assert api.last.method == "PATCH" and api.last.body == {"metadata": {"year": 2027}, "remove": ["draft"]}
    client.indexes.documents.update(INDEX_ID, "d", metadata={"year": 2027}, mode="replace")
    assert api.last.body == {"metadata": {"year": 2027}, "mode": "replace"}
    with pytest.raises(ValueError):
        client.indexes.documents.update(INDEX_ID, "d", mode="replace", remove=["x"])


def test_index_handle(api: MockAPI, client: BreadBowl) -> None:
    from tests.spec import response_body

    handle = client.index("support-articles")
    api.add(response_body("searchIndex"))
    handle.search("q", top_k=3)
    assert api.last.path == "/v2/indexes/support-articles/search" and api.last.body == {
        "query": "q",
        "top_k": 3,
    }
    api.add(operation_body("queued"), 202)
    handle.upsert(DOCS)
    assert api.last.path == "/v2/indexes/support-articles/documents"
    api.add(page_body([]))
    list(handle.operations())
    assert api.last.params == {"index": "support-articles"}
    assert repr(handle) == "IndexHandle('support-articles')"


# ---------------------------------------------------------------------------- async


@pytest.mark.anyio
async def test_async_operation_wait_and_failures(api: MockAPI, aclient: AsyncBreadBowl) -> None:
    api.add(operation_body("queued"), 202, headers=ACCEPTED)
    api.add(operation_body("completed", upserted=1, failed=1), headers={"Preference-Applied": "wait=60"})
    api.add(page_body([item_body(1, "b", "failed")]))
    op = await aclient.indexes.documents.upsert(INDEX_ID, DOCS)
    assert isinstance(op, AsyncOperation)
    done = await op.wait(timeout=120)
    assert done.done and api.requests[1].headers["prefer"] == "wait=60"
    with pytest.raises(OperationFailedError) as info:
        await done.raise_for_failures()
    assert [i.doc_id for i in info.value.failed_items] == ["b"]


@pytest.mark.anyio
async def test_async_polling_timeout_and_cancel(api: MockAPI, aclient: AsyncBreadBowl) -> None:
    api.add(operation_body("running"), headers={"Retry-After": "4"})
    api.add(operation_body("completed"))
    op = await aclient.operations.wait(AsyncOperation.from_dict(operation_body("running")), poll_interval=1)
    assert op.done and api.sleeps == [1.0, 4.0]
    with pytest.raises(OperationTimeoutError):
        await aclient.operations.wait(AsyncOperation.from_dict(operation_body("running")), timeout=0)
    api.add(operation_body("cancelled"))
    cancelled = await op.cancel()
    assert cancelled.status == "cancelled" and api.last.path.endswith("/cancel")
    api.add(operation_body("running")).add(operation_body("running"))
    refreshed = await (await aclient.operations.get(OPERATION_ID, wait=1)).refresh()
    assert refreshed.status == "running"
