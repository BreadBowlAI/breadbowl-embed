"""Bounded retries with Retry-After, idempotency keys reused across retries, per-call options."""

from __future__ import annotations

import httpx
import pytest

from breadbowl import (
    APIConnectionError,
    APITimeoutError,
    AsyncBreadBowl,
    BreadBowl,
    InsufficientCreditError,
    InternalServerError,
    QueueFullError,
    RateLimitExceededError,
    RequestValidationError,
    ServiceUnavailableError,
    UsageLimitExceededError,
)
from breadbowl._base import INITIAL_BACKOFF, MAX_BACKOFF
from tests.conftest import INDEX_ID, MockAPI, error_body
from tests.spec import response_body

RATE = error_body("rate_limit_exceeded")
INTERNAL = error_body("internal_error")
UNAVAILABLE = error_body("service_unavailable")


def test_429_honours_retry_after_then_succeeds(api: MockAPI, client: BreadBowl) -> None:
    api.add(RATE, 429, headers={"Retry-After": "2"}).add(response_body("encode"))
    res = client.encode("q", input_type="query")
    assert api.sleeps == [2.0] and len(api.requests) == 2
    assert res.request_id == "req-test-1"


def test_retry_after_http_date_is_accepted(api: MockAPI, client: BreadBowl) -> None:
    api.add(RATE, 429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}).add(
        response_body("getUsage")
    )
    client.usage.summary()
    assert api.sleeps == [0.0]  # a date in the past means "now"


@pytest.mark.parametrize("code", ["concurrency_limit_exceeded", "queue_full"])
def test_other_429s_are_retried(api: MockAPI, client: BreadBowl, code: str) -> None:
    api.error(code, headers={"Retry-After": "1"}).add(response_body("getUsage"))
    client.usage.summary()
    assert api.sleeps == [1.0]


def test_usage_limit_is_not_retried(api: MockAPI, client: BreadBowl) -> None:
    api.add(error_body("usage_limit_exceeded"), 429, headers={"Retry-After": "86400"})
    with pytest.raises(UsageLimitExceededError) as info:
        client.encode("q", input_type="query")
    assert info.value.retry_after == 86400 and api.sleeps == [] and len(api.requests) == 1


def test_insufficient_credit_is_not_retried(api: MockAPI, client: BreadBowl) -> None:
    body = error_body("insufficient_credit")  # the contract's example
    api.add(body, 402)
    with pytest.raises(InsufficientCreditError) as info:
        client.encode("q", input_type="query")
    assert info.value.status_code == 402
    assert info.value.balance_usd == body["error"]["details"]["balance_usd"]
    assert api.sleeps == [] and len(api.requests) == 1


def test_retry_after_longer_than_max_retry_wait_is_raised(api: MockAPI, client: BreadBowl) -> None:
    api.add(RATE, 429, headers={"Retry-After": "600"})
    with pytest.raises(RateLimitExceededError) as info:
        client.usage.summary()
    assert api.sleeps == [] and info.value.retry_after == 600
    patient = client.with_options(max_retry_wait=900)
    api.add(RATE, 429, headers={"Retry-After": "600"}).add(response_body("getUsage"))
    patient.usage.summary()
    assert api.sleeps == [600.0]


def test_gives_up_after_max_retries_with_jittered_exponential_backoff(
    api: MockAPI, client: BreadBowl
) -> None:
    for _ in range(3):
        api.add(UNAVAILABLE, 503)
    with pytest.raises(ServiceUnavailableError):
        client.models.list()
    assert len(api.requests) == 3  # 1 + max_retries(2)
    assert len(api.sleeps) == 2
    assert INITIAL_BACKOFF / 2 <= api.sleeps[0] <= INITIAL_BACKOFF
    assert INITIAL_BACKOFF <= api.sleeps[1] <= 2 * INITIAL_BACKOFF


def test_backoff_is_bounded() -> None:
    for attempt in range(20):
        delay = BreadBowl._backoff(attempt)
        assert 0 < delay <= MAX_BACKOFF


def test_max_retries_per_client_and_per_call(api: MockAPI, client: BreadBowl) -> None:
    api.add(UNAVAILABLE, 503)
    with pytest.raises(ServiceUnavailableError):
        client.with_options(max_retries=0).usage.summary()
    assert len(api.requests) == 1
    api.add(UNAVAILABLE, 503)
    with pytest.raises(ServiceUnavailableError):
        client.usage.summary(max_retries=0)
    assert len(api.requests) == 2
    for _ in range(5):
        api.add(UNAVAILABLE, 503)
    api.add(response_body("getUsage"))
    client.usage.summary(max_retries=5)
    assert len(api.requests) == 8
    with pytest.raises(ValueError):
        client.usage.summary(max_retries=-1)


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_server_errors_are_retried_for_every_kind(api: MockAPI, client: BreadBowl, status: int) -> None:
    api.add(INTERNAL, status).add(response_body("getIndex"))
    api.add(INTERNAL, status).add(response_body("searchIndex"))
    api.add(INTERNAL, status).add(response_body("rerank"))
    api.add(INTERNAL, status).add(response_body("deleteIndex"))
    client.indexes.get(INDEX_ID)
    client.search(INDEX_ID, "q")
    client.rerank("q", ["a"])
    client.indexes.delete(INDEX_ID)
    assert len(api.requests) == 8


def test_server_error_raised_after_retries(api: MockAPI, client: BreadBowl) -> None:
    for _ in range(3):
        api.add(INTERNAL, 500)
    with pytest.raises(InternalServerError):
        client.search(INDEX_ID, "q")
    assert len(api.requests) == 3


def test_mutation_reuses_its_idempotency_key_across_retries(api: MockAPI, client: BreadBowl) -> None:
    api.add(INTERNAL, 500).fail(httpx.ReadTimeout).add(UNAVAILABLE, 503).add(
        response_body("createIndex", 201), 201
    )
    index = client.indexes.create("production", max_retries=3)
    keys = {r.headers["idempotency-key"] for r in api.requests}
    assert len(api.requests) == 4 and len(keys) == 1
    assert index.meta is not None and index.meta.idempotency_key in keys


def test_each_mutation_call_gets_a_fresh_key(api: MockAPI, client: BreadBowl) -> None:
    api.add(response_body("deleteDocument")).add(response_body("deleteDocument"))
    client.indexes.documents.delete(INDEX_ID, "doc-1")
    client.indexes.documents.delete(INDEX_ID, "doc-1")
    assert api.requests[0].headers["idempotency-key"] != api.requests[1].headers["idempotency-key"]


def test_caller_idempotency_key_is_sent_as_given(api: MockAPI, client: BreadBowl) -> None:
    api.add(response_body("upsertDocuments"))
    op = client.indexes.documents.upsert(INDEX_ID, [{"doc_id": "d", "text": "t"}], idempotency_key="fixed-1")
    assert api.last.headers["idempotency-key"] == "fixed-1"
    assert op.meta is not None and op.meta.idempotency_key == "fixed-1"


def test_idempotency_key_on_a_read_is_refused(client: BreadBowl) -> None:
    from breadbowl import _calls

    call = _calls.get_index(INDEX_ID, {})
    call.idempotency_key = "nope"
    with pytest.raises(ValueError, match="does not take an Idempotency-Key"):
        client._call(call)


def test_replayed_responses_are_flagged(api: MockAPI, client: BreadBowl) -> None:
    api.add(response_body("createIndex", 201), 201, headers={"Idempotent-Replayed": "true"})
    index = client.indexes.create("support-articles", idempotency_key="k")
    assert index.meta is not None and index.meta.idempotent_replayed is True


def test_idempotency_in_progress_is_retried_with_the_same_key(api: MockAPI, client: BreadBowl) -> None:
    api.add(error_body("idempotency_request_in_progress"), 409).add(response_body("deleteIndex"))
    client.indexes.delete(INDEX_ID, idempotency_key="k1")
    assert [r.headers["idempotency-key"] for r in api.requests] == ["k1", "k1"]
    assert len(api.sleeps) == 1
    api.add(error_body("idempotency_request_in_progress"), 409, headers={"Retry-After": "3"})
    api.add(response_body("upsertDocuments"))
    client.indexes.documents.upsert(INDEX_ID, [{"doc_id": "d", "text": "t"}], idempotency_key="fixed")
    assert api.sleeps[-1] == 3.0


@pytest.mark.parametrize("code", ["index_name_conflict", "operation_finished", "model_unavailable"])
def test_other_conflicts_are_not_retried(api: MockAPI, client: BreadBowl, code: str) -> None:
    api.error(code)
    with pytest.raises(Exception):  # noqa: B017 - the class is tested in test_errors
        client.indexes.create("x")
    assert len(api.requests) == 1


def test_validation_errors_are_never_retried(api: MockAPI, client: BreadBowl) -> None:
    api.add(error_body("validation_error"), 422)
    with pytest.raises(RequestValidationError):
        client.indexes.documents.upsert(INDEX_ID, [{"doc_id": "d", "text": "t"}])
    assert len(api.requests) == 1


def test_connection_failures_are_retried_then_raised(api: MockAPI, client: BreadBowl) -> None:
    api.fail(httpx.ConnectError).add(response_body("encode"))
    client.encode("q", input_type="query")
    assert len(api.requests) == 2
    for _ in range(3):
        api.fail(httpx.ReadTimeout)
    with pytest.raises(APITimeoutError):
        client.encode("q", input_type="query")
    for _ in range(3):
        api.fail(httpx.RemoteProtocolError, "reset")
    with pytest.raises(APIConnectionError, match="reset"):
        client.indexes.delete(INDEX_ID)


def test_health_probes_are_not_retried(api: MockAPI, client: BreadBowl) -> None:
    api.add(None, 502)
    with pytest.raises(InternalServerError):
        client.health.live()
    assert len(api.requests) == 1


def test_queue_full_details(api: MockAPI, client: BreadBowl) -> None:
    for _ in range(3):
        api.error("queue_full", headers={"Retry-After": "2"}, pending_items=500000, limit=500000)
    with pytest.raises(QueueFullError) as info:
        client.indexes.documents.upsert(INDEX_ID, [{"doc_id": "d", "text": "t"}])
    assert info.value.pending_items == 500000 and info.value.limit == 500000
    assert api.sleeps == [2.0, 2.0]


# ---------------------------------------------------------------------------- per-call options


def test_per_call_timeout_extra_headers_and_request_id(api: MockAPI, client: BreadBowl) -> None:
    seen: list[object] = []
    original = client._http.send

    def send(request: httpx.Request, **kw: object) -> httpx.Response:
        seen.append(request.extensions.get("timeout"))
        return original(request, **kw)  # type: ignore[arg-type]

    client._http.send = send  # type: ignore[method-assign]
    api.add(response_body("getUsage"))
    client.usage.summary(
        timeout=3.5, extra_headers={"traceparent": "00-abc-def-01"}, request_id="trace-1.a:b"
    )
    assert api.last.headers["traceparent"] == "00-abc-def-01"
    assert api.last.headers["x-request-id"] == "trace-1.a:b"
    assert seen[0] == {"connect": 3.5, "read": 3.5, "write": 3.5, "pool": 3.5}
    with pytest.raises(ValueError, match="request_id"):
        client.usage.summary(request_id="has spaces")


def test_long_polls_raise_the_read_timeout(api: MockAPI, client: BreadBowl) -> None:
    seen: list[object] = []
    original = client._http.send

    def send(request: httpx.Request, **kw: object) -> httpx.Response:
        seen.append(request.extensions.get("timeout"))
        return original(request, **kw)  # type: ignore[arg-type]

    client._http.send = send  # type: ignore[method-assign]
    api.add(response_body("getOperation"))
    client.with_options(timeout=5).operations.get("op_1", wait=60)
    assert seen[0]["read"] >= 60  # type: ignore[index]


def test_default_headers_and_user_agent(api: MockAPI) -> None:
    client = BreadBowl(
        "k",
        base_url="https://api.test/",
        default_headers={"X-Team": "search"},
        http_client=httpx.Client(transport=httpx.MockTransport(api.handler)),
    )
    api.add(response_body("getUsage"))
    client.usage.summary()
    assert api.last.headers["x-team"] == "search"
    assert api.last.headers["user-agent"].startswith("breadbowl-python/0.2.0")
    assert api.last.path == "/v1/usage"


# ---------------------------------------------------------------------------- async


@pytest.mark.anyio
async def test_async_retries_and_key_reuse(api: MockAPI, aclient: AsyncBreadBowl) -> None:
    api.add(RATE, 429, headers={"Retry-After": "1"}).fail(httpx.ConnectError).add(
        response_body("deleteIndex")
    )
    await aclient.indexes.delete(INDEX_ID)
    assert api.sleeps[0] == 1.0 and len(api.sleeps) == 2
    assert len({r.headers["idempotency-key"] for r in api.requests}) == 1


@pytest.mark.anyio
async def test_async_errors_after_retries(api: MockAPI, aclient: AsyncBreadBowl) -> None:
    for _ in range(3):
        api.add(INTERNAL, 500)
    with pytest.raises(InternalServerError):
        await aclient.rerank("q", ["d"])
    assert len(api.requests) == 3
    api.fail(httpx.ConnectError)
    with pytest.raises(APIConnectionError):
        await aclient.usage.summary(max_retries=0)
