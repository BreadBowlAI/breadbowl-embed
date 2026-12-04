from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from breadbowl import AsyncBreadBowl, BreadBowl
from breadbowl._generated import ERROR_CODES

HERE = Path(__file__).resolve().parent
FIXTURES: dict[str, Any] = json.loads((HERE / "fixtures" / "contract.json").read_text(encoding="utf-8"))
REPO_ROOT = HERE.parents[2]
SPEC_PATH = REPO_ROOT / "sdks" / "openapi" / "bb-embed.v1.yaml"
SIBLING_FIXTURE = REPO_ROOT / "sdks" / "typescript" / "test" / "fixtures" / "contract.json"
CONFORMANCE = REPO_ROOT / "conformance" / "representation_ids.json"
BASE_URL = "https://api.test"
API_KEY = "test-key-not-real"
INDEX_ID = "idx_01JDZ3K6Q8R9S0T1V2W3X4Y5Z6"
OPERATION_ID = "op_01JDZ3K6Q8R9S0T1V2W3X4Y5Z6"


def example(operation_id: str, status: int | str = 200, name: str | None = None) -> dict[str, Any]:
    """A response example from the contract (verbatim)."""
    examples = FIXTURES["operations"][operation_id]["responses"][str(status)]["examples"]
    key = name if name is not None else next(iter(examples))
    return copy.deepcopy(examples[key])


def expanded(operation_id: str, status: int | str, name: str) -> dict[str, Any]:
    """A response example whose abbreviated tensors were tiled to their full shape."""
    return copy.deepcopy(FIXTURES["expanded"][f"{operation_id}/{status}/{name}"])


def request_example(operation_id: str, name: str = "example") -> dict[str, Any]:
    return copy.deepcopy(FIXTURES["operations"][operation_id]["request_examples"][name])


STATUS_OF_CODE = {code: status for status, codes in ERROR_CODES.items() for code in codes}


def error_body(code: str, message: str | None = None, **details: Any) -> dict[str, Any]:
    """The contract's example body for ``code`` if it has one, else a minimal envelope."""
    for e in FIXTURES["errors"]:
        if e["code"] == code and message is None and not details:
            return copy.deepcopy(e["body"])
    err: dict[str, Any] = {"code": code, "message": message or f"{code} happened"}
    if details:
        err["details"] = details
    return {"error": err}


def operation_body(
    status: str = "completed",
    *,
    op_id: str = OPERATION_ID,
    items: list[dict[str, Any]] | None = None,
    **counts: int,
) -> dict[str, Any]:
    """An ``Operation`` body (counts default to one upserted item when completed)."""
    c = {
        "total": 1,
        "pending": 0,
        "upserted": 0,
        "unchanged": 0,
        "deleted": 0,
        "not_found": 0,
        "failed": 0,
        "cancelled": 0,
    }
    if status in ("queued", "running"):
        c["pending"] = 1
    elif status == "completed" and not counts:
        c["upserted"] = 1
    c.update(counts)
    if counts:
        c["total"] = sum(v for k, v in c.items() if k != "total")
    body: dict[str, Any] = {
        "id": op_id,
        "type": "documents.upsert",
        "status": status,
        "index_id": INDEX_ID,
        "counts": c,
        "usage": {"input_tokens": 10 * c["upserted"], "chunks_written": c["upserted"]},
        "error": {"code": "index_deleted", "message": "the index was deleted"}
        if status == "failed"
        else None,
        "cancel_requested": status == "cancelled",
        "created_at": "2026-12-03T10:00:00Z",
        "started_at": None if status == "queued" else "2026-12-03T10:00:00.100Z",
        "finished_at": "2026-12-03T10:00:01Z" if status in ("completed", "failed", "cancelled") else None,
    }
    if items is not None:
        body["items"] = items
    return body


def item_body(
    position: int, doc_id: str, status: str = "upserted", code: str | None = None
) -> dict[str, Any]:
    return {
        "position": position,
        "doc_id": doc_id,
        "status": status,
        "attempts": 1,
        "chunk_count": 1 if status == "upserted" else None,
        "input_tokens": 10 if status == "upserted" else None,
        "error": {"code": code or "encoding_failed", "message": f"{doc_id} failed", "retryable": False}
        if status == "failed"
        else None,
        "updated_at": "2026-12-03T10:00:01Z",
    }


def page_body(items: list[Any], next_cursor: str | None = None) -> dict[str, Any]:
    return {"data": items, "has_more": next_cursor is not None, "next_cursor": next_cursor}


@dataclass
class Recorded:
    method: str
    path: str
    raw_path: str
    params: dict[str, str]
    query_string: str
    headers: httpx.Headers
    body: Any
    content: bytes


@dataclass
class MockAPI:
    """A scripted server: queue responses (or exceptions), then inspect the recorded requests.
    ``responder`` (if set) answers requests instead of the queue."""

    queue: list[Any] = field(default_factory=list)
    requests: list[Recorded] = field(default_factory=list)
    sleeps: list[float] = field(default_factory=list)
    responder: Callable[[Recorded], httpx.Response] | None = None

    def add(
        self,
        json_body: Any = None,
        status: int = 200,
        headers: dict[str, str] | None = None,
        *,
        text: str | None = None,
        request_id: str | None = "req-test-1",
    ) -> MockAPI:
        hdrs = dict(headers or {})
        if request_id is not None:
            hdrs.setdefault("x-request-id", request_id)
        self.queue.append(("response", status, json_body, hdrs, text))
        return self

    def error(
        self, code: str, status: int | None = None, headers: dict[str, str] | None = None, **details: Any
    ) -> MockAPI:
        return self.add(error_body(code, **details), status or STATUS_OF_CODE[code], headers)

    def fail(self, exc_type: Callable[..., Exception], message: str = "boom") -> MockAPI:
        self.queue.append(("raise", exc_type, message))
        return self

    def handler(self, request: httpx.Request) -> httpx.Response:
        content = request.read()
        body = json.loads(content) if content else None
        rec = Recorded(
            method=request.method,
            path=request.url.path,
            raw_path=request.url.raw_path.decode("ascii").split("?")[0],
            params=dict(request.url.params),
            query_string=request.url.query.decode("ascii"),
            headers=request.headers,
            body=body,
            content=content,
        )
        self.requests.append(rec)
        if self.responder is not None:
            return self.responder(rec)
        if not self.queue:
            raise AssertionError(f"unexpected request {request.method} {request.url}")
        item = self.queue.pop(0)
        if item[0] == "raise":
            raise item[1](item[2], request=request)
        _, status, json_body, headers, text = item
        if text is not None:
            return httpx.Response(status, text=text, headers=headers)
        if json_body is None:
            return httpx.Response(status, headers=headers)
        return httpx.Response(status, json=json_body, headers=headers)

    @property
    def last(self) -> Recorded:
        return self.requests[-1]


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only MockTransport is allowed; the default base URL is a live service and must never be
    contacted."""
    real_sync = httpx.HTTPTransport.handle_request
    real_async = httpx.AsyncHTTPTransport.handle_async_request

    def guarded(self: Any, request: httpx.Request) -> Any:
        if request.url.host not in LOOPBACK:
            raise AssertionError(f"real network request attempted: {request.method} {request.url}")
        return real_sync(self, request)

    async def guarded_async(self: Any, request: httpx.Request) -> Any:
        if request.url.host not in LOOPBACK:
            raise AssertionError(f"real network request attempted: {request.method} {request.url}")
        return await real_async(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", guarded)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", guarded_async)


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No test sees the user's environment or stored credentials."""
    monkeypatch.delenv("BREADBOWL_API_KEY", raising=False)
    monkeypatch.delenv("BREADBOWL_BASE_URL", raising=False)
    config = tmp_path / "xdg-config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    return config


@pytest.fixture
def api() -> MockAPI:
    return MockAPI()


@pytest.fixture
def client(api: MockAPI) -> BreadBowl:
    c = BreadBowl(
        API_KEY, base_url=BASE_URL, http_client=httpx.Client(transport=httpx.MockTransport(api.handler))
    )
    c._sleep = api.sleeps.append
    return c


@pytest.fixture
def aclient(api: MockAPI) -> AsyncBreadBowl:
    c = AsyncBreadBowl(
        API_KEY, base_url=BASE_URL, http_client=httpx.AsyncClient(transport=httpx.MockTransport(api.handler))
    )

    async def sleep(seconds: float) -> None:
        api.sleeps.append(seconds)

    c._sleep = sleep
    return c


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
