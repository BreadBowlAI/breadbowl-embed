"""Bulk ingestion: batching by count and bytes, concurrency, deterministic keys, checkpoints,
failures, and streaming sources."""

from __future__ import annotations

import gzip
import json
import re
import threading
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from breadbowl import AsyncBreadBowl, BreadBowl, IngestError, IngestProgress
from breadbowl._ingest import KEY_PREFIX, batch_key
from tests.conftest import (
    API_KEY,
    BASE_URL,
    INDEX_ID,
    MockAPI,
    Recorded,
    error_body,
    item_body,
    operation_body,
)
from tests.spec import response_body

REPRESENTATION_ID = "sha256:93153068f8158c80d43e99ec2861fc54cac5e47976e6cd85d79ab729a090db97"


class FakeServer:
    """Indexes, models and operations, enough for ingestion; thread-safe."""

    def __init__(self, *, limits: dict[str, Any] | None = None, model_status: int = 200) -> None:
        self.lock = threading.Lock()
        self.limits = limits or {}
        self.model_status = model_status
        self.fail_ids: dict[str, str] = {}  # doc_id -> item error code
        self.reject: dict[str, str] = {}  # doc_id -> 422 issue message
        self.max_docs_413: int | None = None
        self.queue_full = 0
        self.fatal_on_batch: int | None = None
        self.post_delay = 0.0
        self.get_delay = 0.0
        self.batches: list[list[dict[str, Any]]] = []
        self.keys: list[str] = []
        self.ops: dict[str, dict[str, Any]] = {}
        self.by_key: dict[str, str] = {}
        self.in_flight = 0
        self.max_in_flight = 0
        self.events: list[tuple[str, str]] = []

    # -------------------------------------------------------------- routes
    def __call__(self, req: Recorded) -> httpx.Response:
        if req.method == "GET" and re.fullmatch(r"/v1/indexes/[^/]+", req.path):
            body = response_body("getIndex")
            body["id"] = INDEX_ID
            return httpx.Response(200, json=body)
        if req.method == "GET" and req.path.startswith("/v1/models/"):
            if self.model_status != 200:
                return httpx.Response(self.model_status, json=error_body("not_found"))
            body = response_body("getModel")
            body["limits"].update(self.limits)
            return httpx.Response(200, json=body)
        if req.method == "POST" and req.path == f"/v1/indexes/{INDEX_ID}/documents":
            return self.upsert(req)
        m = re.fullmatch(r"/v1/operations/([^/]+)", req.path)
        if req.method == "GET" and m:
            return self.get_operation(m.group(1))
        raise AssertionError(f"unexpected {req.method} {req.path}")

    def upsert(self, req: Recorded) -> httpx.Response:
        docs = req.body["documents"]
        key = req.headers["idempotency-key"]
        if self.post_delay:
            time.sleep(self.post_delay)
        with self.lock:
            if self.queue_full:
                self.queue_full -= 1
                return httpx.Response(
                    429,
                    json=error_body("queue_full", pending_items=10, limit=10),
                    headers={"Retry-After": "1"},
                )
            if self.max_docs_413 is not None and len(docs) > self.max_docs_413:
                return httpx.Response(413, json=error_body("payload_too_large"))
            issues = [
                {"path": ["documents", i, "metadata"], "message": self.reject[d["doc_id"]]}
                for i, d in enumerate(docs)
                if d["doc_id"] in self.reject
            ]
            if issues:
                body = error_body("validation_error", "invalid documents")
                body["error"]["issues"] = issues
                return httpx.Response(422, json=body)
            if self.fatal_on_batch is not None and len(self.batches) == self.fatal_on_batch:
                self.fatal_on_batch = None
                return httpx.Response(422, json=error_body("validation_error", "the whole body is wrong"))
            if key in self.by_key:  # idempotent replay
                op = self.ops[self.by_key[key]]
                return httpx.Response(
                    202, json=self._view(op, done=False), headers={"Idempotent-Replayed": "true"}
                )
            op_id = f"op_{len(self.ops) + 1:04d}"
            self.by_key[key] = op_id
            self.batches.append(docs)
            self.keys.append(key)
            self.ops[op_id] = {"id": op_id, "docs": docs, "polled": False}
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.events.append(("post", op_id))
        return httpx.Response(202, json=self._view(self.ops[op_id], done=False), headers={"Retry-After": "1"})

    def get_operation(self, op_id: str) -> httpx.Response:
        if self.get_delay:
            time.sleep(self.get_delay)
        with self.lock:
            op = self.ops[op_id]
            if not op["polled"]:
                op["polled"] = True
                self.in_flight -= 1
                self.events.append(("done", op_id))
        return httpx.Response(200, json=self._view(op, done=True), headers={"Preference-Applied": "wait=10"})

    def _view(self, op: dict[str, Any], *, done: bool) -> dict[str, Any]:
        docs = op["docs"]
        if not done:
            body = operation_body("queued", op_id=op["id"])
            body["counts"].update(total=len(docs), pending=len(docs))
            return body
        items = [
            item_body(i, d["doc_id"], "failed", self.fail_ids[d["doc_id"]])
            if d["doc_id"] in self.fail_ids
            else item_body(i, d["doc_id"])
            for i, d in enumerate(docs)
        ]
        failed = sum(1 for d in docs if d["doc_id"] in self.fail_ids)
        return operation_body(
            "completed", op_id=op["id"], items=items, upserted=len(docs) - failed, failed=failed
        )

    @property
    def doc_ids(self) -> list[str]:
        return [d["doc_id"] for batch in self.batches for d in batch]


def make_client(server: FakeServer) -> tuple[BreadBowl, MockAPI]:
    api = MockAPI(responder=server)
    client = BreadBowl(
        API_KEY, base_url=BASE_URL, http_client=httpx.Client(transport=httpx.MockTransport(api.handler))
    )
    client._sleep = api.sleeps.append
    return client, api


def make_aclient(server: FakeServer) -> tuple[AsyncBreadBowl, MockAPI]:
    api = MockAPI(responder=server)
    client = AsyncBreadBowl(
        API_KEY, base_url=BASE_URL, http_client=httpx.AsyncClient(transport=httpx.MockTransport(api.handler))
    )

    async def sleep(seconds: float) -> None:
        api.sleeps.append(seconds)

    client._sleep = sleep
    return client, api


def docs(n: int, start: int = 0, text: str = "text") -> list[dict[str, Any]]:
    return [
        {"doc_id": f"d{i:04d}", "text": f"{text} {i}", "metadata": {"n": i}} for i in range(start, start + n)
    ]


# ---------------------------------------------------------------------------- batching


def test_batches_by_count_and_waits_for_every_operation() -> None:
    server = FakeServer()
    client, _ = make_client(server)
    result = client.ingest("support-articles", docs(25), batch_size=10)
    assert sorted(map(len, server.batches)) == [5, 10, 10]  # concurrent batches arrive in any order
    assert sorted(server.doc_ids) == [d["doc_id"] for d in docs(25)]
    assert (result.documents, result.upserted, result.failed, result.batches) == (25, 25, 0, 3)
    assert result.ok and result.index_id == INDEX_ID and len(result.operation_ids) == 3
    assert result.input_tokens == 250 and result.chunks_written == 25
    assert all(op["polled"] for op in server.ops.values())


def test_batch_size_defaults_to_and_is_capped_by_the_model_limit() -> None:
    server = FakeServer(limits={"max_documents_per_batch": 4})
    client, api = make_client(server)
    client.ingest("kb", docs(10))
    assert sorted(map(len, server.batches)) == [2, 4, 4]
    assert api.requests[1].path == "/v1/models/breadbowl-embed-v1.3"
    server2 = FakeServer(limits={"max_documents_per_batch": 4})
    client2, _ = make_client(server2)
    client2.ingest("kb", docs(10), batch_size=100)
    assert max(len(b) for b in server2.batches) == 4


def test_batches_by_bytes() -> None:
    server = FakeServer(limits={"max_batch_request_bytes": 400})
    client, api = make_client(server)
    result = client.ingest("kb", docs(20, text="x" * 60), concurrency=1)
    posts = [r for r in api.requests if r.method == "POST"]
    assert all(len(r.content) <= 400 for r in posts)
    assert len(posts) > 1 and max(len(b) for b in server.batches) > 1
    assert result.upserted == 20


def test_a_document_larger_than_a_batch_is_reported_not_sent() -> None:
    server = FakeServer(limits={"max_batch_request_bytes": 300})
    client, _ = make_client(server)
    big = {"doc_id": "big", "text": "y" * 400}
    result = client.ingest("kb", [*docs(2), big, *docs(1, start=5)])
    assert "big" not in server.doc_ids and result.upserted == 3
    assert [(f.doc_id, f.code, f.position) for f in result.failures] == [("big", "document_too_large", 2)]


def test_contract_defaults_when_the_model_cannot_be_read() -> None:
    server = FakeServer(model_status=404)
    client, _ = make_client(server)
    client.ingest("kb", docs(1500))
    assert sorted(map(len, server.batches)) == [500, 1000]


def test_a_repeated_doc_id_starts_a_new_batch_that_runs_after_the_first() -> None:
    server = FakeServer()
    client, _ = make_client(server)
    items = [*docs(3), {"doc_id": "d0001", "text": "new version"}, *docs(2, start=10)]
    client.ingest("kb", items, concurrency=4)
    assert [len(b) for b in server.batches] == [3, 3]
    first, second = server.ops["op_0001"], server.ops["op_0002"]
    assert first["docs"][1]["text"] == "text 1" and second["docs"][0]["text"] == "new version"
    assert server.events.index(("done", "op_0001")) < server.events.index(("post", "op_0002"))


# ---------------------------------------------------------------------------- concurrency


@pytest.mark.parametrize("concurrency", [1, 3])
def test_at_most_concurrency_operations_in_flight(concurrency: int) -> None:
    server = FakeServer()
    server.post_delay = 0.01
    server.get_delay = 0.03
    client, _ = make_client(server)
    result = client.ingest("kb", docs(40), batch_size=4, concurrency=concurrency)
    assert result.batches == 10 and result.upserted == 40
    assert server.max_in_flight <= concurrency
    if concurrency > 1:
        assert server.max_in_flight >= 2


def test_invalid_arguments() -> None:
    client, _ = make_client(FakeServer())
    for kwargs in ({"concurrency": 0}, {"batch_size": 0}, {"max_batch_bytes": -1}):
        with pytest.raises(ValueError):
            client.ingest("kb", docs(1), **kwargs)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        client.ingest("kb", {"doc_id": "x"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- keys and checkpoints


def test_idempotency_keys_are_deterministic() -> None:
    server = FakeServer()
    client, _ = make_client(server)
    client.ingest("kb", docs(30), batch_size=10, concurrency=1)
    first = list(server.keys)
    assert all(k.startswith(KEY_PREFIX) and len(k) <= 255 and re.fullmatch(r"[!-~]+", k) for k in first)
    assert first[0] == batch_key(INDEX_ID, {"documents": server.batches[0]})
    # A re-run sends the same keys: the server replays instead of creating new operations.
    server.batches.clear()
    client.ingest("kb", docs(30), batch_size=10, concurrency=1)
    assert server.batches == [] and len(server.ops) == 3
    # Changing one document changes only its batch's key.
    changed = docs(30)
    changed[15]["text"] = "edited"
    client.ingest("kb", changed, batch_size=10, concurrency=1)
    assert len(server.ops) == 4 and server.keys[-1] not in first
    # Another index gets other keys.
    assert batch_key("idx_other", {"documents": server.batches[0]}) != first[0]


def test_checkpoint_resumes_after_a_failure(tmp_path: Path) -> None:
    checkpoint = tmp_path / "run.ckpt"
    server = FakeServer()
    server.fatal_on_batch = 2
    client, _ = make_client(server)
    with pytest.raises(IngestError) as info:
        client.ingest("kb", docs(50), batch_size=10, concurrency=1, checkpoint=checkpoint)
    partial = info.value.result
    assert partial.batches == 2 and partial.upserted == 20
    assert "whole body is wrong" in str(info.value)
    lines = checkpoint.read_text().splitlines()
    assert json.loads(lines[0]) == {
        "format": "breadbowl-ingest-checkpoint",
        "version": 1,
        "index_id": INDEX_ID,
    }
    assert len(lines) == 3
    progress: list[IngestProgress] = []
    result = client.ingest(
        "kb", docs(50), batch_size=10, concurrency=1, checkpoint=checkpoint, on_progress=progress.append
    )
    assert result.batches_skipped == 2 and result.batches == 5 and result.upserted == 50
    assert len(server.batches) == 5  # 2 before the failure, 3 after resuming
    assert progress[-1].done and progress[-1].batches_skipped == 2
    # A third run skips everything.
    again = client.ingest("kb", docs(50), batch_size=10, checkpoint=checkpoint)
    assert again.batches_skipped == 5 and len(server.batches) == 5 and again.upserted == 50


def test_checkpoint_tolerates_a_torn_last_line(tmp_path: Path) -> None:
    checkpoint = tmp_path / "run.ckpt"
    server = FakeServer()
    client, _ = make_client(server)
    client.ingest("kb", docs(20), batch_size=10, concurrency=1, checkpoint=checkpoint)
    text = checkpoint.read_text()
    checkpoint.write_text(text[: len(text) - 20])  # crash in the middle of the last record
    result = client.ingest("kb", docs(20), batch_size=10, concurrency=1, checkpoint=checkpoint)
    assert result.batches_skipped == 1 and result.upserted == 20


def test_checkpoint_of_another_index_is_refused(tmp_path: Path) -> None:
    checkpoint = tmp_path / "run.ckpt"
    checkpoint.write_text(
        json.dumps({"format": "breadbowl-ingest-checkpoint", "version": 1, "index_id": "idx_x"}) + "\n"
    )
    client, _ = make_client(FakeServer())
    with pytest.raises(ValueError, match="idx_x"):
        client.ingest("kb", docs(1), checkpoint=checkpoint)
    checkpoint.write_text("not a checkpoint\n")
    with pytest.raises(ValueError, match="not an ingestion checkpoint"):
        client.ingest("kb", docs(1), checkpoint=checkpoint)


# ---------------------------------------------------------------------------- failures


def test_failed_items_are_collected() -> None:
    server = FakeServer()
    server.fail_ids = {"d0003": "document_invalid", "d0017": "encoding_failed"}
    client, _ = make_client(server)
    result = client.ingest("kb", docs(20), batch_size=10)
    assert result.failed == 2 and result.upserted == 18 and not result.ok
    assert [(f.doc_id, f.code, f.position) for f in result.failures] == [
        ("d0003", "document_invalid", 3),
        ("d0017", "encoding_failed", 17),
    ]
    assert all(f.operation_id in result.operation_ids for f in result.failures)
    assert result.failed_items is result.failures
    with pytest.raises(IngestError, match="2 documents failed"):
        result.raise_for_failures()


def test_invalid_documents_are_reported_locally() -> None:
    server = FakeServer()
    client, _ = make_client(server)
    items: list[Any] = [
        {"doc_id": "ok-1", "text": "fine"},
        {"text": "no id"},
        {"doc_id": "x", "text": "t", "title": "unknown field"},
        {"doc_id": "m", "text": "t", "metadata": {"bad key!": 1}},
        {"doc_id": "e", "text": ""},
        {"doc_id": "nan", "text": "t", "metadata": {"v": float("nan")}},
        "not an object",
        {"doc_id": "v", "text": "t", "chunks": [{"routing": [[1.0]], "value": [[1.0]]}]},
        {"doc_id": "ok-2", "text": "fine"},
    ]
    result = client.ingest("kb", items)
    assert server.doc_ids == ["ok-1", "ok-2"]
    codes = [(f.position, f.code) for f in result.failures]
    assert codes == [
        (1, "invalid_document"),
        (2, "invalid_document"),
        (3, "invalid_document"),
        (4, "document_empty"),
        (5, "invalid_document"),
        (6, "invalid_document"),
        (7, "invalid_document"),
    ]
    assert result.documents == 9 and result.failed == 7 and result.upserted == 2
    assert "representation_id" in result.failures[-1].message


def test_documents_the_server_rejects_are_dropped_and_the_rest_resent() -> None:
    server = FakeServer()
    server.reject = {"d0002": "unknown metadata field"}
    client, _ = make_client(server)
    result = client.ingest("kb", docs(5))
    assert server.doc_ids == ["d0000", "d0001", "d0003", "d0004"]
    assert [(f.doc_id, f.code, f.position) for f in result.failures] == [("d0002", "validation_error", 2)]
    assert "unknown metadata field" in result.failures[0].message


def test_a_413_batch_is_split() -> None:
    server = FakeServer()
    server.max_docs_413 = 3
    client, _ = make_client(server)
    result = client.ingest("kb", docs(10), batch_size=10)
    assert max(len(b) for b in server.batches) <= 3 and sorted(server.doc_ids) == [
        d["doc_id"] for d in docs(10)
    ]
    assert result.upserted == 10 and result.batches == 1


def test_queue_full_waits_and_resubmits() -> None:
    server = FakeServer()
    server.queue_full = 4
    client, api = make_client(server)
    result = client.ingest("kb", docs(3))
    assert result.upserted == 3
    assert api.sleeps.count(1.0) >= 4


def test_a_failed_operation_stops_the_ingestion() -> None:
    server = FakeServer()
    client, _ = make_client(server)
    original = server._view

    def view(op: dict[str, Any], *, done: bool) -> dict[str, Any]:
        body = original(op, done=done)
        if done:
            body = operation_body("failed", op_id=op["id"])
        return body

    server._view = view  # type: ignore[method-assign]
    with pytest.raises(IngestError, match="failed as a whole"):
        client.ingest("kb", docs(3))


def test_a_failing_source_finishes_what_is_in_flight() -> None:
    server = FakeServer()
    client, _ = make_client(server)

    def source() -> Iterator[dict[str, Any]]:
        yield from docs(12)
        raise RuntimeError("disk on fire")

    with pytest.raises(IngestError, match="disk on fire") as info:
        client.ingest("kb", source(), batch_size=5)
    # Full batches already sent are finished; the partial last batch is not sent.
    assert info.value.result.upserted == 10 and len(server.batches) == 2
    assert info.value.result.documents == 12


# ---------------------------------------------------------------------------- sources and progress


def test_jsonl_files(tmp_path: Path) -> None:
    lines = [json.dumps(d) for d in docs(4)]
    lines.insert(2, "")
    lines.insert(3, "{not json")
    path = tmp_path / "docs.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    server = FakeServer()
    client, _ = make_client(server)
    result = client.ingest("kb", path)
    assert server.doc_ids == ["d0000", "d0001", "d0002", "d0003"]
    assert [(f.code, f.position) for f in result.failures] == [("invalid_json", 3)]
    assert "line 4" in result.failures[0].message
    gz = tmp_path / "docs.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(d) for d in docs(3, start=100)))
    assert client.ingest("kb", str(gz)).upserted == 3


def test_sources_are_streamed() -> None:
    server = FakeServer()
    client, _ = make_client(server)
    read: list[int] = []

    def source() -> Iterator[dict[str, Any]]:
        for i in range(30):
            read.append(i)
            yield {"doc_id": f"s{i}", "text": "t"}

    seen_when_first_batch_posted: list[int] = []
    original = server.upsert

    def upsert(req: Recorded) -> httpx.Response:
        if not seen_when_first_batch_posted:
            seen_when_first_batch_posted.append(len(read))
        return original(req)

    server.upsert = upsert  # type: ignore[method-assign]
    client.ingest("kb", source(), batch_size=5, concurrency=1)
    assert seen_when_first_batch_posted[0] < 30  # sent before the whole source was read


def test_progress_reports() -> None:
    server = FakeServer()
    server.fail_ids = {"d0001": "encoding_failed"}
    client, _ = make_client(server)
    reports: list[tuple[int, int, int, bool]] = []
    client.ingest(
        "kb",
        [*docs(6), {"doc_id": ""}],
        batch_size=2,
        concurrency=1,
        on_progress=lambda p: reports.append((p.batches_finished, p.upserted, p.failed, p.done)),
    )
    assert reports[-1] == (3, 5, 2, True)
    assert [r[0] for r in reports[:-1]] == [1, 2, 3]


def test_precomputed_chunks(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    routing = np.zeros((16, 256), dtype=np.float32)
    routing[:, 0] = 1
    value = np.ones((16, 256), dtype=np.float32)
    server = FakeServer()
    client, api = make_client(server)
    client.ingest(
        "kb",
        [
            {
                "doc_id": "v",
                "text": "abc",
                "chunks": [{"routing": routing, "value": value, "char_start": 0, "char_end": 3}],
            }
        ],
        representation_id=REPRESENTATION_ID,
    )
    body = next(r.body for r in api.requests if r.method == "POST")
    assert body["representation_id"] == REPRESENTATION_ID
    chunk = body["documents"][0]["chunks"][0]
    assert chunk["routing"]["dtype"] == "float16" and chunk["routing"]["shape"] == [16, 256]


def test_index_handle_ingest() -> None:
    server = FakeServer()
    client, _ = make_client(server)
    assert client.index("kb").ingest(docs(3)).upserted == 3


# ---------------------------------------------------------------------------- async


@pytest.mark.anyio
async def test_async_ingest_with_an_async_source_and_checkpoint(tmp_path: Path) -> None:
    server = FakeServer()
    server.fail_ids = {"d0004": "encoding_failed"}
    client, _ = make_aclient(server)

    async def source() -> AsyncIterator[dict[str, Any]]:
        for d in docs(23):
            yield d

    checkpoint = tmp_path / "a.ckpt"
    result = await client.ingest("kb", source(), batch_size=5, concurrency=3, checkpoint=checkpoint)
    assert result.upserted == 22 and result.failed == 1 and result.batches == 5
    assert [f.doc_id for f in result.failures] == ["d0004"]
    assert server.max_in_flight <= 3
    again = await client.ingest("kb", docs(23), batch_size=5, checkpoint=checkpoint)
    assert again.batches_skipped == 5 and len(server.batches) == 5


@pytest.mark.anyio
async def test_async_ingest_splits_and_reports_rejections() -> None:
    server = FakeServer()
    server.max_docs_413 = 2
    server.reject = {"d0001": "bad"}
    client, _ = make_aclient(server)
    result = await client.ingest("kb", docs(6))
    assert sorted(server.doc_ids) == ["d0000", "d0002", "d0003", "d0004", "d0005"]
    assert [f.code for f in result.failures] == ["validation_error"]


@pytest.mark.anyio
async def test_async_ingest_stops_on_a_fatal_error() -> None:
    server = FakeServer()
    server.fatal_on_batch = 0
    client, _ = make_aclient(server)
    with pytest.raises(IngestError):
        await client.ingest("kb", docs(3))
