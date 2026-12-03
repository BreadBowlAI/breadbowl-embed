"""Bulk ingestion: stream any number of documents into an index as batched operations.

* **Streaming.** Documents come from an iterable (or async iterable) of mappings or a JSONL file
  (``.jsonl`` or ``.jsonl.gz``), read lazily: at most ``concurrency`` batches plus the one being
  filled are in memory.
* **Batching.** A batch holds at most ``max_documents_per_batch`` documents and serializes to at
  most ``max_batch_request_bytes`` (the index's model limits, else the contract's defaults).
  A ``doc_id`` repeated within a batch starts a new batch, and a batch never runs while an
  earlier batch with one of its ``doc_id``\\s is in flight, so the last version wins.
* **Validation.** Documents the server would reject (bad ``doc_id``, empty or oversized text,
  invalid metadata, unknown fields) are reported as failures locally instead of failing their
  whole batch. A batch the server still rejects for some documents (422 with
  ``issues[].path = ["documents", i, ...]``) is resent without them; a 413 batch is split.
* **Idempotency.** Each batch's ``Idempotency-Key`` is a hash of the index id and the batch's
  canonical JSON, so re-running after a crash replays the same operations instead of
  creating new ones (the server keeps keys for 24 hours; after that, unchanged documents are
  reported ``unchanged`` and not billed).
* **Checkpoint.** With ``checkpoint=path``, every finished batch is appended (and fsynced) to a
  JSONL file; a re-run skips batches already recorded and adds their counts to the result.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import AsyncIterable, Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import anyio

from . import _calls as calls
from ._base import RequestOptions
from ._bridge import convert_chunk, representation_id_of
from ._errors import (
    APIStatusError,
    BreadBowlError,
    PayloadTooLargeError,
    QueueFullError,
    RequestValidationError,
)
from ._generated import DEFAULT_MODEL_LIMITS
from ._models import AsyncOperation, BaseOperation, Index, Operation, OperationItem
from ._utils import compact

if TYPE_CHECKING:  # pragma: no cover
    from ._client import AsyncBreadBowl, BreadBowl

__all__ = [
    "IngestProgress",
    "IngestFailure",
    "IngestResult",
    "IngestError",
    "CHECKPOINT_FORMAT",
    "DEFAULT_CONCURRENCY",
]

CHECKPOINT_FORMAT = "breadbowl-ingest-checkpoint"
CHECKPOINT_VERSION = 1
KEY_PREFIX = "bb-ingest-v1-"
DEFAULT_CONCURRENCY = 4
DOCUMENT_FIELDS = frozenset({"doc_id", "text", "metadata", "chunks"})
METADATA_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
METADATA_STRING_MAX = 1024
# Long polls of ingestion waits stay short so an interrupted run stops promptly.
INGEST_LONG_POLL = 10
QUEUE_FULL_PATIENCE = 600.0
QUEUE_FULL_DEFAULT_WAIT = 5.0


# ---------------------------------------------------------------------------- results


@dataclass(frozen=True)
class IngestFailure:
    """A document that was not stored."""

    doc_id: str | None
    code: str
    """``failed`` item codes from the server (``document_invalid``, ``encoding_failed``, ...),
    or a local one: ``invalid_document``, ``invalid_json``, ``document_too_large``,
    ``validation_error``, ``payload_too_large``."""
    message: str
    retryable: bool
    position: int | None = None
    """Position of the document in the source (0-based; the line number minus one for JSONL)."""
    operation_id: str | None = None
    """The operation that reported it; ``None`` when the document never reached one."""


@dataclass
class IngestProgress:
    """Passed to ``on_progress`` after each batch finishes (or is skipped) and once at the end."""

    documents_read: int = 0
    batches_submitted: int = 0
    batches_finished: int = 0
    batches_skipped: int = 0
    in_flight: int = 0
    upserted: int = 0
    unchanged: int = 0
    failed: int = 0
    cancelled: int = 0
    input_tokens: int = 0
    elapsed: float = 0.0
    done: bool = False

    @property
    def documents_done(self) -> int:
        """Documents with a final outcome so far."""
        return self.upserted + self.unchanged + self.failed + self.cancelled


@dataclass
class IngestResult:
    """What an ingestion did, including batches resumed from a checkpoint."""

    index_id: str
    documents: int = 0
    """Documents read from the source."""
    upserted: int = 0
    unchanged: int = 0
    """Same text, metadata and representation as stored: nothing encoded, nothing billed."""
    failed: int = 0
    """Documents not stored: failed items plus documents rejected before reaching the server."""
    cancelled: int = 0
    input_tokens: int = 0
    chunks_written: int = 0
    batches: int = 0
    batches_skipped: int = 0
    """Batches already recorded in the checkpoint, not sent again."""
    operation_ids: list[str] = field(default_factory=list)
    failures: list[IngestFailure] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def failed_items(self) -> list[IngestFailure]:
        return self.failures

    @property
    def ok(self) -> bool:
        return self.failed == 0 and self.cancelled == 0

    def raise_for_failures(self) -> IngestResult:
        """Raise :class:`IngestError` if any document failed or was cancelled."""
        if not self.ok:
            shown = ", ".join(f"{f.doc_id} ({f.code})" for f in self.failures[:5])
            more = "" if len(self.failures) <= 5 else f" and {len(self.failures) - 5} more"
            raise IngestError(
                f"{self.failed} documents failed and {self.cancelled} were cancelled: {shown}{more}", self
            )
        return self


class IngestError(BreadBowlError):
    """Ingestion stopped (or ``raise_for_failures``). ``result`` has everything finished so far;
    with a checkpoint, running the same ingestion again resumes after it."""

    def __init__(self, message: str, result: IngestResult) -> None:
        super().__init__(message)
        self.result = result


# ---------------------------------------------------------------------------- planning


def _dumps(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def batch_key(index_id: str, body: Mapping[str, Any]) -> str:
    """The deterministic ``Idempotency-Key`` of a batch: index id plus canonical body."""
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(f"{index_id}\n{canonical}".encode()).hexdigest()
    return KEY_PREFIX + digest


@dataclass
class _Limits:
    max_documents: int
    max_bytes: int
    max_doc_id_length: int
    max_document_bytes: int
    max_metadata_keys: int
    max_metadata_bytes: int
    max_chunks_per_document: int

    @classmethod
    def from_model(cls, limits: Mapping[str, Any]) -> _Limits:
        def get(name: str) -> int:
            value = limits.get(name)
            default = DEFAULT_MODEL_LIMITS[name]
            assert default is not None
            return value if isinstance(value, int) and value > 0 else default

        return cls(
            max_documents=get("max_documents_per_batch"),
            max_bytes=get("max_batch_request_bytes"),
            max_doc_id_length=get("max_doc_id_length"),
            max_document_bytes=get("max_document_bytes"),
            max_metadata_keys=get("max_metadata_keys"),
            max_metadata_bytes=get("max_metadata_bytes"),
            max_chunks_per_document=get("max_chunks_per_document"),
        )


@dataclass
class _Part:
    """Documents sent in one request (a batch, or part of one after a server rejection)."""

    docs: list[dict[str, Any]]
    positions: list[int]
    body: dict[str, Any]
    key: str


@dataclass
class _Batch:
    seq: int
    part: _Part
    doc_ids: frozenset[str]


class _Rejected(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _Planner:
    def __init__(
        self,
        index_id: str,
        limits: _Limits,
        *,
        representation_id: str | None,
        force: bool | None,
        vector_dtype: str,
    ) -> None:
        self.index_id = index_id
        self.limits = limits
        self.vector_dtype = vector_dtype
        self.has_rid = representation_id is not None
        self.extras = compact({"representation_id": representation_id, "force": force})
        self.overhead = len(_dumps({"documents": [], **self.extras}))
        self.rejected: list[IngestFailure] = []
        self.read = 0
        self._seq = 0
        self._docs: list[dict[str, Any]] = []
        self._positions: list[int] = []
        self._ids: set[str] = set()
        self._bytes = self.overhead

    # -------------------------------------------------------------- validation
    def _metadata(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise _Rejected("invalid_document", "metadata must be an object")
        lim = self.limits
        if len(value) > lim.max_metadata_keys:
            raise _Rejected(
                "invalid_document", f"metadata has {len(value)} keys; the limit is {lim.max_metadata_keys}"
            )
        for key, item in value.items():
            if not isinstance(key, str) or not METADATA_KEY.match(key):
                raise _Rejected(
                    "invalid_document", f"metadata key {key!r} must be 1-64 letters, digits, '_' or '-'"
                )
            if isinstance(item, str):
                if len(item) > METADATA_STRING_MAX:
                    raise _Rejected(
                        "invalid_document", f"metadata.{key} is longer than {METADATA_STRING_MAX} characters"
                    )
            elif isinstance(item, (int, float)):
                if not isinstance(item, bool) and not math.isfinite(item):
                    raise _Rejected("invalid_document", f"metadata.{key} must be finite")
            else:
                raise _Rejected(
                    "invalid_document",
                    f"metadata.{key} must be a string, number or boolean, not {type(item).__name__}",
                )
        out = dict(value)
        if len(_dumps(out)) > lim.max_metadata_bytes:
            raise _Rejected(
                "invalid_document", f"metadata serializes to more than {lim.max_metadata_bytes} bytes"
            )
        return out

    def _prepare(self, raw: Any, position: int) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise _Rejected("invalid_document", f"a document must be an object, not {type(raw).__name__}")
        unknown = sorted(str(k) for k in raw if k not in DOCUMENT_FIELDS)
        if unknown:
            raise _Rejected(
                "invalid_document",
                f"unknown field(s) {', '.join(unknown)}; documents take doc_id, text, metadata and chunks",
            )
        lim = self.limits
        doc_id = raw.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise _Rejected("invalid_document", "doc_id must be a non-empty string")
        if len(doc_id) > lim.max_doc_id_length:
            raise _Rejected("invalid_document", f"doc_id is longer than {lim.max_doc_id_length} characters")
        doc: dict[str, Any] = {"doc_id": doc_id}
        text, chunks, metadata = raw.get("text"), raw.get("chunks"), raw.get("metadata")
        if text is None and chunks is None:
            raise _Rejected("invalid_document", "a document needs text or chunks")
        if text is not None:
            if not isinstance(text, str):
                raise _Rejected("invalid_document", "text must be a string")
            if not text:
                raise _Rejected("document_empty", "text is empty")
            if len(text.encode("utf-8")) > lim.max_document_bytes:
                raise _Rejected(
                    "document_too_large", f"text is larger than {lim.max_document_bytes} bytes (UTF-8)"
                )
            doc["text"] = text
        if metadata is not None:
            doc["metadata"] = self._metadata(metadata)
        if chunks is not None:
            if not self.has_rid:
                raise _Rejected(
                    "invalid_document", "documents with chunks need ingest(..., representation_id=...)"
                )
            if isinstance(chunks, (str, Mapping)) or not isinstance(chunks, Iterable):
                raise _Rejected("invalid_vectors", "chunks must be a list")
            items = list(chunks)
            if not items or len(items) > lim.max_chunks_per_document:
                raise _Rejected(
                    "invalid_vectors",
                    f"a document has 1 to {lim.max_chunks_per_document} chunks, not {len(items)}",
                )
            try:
                doc["chunks"] = [
                    convert_chunk(c, dtype=self.vector_dtype, where=f"chunks[{j}]")
                    for j, c in enumerate(items)
                ]
            except (TypeError, ValueError) as exc:
                raise _Rejected("invalid_vectors", str(exc)) from None
        return doc

    # -------------------------------------------------------------- batches
    def add(self, raw: Any, position: int) -> list[_Batch]:
        self.read += 1
        try:
            doc = self._prepare(raw, position)
            size = len(_dumps(doc))
        except _Rejected as rej:
            doc_id = raw.get("doc_id") if isinstance(raw, Mapping) else None
            self.reject(doc_id if isinstance(doc_id, str) else None, rej.code, rej.message, position)
            return []
        except ValueError as exc:  # not serializable as JSON (NaN, ...)
            self.reject(raw.get("doc_id"), "invalid_document", str(exc), position)
            return []
        if self.overhead + size > self.limits.max_bytes:
            self.reject(
                doc["doc_id"],
                "document_too_large",
                f"the document serializes to {size} bytes; "
                f"a batch request takes at most {self.limits.max_bytes}",
                position,
            )
            return []
        closed: list[_Batch] = []
        sep = 1 if self._docs else 0
        if self._docs and (
            len(self._docs) >= self.limits.max_documents
            or self._bytes + sep + size > self.limits.max_bytes
            or doc["doc_id"] in self._ids
        ):
            closed.append(self._close())
            sep = 0
        self._docs.append(doc)
        self._positions.append(position)
        self._ids.add(doc["doc_id"])
        self._bytes += sep + size
        if len(self._docs) >= self.limits.max_documents:
            closed.append(self._close())
        return closed

    def reject(self, doc_id: Any, code: str, message: str, position: int | None) -> None:
        self.rejected.append(
            IngestFailure(
                doc_id=doc_id if isinstance(doc_id, str) else None,
                code=code,
                message=message,
                retryable=False,
                position=position,
            )
        )

    def finish(self) -> list[_Batch]:
        return [self._close()] if self._docs else []

    def part(self, docs: list[dict[str, Any]], positions: list[int]) -> _Part:
        body = {"documents": docs, **self.extras}
        return _Part(docs, positions, body, batch_key(self.index_id, body))

    def _close(self) -> _Batch:
        part = self.part(self._docs, self._positions)
        batch = _Batch(self._seq, part, frozenset(self._ids))
        self._seq += 1
        self._docs, self._positions, self._ids, self._bytes = [], [], set(), self.overhead
        return batch


# ---------------------------------------------------------------------------- sources


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_jsonl(source: str | os.PathLike[str] | TextIO) -> Iterator[Any]:
    """Objects of a JSONL file (a path, ``.gz`` allowed, or an open text stream), one line at a
    time. A line that is not JSON yields an ``_InvalidLine`` (reported as a failure, not raised);
    blank lines are skipped."""
    if isinstance(source, (str, os.PathLike)):
        with _open_text(Path(source)) as fh:
            yield from _parse_lines(fh)
    else:
        yield from _parse_lines(source)


def _parse_lines(lines: Iterable[str]) -> Iterator[Any]:
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            yield _Blank
            continue
        try:
            yield json.loads(line)
        except ValueError as exc:
            yield _InvalidLine(lineno, str(exc))


class _InvalidLine:
    def __init__(self, lineno: int, error: str) -> None:
        self.lineno = lineno
        self.error = error


_Blank = object()


def _feed(planner: _Planner, item: Any, position: int) -> list[_Batch]:
    if item is _Blank:
        return []
    if isinstance(item, _InvalidLine):
        planner.read += 1
        planner.reject(None, "invalid_json", f"line {item.lineno}: {item.error}", position)
        return []
    return planner.add(item, position)


def _source(documents: Any) -> Iterable[Any]:
    if isinstance(documents, (str, os.PathLike)):
        return iter_jsonl(documents)
    if isinstance(documents, (bytes, Mapping)):
        raise TypeError("documents must be an iterable of documents or the path of a JSONL file")
    if not isinstance(documents, Iterable):
        raise TypeError(f"documents must be an iterable or a path, not {type(documents).__name__}")
    return documents


# ---------------------------------------------------------------------------- checkpoint


@dataclass
class _Record:
    key: str
    seq: int
    operation_ids: list[str]
    documents: int
    upserted: int
    unchanged: int
    failed: int
    cancelled: int
    input_tokens: int
    chunks_written: int
    failures: list[IngestFailure]


class _Checkpoint:
    """An append-only JSONL file: a header line, then one line per finished batch."""

    def __init__(self, path: Path, index_id: str) -> None:
        self.path = path
        self.index_id = index_id
        self.done: dict[str, _Record] = {}
        self._fh: TextIO | None = None
        self._lock = threading.Lock()

    def open(self) -> _Checkpoint:
        if self.path.exists() and self.path.stat().st_size > 0:
            self._load()
            fh = self.path.open("a", encoding="utf-8")
            self._fh = fh
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.path.open("w", encoding="utf-8")
        self._fh = fh
        self._write({"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION, "index_id": self.index_id})
        return self

    def _load(self) -> None:
        with self.path.open("r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        try:
            header = json.loads(lines[0])
        except (ValueError, IndexError):
            header = None
        if not isinstance(header, dict) or header.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{self.path} is not an ingestion checkpoint")
        if header.get("version") != CHECKPOINT_VERSION:
            raise ValueError(
                f"{self.path} has checkpoint version {header.get('version')}; expected {CHECKPOINT_VERSION}"
            )
        if header.get("index_id") != self.index_id:
            raise ValueError(
                f"{self.path} records an ingestion into index {header.get('index_id')}, not {self.index_id}"
            )
        for line in lines[1:]:
            try:
                data = json.loads(line)
                record = _Record(
                    key=data["key"],
                    seq=data["batch"],
                    operation_ids=list(data["operation_ids"]),
                    documents=data["documents"],
                    upserted=data["upserted"],
                    unchanged=data["unchanged"],
                    failed=data["failed"],
                    cancelled=data["cancelled"],
                    input_tokens=data["input_tokens"],
                    chunks_written=data["chunks_written"],
                    failures=[IngestFailure(**f) for f in data["failures"]],
                )
            except (ValueError, KeyError, TypeError):
                continue  # a line torn by a crash; that batch is simply sent again
            self.done[record.key] = record

    def record(self, record: _Record) -> None:
        line = {
            "batch": record.seq,
            "key": record.key,
            "operation_ids": record.operation_ids,
            "documents": record.documents,
            "upserted": record.upserted,
            "unchanged": record.unchanged,
            "failed": record.failed,
            "cancelled": record.cancelled,
            "input_tokens": record.input_tokens,
            "chunks_written": record.chunks_written,
            "failures": [asdict(f) for f in record.failures],
        }
        with self._lock:
            self._write(line)
            self.done[record.key] = record

    def _write(self, value: Any) -> None:
        assert self._fh is not None
        self._fh.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ---------------------------------------------------------------------------- shared run state


def _bad_positions(error: RequestValidationError, count: int) -> dict[int, str]:
    """Documents a ``validation_error`` blames (``issues[].path`` = ``["documents", i, ...]``)."""
    bad: dict[int, str] = {}
    for issue in error.issues:
        path = issue.get("path") if isinstance(issue, Mapping) else None
        if (
            isinstance(path, list)
            and len(path) >= 2
            and path[0] == "documents"
            and isinstance(path[1], int)
            and not isinstance(path[1], bool)
            and 0 <= path[1] < count
        ):
            where = ".".join(str(p) for p in path[2:])
            message = str(issue.get("message") or "invalid")
            bad.setdefault(path[1], f"{where}: {message}" if where else message)
    return bad


def _item_failure(item: OperationItem, operation_id: str, positions: list[int]) -> IngestFailure:
    err = item.error
    position = positions[item.position] if 0 <= item.position < len(positions) else None
    return IngestFailure(
        doc_id=item.doc_id,
        code=err.code if err else "failed",
        message=err.message if err else "failed",
        retryable=err.retryable if err else False,
        position=position,
        operation_id=operation_id,
    )


class _Run:
    """Counters, checkpoint and progress shared by the sync and async runners."""

    def __init__(
        self,
        index_id: str,
        planner: _Planner,
        checkpoint: _Checkpoint | None,
        on_progress: Callable[[IngestProgress], None] | None,
    ) -> None:
        self.planner = planner
        self.checkpoint = checkpoint
        self.on_progress = on_progress
        self.result = IngestResult(index_id=index_id)
        self.progress = IngestProgress()
        self.started = time.monotonic()
        self.in_flight_ids: Counter[str] = Counter()
        self._rejected_seen = 0

    def is_done(self, batch: _Batch) -> _Record | None:
        return self.checkpoint.done.get(batch.part.key) if self.checkpoint else None

    def conflicts(self, batch: _Batch) -> bool:
        return any(self.in_flight_ids[d] for d in batch.doc_ids)

    def submitted(self, batch: _Batch) -> None:
        self.in_flight_ids.update(batch.doc_ids)
        self.progress.batches_submitted += 1
        self.progress.in_flight += 1

    def released(self, batch: _Batch) -> None:
        self.in_flight_ids.subtract(batch.doc_ids)
        self.progress.in_flight -= 1

    def _absorb(self, record: _Record) -> None:
        r = self.result
        r.batches += 1
        r.upserted += record.upserted
        r.unchanged += record.unchanged
        r.failed += record.failed
        r.cancelled += record.cancelled
        r.input_tokens += record.input_tokens
        r.chunks_written += record.chunks_written
        r.operation_ids.extend(record.operation_ids)
        r.failures.extend(record.failures)

    def skipped(self, record: _Record) -> None:
        self._absorb(record)
        self.result.batches_skipped += 1
        self.progress.batches_skipped += 1
        self.report()

    def finished(self, batch: _Batch, operations: list[BaseOperation], failures: list[IngestFailure]) -> None:
        record = _Record(
            key=batch.part.key,
            seq=batch.seq,
            operation_ids=[op.id for op in operations],
            documents=len(batch.part.docs),
            upserted=sum(op.counts.upserted for op in operations),
            unchanged=sum(op.counts.unchanged for op in operations),
            failed=sum(op.counts.failed for op in operations)
            + sum(1 for f in failures if f.operation_id is None),
            cancelled=sum(op.counts.cancelled for op in operations),
            input_tokens=sum(op.usage.input_tokens for op in operations),
            chunks_written=sum(op.usage.chunks_written for op in operations),
            failures=failures,
        )
        if self.checkpoint is not None:
            self.checkpoint.record(record)
        self._absorb(record)
        self.progress.batches_finished += 1
        self.report()

    def _collect_rejected(self) -> None:
        new = self.planner.rejected[self._rejected_seen :]
        self._rejected_seen = len(self.planner.rejected)
        self.result.failed += len(new)
        self.result.failures.extend(new)

    def report(self, done: bool = False) -> None:
        self._collect_rejected()
        r, p = self.result, self.progress
        p.documents_read = self.planner.read
        p.upserted, p.unchanged, p.failed, p.cancelled = r.upserted, r.unchanged, r.failed, r.cancelled
        p.input_tokens = r.input_tokens
        p.elapsed = time.monotonic() - self.started
        p.done = done
        if self.on_progress is not None:
            self.on_progress(p)

    def final(self) -> IngestResult:
        self._collect_rejected()
        self.result.documents = self.planner.read
        self.result.failures.sort(key=lambda f: (f.position is None, f.position or 0))
        self.result.elapsed = time.monotonic() - self.started
        return self.result

    def close(self) -> None:
        if self.checkpoint is not None:
            self.checkpoint.close()


def _resolve_limits(model_limits: Any, batch_size: int | None, max_batch_bytes: int | None) -> _Limits:
    raw = model_limits.to_dict() if model_limits is not None else {}
    limits = _Limits.from_model(raw)
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        limits.max_documents = min(batch_size, limits.max_documents)
    if max_batch_bytes is not None:
        if isinstance(max_batch_bytes, bool) or not isinstance(max_batch_bytes, int) or max_batch_bytes < 1:
            raise ValueError("max_batch_bytes must be a positive integer")
        limits.max_bytes = min(max_batch_bytes, limits.max_bytes)
    return limits


def _check_concurrency(concurrency: int) -> None:
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")


def _operation_failed(op: BaseOperation) -> str:
    err = op.error
    reason = f"{err.code}: {err.message}" if err else "no reason given"
    return f"operation {op.id} failed as a whole ({reason})"


class _Fatal(Exception):
    pass


# ---------------------------------------------------------------------------- sync runner


class SyncIngest:
    def __init__(
        self,
        client: BreadBowl,
        *,
        concurrency: int,
        poll_interval: float | None,
        options: RequestOptions,
    ) -> None:
        self.client = client
        self.concurrency = concurrency
        self.poll_interval = poll_interval
        self.options = options
        self.index_id = ""
        self.stop = threading.Event()

    def _submit(self, part: _Part) -> Operation:
        waited = 0.0
        while True:
            try:
                return self.client._call(
                    calls.upsert_documents(
                        Operation,
                        self.index_id,
                        part.body,
                        wait=None,
                        idempotency_key=part.key,
                        options=self.options,
                    )
                )
            except QueueFullError as err:
                delay = err.retry_after if err.retry_after is not None else QUEUE_FULL_DEFAULT_WAIT
                if waited + delay > QUEUE_FULL_PATIENCE or self.stop.is_set():
                    raise
                self.client._sleep(delay)
                waited += delay

    def run_batch(self, planner: _Planner, batch: _Batch) -> tuple[list[BaseOperation], list[IngestFailure]]:
        operations: list[BaseOperation] = []
        failures: list[IngestFailure] = []
        queue = [batch.part]
        while queue:
            part = queue.pop(0)
            try:
                op = self._submit(part)
            except RequestValidationError as err:
                bad = _bad_positions(err, len(part.docs))
                if not bad:
                    raise
                for i, message in sorted(bad.items()):
                    failures.append(
                        IngestFailure(
                            part.docs[i]["doc_id"], "validation_error", message, False, part.positions[i]
                        )
                    )
                keep = [i for i in range(len(part.docs)) if i not in bad]
                if keep:
                    queue.append(
                        planner.part([part.docs[i] for i in keep], [part.positions[i] for i in keep])
                    )
                continue
            except PayloadTooLargeError as err:
                if len(part.docs) == 1:
                    failures.append(
                        IngestFailure(
                            part.docs[0]["doc_id"], "payload_too_large", err.message, False, part.positions[0]
                        )
                    )
                    continue
                half = len(part.docs) // 2
                queue.append(planner.part(part.docs[:half], part.positions[:half]))
                queue.append(planner.part(part.docs[half:], part.positions[half:]))
                continue
            op = self.client.operations._wait(
                op,
                timeout=None,
                poll_interval=self.poll_interval,
                options=self.options,
                max_long_poll=INGEST_LONG_POLL,
                stop=self.stop.is_set,
            )
            if not op.done:
                raise _Fatal(f"stopped while operation {op.id} was {op.status}")
            if op.status == "failed":
                raise _Fatal(_operation_failed(op))
            operations.append(op)
            failures.extend(_item_failure(i, op.id, part.positions) for i in op.failed_items())
        return operations, failures

    def run(self, run: _Run, source: Iterable[Any]) -> IngestResult:
        planner = run.planner
        pending: dict[Future[tuple[list[BaseOperation], list[IngestFailure]]], _Batch] = {}
        fatal: BaseException | None = None
        pool = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="breadbowl-ingest")

        def harvest(block: bool) -> None:
            nonlocal fatal
            if not pending:
                return
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED, timeout=None if block else 0)
            for fut in done:
                batch = pending.pop(fut)
                run.released(batch)
                try:
                    operations, failures = fut.result()
                except BaseException as exc:  # noqa: BLE001 - reported below
                    fatal = fatal or exc
                    continue
                run.finished(batch, operations, failures)

        def schedule(batch: _Batch) -> None:
            record = run.is_done(batch)
            if record is not None:
                run.skipped(record)
                return
            while pending and (len(pending) >= self.concurrency or run.conflicts(batch)) and fatal is None:
                harvest(block=True)
            if fatal is not None:
                return
            run.submitted(batch)
            pending[pool.submit(self.run_batch, planner, batch)] = batch

        try:
            try:
                for position, item in enumerate(source):
                    for batch in _feed(planner, item, position):
                        schedule(batch)
                    if fatal is not None:
                        break
                if fatal is None:
                    for batch in planner.finish():
                        schedule(batch)
            except Exception as exc:  # the source or on_progress failed: finish what is in flight
                fatal = fatal or exc
            while pending:
                harvest(block=True)
        except BaseException:  # KeyboardInterrupt: stop polling and leave at once
            self.stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            run.close()
            raise
        pool.shutdown(wait=True)
        run.close()
        if fatal is not None:
            result = run.final()
            raise IngestError(f"ingestion stopped: {fatal}", result) from fatal
        run.report(done=True)
        return run.final()


# ---------------------------------------------------------------------------- async runner


class AsyncIngest:
    def __init__(
        self,
        client: AsyncBreadBowl,
        *,
        concurrency: int,
        poll_interval: float | None,
        options: RequestOptions,
    ) -> None:
        self.client = client
        self.concurrency = concurrency
        self.poll_interval = poll_interval
        self.options = options
        self.index_id = ""

    async def _submit(self, part: _Part) -> AsyncOperation:
        waited = 0.0
        while True:
            try:
                return await self.client._call(
                    calls.upsert_documents(
                        AsyncOperation,
                        self.index_id,
                        part.body,
                        wait=None,
                        idempotency_key=part.key,
                        options=self.options,
                    )
                )
            except QueueFullError as err:
                delay = err.retry_after if err.retry_after is not None else QUEUE_FULL_DEFAULT_WAIT
                if waited + delay > QUEUE_FULL_PATIENCE:
                    raise
                await self.client._sleep(delay)
                waited += delay

    async def run_batch(
        self, planner: _Planner, batch: _Batch
    ) -> tuple[list[BaseOperation], list[IngestFailure]]:
        operations: list[BaseOperation] = []
        failures: list[IngestFailure] = []
        queue = [batch.part]
        while queue:
            part = queue.pop(0)
            try:
                op = await self._submit(part)
            except RequestValidationError as err:
                bad = _bad_positions(err, len(part.docs))
                if not bad:
                    raise
                for i, message in sorted(bad.items()):
                    failures.append(
                        IngestFailure(
                            part.docs[i]["doc_id"], "validation_error", message, False, part.positions[i]
                        )
                    )
                keep = [i for i in range(len(part.docs)) if i not in bad]
                if keep:
                    queue.append(
                        planner.part([part.docs[i] for i in keep], [part.positions[i] for i in keep])
                    )
                continue
            except PayloadTooLargeError as err:
                if len(part.docs) == 1:
                    failures.append(
                        IngestFailure(
                            part.docs[0]["doc_id"], "payload_too_large", err.message, False, part.positions[0]
                        )
                    )
                    continue
                half = len(part.docs) // 2
                queue.append(planner.part(part.docs[:half], part.positions[:half]))
                queue.append(planner.part(part.docs[half:], part.positions[half:]))
                continue
            op = await self.client.operations._wait(
                op,
                timeout=None,
                poll_interval=self.poll_interval,
                options=self.options,
                max_long_poll=INGEST_LONG_POLL,
            )
            if op.status == "failed":
                raise _Fatal(_operation_failed(op))
            operations.append(op)
            failures.extend(_item_failure(i, op.id, part.positions) for i in await op.failed_items())
        return operations, failures

    async def run(self, run: _Run, source: Iterable[Any] | AsyncIterable[Any]) -> IngestResult:
        planner = run.planner
        send, receive = anyio.create_memory_object_stream[
            tuple[_Batch, tuple[list[BaseOperation], list[IngestFailure]] | None, BaseException | None]
        ](math.inf)
        in_flight = 0
        fatal: BaseException | None = None

        async def worker(batch: _Batch) -> None:
            try:
                outcome = await self.run_batch(planner, batch)
            except Exception as exc:  # noqa: BLE001 - handed to the coordinator
                await send.send((batch, None, exc))
            else:
                await send.send((batch, outcome, None))

        async def harvest() -> None:
            nonlocal in_flight, fatal
            batch, outcome, exc = await receive.receive()
            in_flight -= 1
            run.released(batch)
            if exc is not None or outcome is None:
                fatal = fatal or exc
                return
            run.finished(batch, *outcome)

        async def schedule(tg: Any, batch: _Batch) -> None:
            nonlocal in_flight
            record = run.is_done(batch)
            if record is not None:
                run.skipped(record)
                return
            while in_flight and (in_flight >= self.concurrency or run.conflicts(batch)) and fatal is None:
                await harvest()
            if fatal is not None:
                return
            run.submitted(batch)
            in_flight += 1
            tg.start_soon(worker, batch)

        try:
            async with anyio.create_task_group() as tg:
                try:
                    position = 0
                    if isinstance(source, AsyncIterable):
                        async for item in source:
                            for batch in _feed(planner, item, position):
                                await schedule(tg, batch)
                            position += 1
                            if fatal is not None:
                                break
                    else:
                        for item in source:
                            for batch in _feed(planner, item, position):
                                await schedule(tg, batch)
                            position += 1
                            if fatal is not None:
                                break
                    if fatal is None:
                        for batch in planner.finish():
                            await schedule(tg, batch)
                except Exception as exc:
                    fatal = fatal or exc
                while in_flight:
                    await harvest()
        finally:
            run.close()
        if fatal is not None:
            result = run.final()
            raise IngestError(f"ingestion stopped: {fatal}", result) from fatal
        run.report(done=True)
        return run.final()


# ---------------------------------------------------------------------------- entry points


def _rid(representation_id: Any) -> str | None:
    return None if representation_id is None else representation_id_of(representation_id)


def _model_limits_sync(client: BreadBowl, index: Index) -> Any:
    try:
        return client.models.get(index.model.id).limits
    except APIStatusError:
        return None


async def _model_limits_async(client: AsyncBreadBowl, index: Index) -> Any:
    try:
        return (await client.models.get(index.model.id)).limits
    except APIStatusError:
        return None


def _checkpoint(path: str | os.PathLike[str] | None, index_id: str) -> _Checkpoint | None:
    return None if path is None else _Checkpoint(Path(path), index_id).open()


def ingest_sync(
    client: BreadBowl,
    index: Any,
    documents: Any,
    *,
    batch_size: int | None,
    max_batch_bytes: int | None,
    concurrency: int,
    on_progress: Callable[[IngestProgress], None] | None,
    checkpoint: str | os.PathLike[str] | None,
    representation_id: Any,
    force: bool | None,
    vector_dtype: str,
    poll_interval: float | None,
    options: RequestOptions,
) -> IngestResult:
    _check_concurrency(concurrency)
    source = _source(documents)
    rid = _rid(representation_id)
    idx = index if isinstance(index, Index) else client.indexes.get(index, **options)
    limits = _resolve_limits(_model_limits_sync(client, idx), batch_size, max_batch_bytes)
    planner = _Planner(idx.id, limits, representation_id=rid, force=force, vector_dtype=vector_dtype)
    run = _Run(idx.id, planner, _checkpoint(checkpoint, idx.id), on_progress)
    runner = SyncIngest(client, concurrency=concurrency, poll_interval=poll_interval, options=options)
    runner.index_id = idx.id
    return runner.run(run, source)


async def ingest_async(
    client: AsyncBreadBowl,
    index: Any,
    documents: Any,
    *,
    batch_size: int | None,
    max_batch_bytes: int | None,
    concurrency: int,
    on_progress: Callable[[IngestProgress], None] | None,
    checkpoint: str | os.PathLike[str] | None,
    representation_id: Any,
    force: bool | None,
    vector_dtype: str,
    poll_interval: float | None,
    options: RequestOptions,
) -> IngestResult:
    _check_concurrency(concurrency)
    source = documents if isinstance(documents, AsyncIterable) else _source(documents)
    rid = _rid(representation_id)
    idx = index if isinstance(index, Index) else await client.indexes.get(index, **options)
    limits = _resolve_limits(await _model_limits_async(client, idx), batch_size, max_batch_bytes)
    planner = _Planner(idx.id, limits, representation_id=rid, force=force, vector_dtype=vector_dtype)
    run = _Run(idx.id, planner, _checkpoint(checkpoint, idx.id), on_progress)
    runner = AsyncIngest(client, concurrency=concurrency, poll_interval=poll_interval, options=options)
    runner.index_id = idx.id
    return await runner.run(run, source)
