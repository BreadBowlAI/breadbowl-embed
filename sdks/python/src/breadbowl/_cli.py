"""The ``breadbowl`` command-line interface (standard library only)."""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, NoReturn, TextIO, cast

import httpx

from ._client import BreadBowl
from ._config import credentials_path, delete_credentials, save_credentials
from ._errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BreadBowlError,
    NotFoundError,
    OperationTimeoutError,
    PermissionDeniedError,
)
from ._generated import DEFAULT_BASE_URL, MAX_PAGE_SIZE
from ._ingest import IngestError, IngestProgress, IngestResult, iter_jsonl
from ._models import BaseModel, CreatedApiKey, Operation
from ._pagination import SyncPage
from ._version import __version__

__all__ = ["main", "build_parser"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_AUTH = 3
EXIT_NOT_FOUND = 4
EXIT_PARTIAL = 5
EXIT_TIMEOUT = 6
EXIT_CONNECTION = 7
EXIT_INTERRUPTED = 130

EXIT_CODES_HELP = f"""\
exit status:
  0    success
  1    error reported by the API (or an operation that failed as a whole)
  2    invalid usage or input
  3    no API key, key rejected (401) or not allowed (403)
  4    not found (404)
  5    finished, but some documents or items failed or were cancelled
  6    timed out
  7    could not reach the API
  130  interrupted

environment:
  BREADBOWL_API_KEY   API key (overrides the key stored by `breadbowl login`)
  BREADBOWL_BASE_URL  API base URL (default {DEFAULT_BASE_URL})
"""

DEFAULT_LIST_LIMIT = 20


class CLIError(Exception):
    def __init__(self, message: str, code: int = EXIT_ERROR) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


# ---------------------------------------------------------------------------- context and output


class Context:
    def __init__(self, args: argparse.Namespace, http_client: httpx.Client | None) -> None:
        self.args = args
        self.json: bool = bool(getattr(args, "json", False))
        self._http_client = http_client
        self._client: BreadBowl | None = None

    @property
    def out(self) -> TextIO:
        return sys.stdout

    @property
    def err(self) -> TextIO:
        return sys.stderr

    def client(self, api_key: str | None = None, base_url: str | None = None) -> BreadBowl:
        if self._client is None or api_key is not None:
            try:
                client = BreadBowl(
                    api_key,
                    base_url=base_url or self.args.base_url,
                    timeout=self.args.timeout,
                    http_client=self._http_client,
                )
            except BreadBowlError as exc:
                raise CLIError(str(exc), EXIT_AUTH) from None
            if api_key is not None:
                return client
            self._client = client
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    # -------------------------------------------------------------- printing
    def print(self, text: str = "") -> None:
        print(text, file=self.out)

    def note(self, text: str) -> None:
        print(text, file=self.err)

    def emit_json(self, value: Any) -> None:
        json.dump(_jsonable(value), self.out, indent=2, ensure_ascii=False)
        self.out.write("\n")

    def table(self, headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        cells = [[_cell(v) for v in row] for row in rows]
        if not cells:
            self.note("(none)")
            return
        widths = [len(h) for h in headers]
        for row in cells:
            for i, value in enumerate(row):
                widths[i] = max(widths[i], len(value))
        self.print("  ".join(h.upper().ljust(widths[i]) for i, h in enumerate(headers)).rstrip())
        for row in cells:
            self.print("  ".join(value.ljust(widths[i]) for i, value in enumerate(row)).rstrip())

    def fields(self, pairs: Iterable[tuple[str, Any]]) -> None:
        items = [(k, _cell(v, width=None)) for k, v in pairs if v is not None]
        width = max((len(k) for k, _ in items), default=0)
        for key, value in items:
            self.print(f"{(key + ':').ljust(width + 1)} {value}")

    def confirm(self, question: str) -> None:
        if getattr(self.args, "yes", False):
            return
        if not sys.stdin.isatty():
            raise CLIError(f"{question} Pass --yes to confirm when not running interactively.", EXIT_USAGE)
        self.err.write(f"{question} [y/N] ")
        self.err.flush()
        answer = sys.stdin.readline().strip().lower()
        if answer not in ("y", "yes"):
            raise CLIError("cancelled", EXIT_USAGE)


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.raw
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, IngestResult):
        return asdict(value)
    return value


def _cell(value: Any, width: int | None = 60) -> str:
    if value is None:
        text = "-"
    elif isinstance(value, bool):
        text = "yes" if value else "no"
    elif isinstance(value, float):
        text = f"{value:.4f}"
    elif isinstance(value, dict):
        text = " ".join(f"{k}={v}" for k, v in value.items()) or "-"
    elif isinstance(value, (list, tuple)):
        text = ", ".join(str(v) for v in value) or "-"
    else:
        text = str(value)
    text = " ".join(text.split()) if "\n" in text or "\t" in text else text
    if width is not None and len(text) > width:
        text = text[: width - 1] + "…"
    return text


def _collect[T](page: SyncPage[T], limit: int | None) -> tuple[list[T], bool]:
    """Items of ``page`` and the following pages, at most ``limit``; and whether more exist."""
    items: list[T] = []
    current: SyncPage[T] | None = page
    while current is not None:
        for item in current.data:
            if limit is not None and len(items) >= limit:
                return items, True
            items.append(item)
        current = current.next_page()
    return items, False


def _page_size(args: argparse.Namespace) -> int:
    return MAX_PAGE_SIZE if args.all else max(1, min(args.limit, MAX_PAGE_SIZE))


def _list(
    ctx: Context, page: SyncPage[Any], headers: Sequence[str], row: Callable[[Any], Sequence[Any]]
) -> None:
    items, more = _collect(page, None if ctx.args.all else ctx.args.limit)
    if ctx.json:
        ctx.emit_json(items)
        return
    ctx.table(headers, (row(item) for item in items))
    if more:
        ctx.note(f"(showing {len(items)}; use --limit N or --all for more)")


def _json_arg(text: str, what: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as exc:
        raise CLIError(f"{what} is not valid JSON: {exc}", EXIT_USAGE) from None


def _pairs(values: Sequence[str] | None, what: str, sep: str = "=") -> dict[str, str] | None:
    if not values:
        return None
    out: dict[str, str] = {}
    for value in values:
        key, found, rest = value.partition(sep)
        if not found or not key:
            raise CLIError(f"{what} must look like KEY{sep}VALUE, not {value!r}", EXIT_USAGE)
        out[key] = rest
    return out


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _flatten(values: Sequence[Sequence[str]] | None) -> list[str] | None:
    if not values:
        return None
    return [v for group in values for v in group]


def _read_text(value: str) -> str:
    return sys.stdin.read() if value == "-" else value


# ---------------------------------------------------------------------------- account


def cmd_login(ctx: Context) -> int:
    args = ctx.args
    if sys.stdin.isatty():
        key = getpass.getpass("BreadBowl API key: ").strip()
    else:
        key = sys.stdin.readline().strip()
    if not key:
        raise CLIError("no API key given", EXIT_USAGE)
    base_url = args.base_url or os.environ.get("BREADBOWL_BASE_URL") or DEFAULT_BASE_URL
    client = ctx.client(api_key=key, base_url=base_url)
    try:
        org = client.organization.get()
    except AuthenticationError as exc:
        raise CLIError(f"the API key was rejected ({exc.code}); nothing was saved", EXIT_AUTH) from None
    finally:
        client.close()
    path = save_credentials(key, base_url=args.base_url)
    if ctx.json:
        ctx.emit_json({"organization": org.raw, "credentials_path": str(path)})
    else:
        ctx.print(f"Logged in to {org.name} ({org.id}, plan {org.plan}).")
        ctx.note(f"Credentials saved to {path}.")
    if os.environ.get("BREADBOWL_API_KEY"):
        ctx.note("Note: BREADBOWL_API_KEY is set and takes precedence over the stored key.")
    return EXIT_OK


def cmd_logout(ctx: Context) -> int:
    path = credentials_path()
    removed = delete_credentials()
    if ctx.json:
        ctx.emit_json({"removed": removed, "credentials_path": str(path)})
    elif removed:
        ctx.print(f"Removed {path}.")
    else:
        ctx.print("Not logged in (no stored credentials).")
    return EXIT_OK


# ---------------------------------------------------------------------------- models


def cmd_models_list(ctx: Context) -> int:
    page = ctx.client().models.list(limit=_page_size(ctx.args))
    _list(
        ctx,
        page,
        ["id", "lifecycle", "default", "ready", "aliases", "slots", "profile"],
        lambda m: [
            m.id,
            m.lifecycle,
            m.default,
            m.ready,
            m.aliases,
            m.representation.dimensions.slots if m.representation else None,
            m.default_search_profile,
        ],
    )
    return EXIT_OK


def cmd_models_get(ctx: Context) -> int:
    model = ctx.client().models.get(ctx.args.model)
    if ctx.json:
        ctx.emit_json(model)
        return EXIT_OK
    rep = model.representation
    lim = model.limits
    ctx.fields(
        [
            ("id", model.id),
            ("name", model.name),
            ("revision", model.revision),
            ("aliases", model.aliases),
            ("lifecycle", model.lifecycle),
            ("deprecation", model.deprecation.message if model.deprecation else None),
            ("default", model.default),
            ("ready", model.ready),
            ("representation", rep.id if rep else None),
            ("slots", rep.dimensions.slots if rep else None),
            ("routing dim", rep.dimensions.routing_dim if rep else None),
            ("value dim", rep.dimensions.value_dim if rep else None),
            ("search profiles", [p.name for p in model.search_profiles]),
            ("default profile", model.default_search_profile),
            ("max inputs/encode", lim.max_inputs_per_encode if lim else None),
            ("max docs/batch", lim.max_documents_per_batch if lim else None),
            ("max batch bytes", lim.max_batch_request_bytes if lim else None),
        ]
    )
    return EXIT_OK


# ---------------------------------------------------------------------------- indexes


def _index_rows(i: Any) -> list[Any]:
    stats = i.stats
    return [
        i.id,
        i.name,
        i.model.id if i.model else None,
        i.model_status,
        stats.document_count if stats else None,
        stats.chunk_count if stats else None,
        stats.pending_items if stats else None,
    ]


def _show_index(ctx: Context, index: Any) -> None:
    if ctx.json:
        ctx.emit_json(index)
        return
    stats, chunking = index.stats, index.chunking
    ctx.fields(
        [
            ("id", index.id),
            ("name", index.name),
            ("description", index.description or None),
            ("labels", index.labels or None),
            ("model", f"{index.model.id} ({index.model_status})" if index.model else None),
            ("representation", index.representation.id if index.representation else None),
            ("search profile", index.search_profile.name if index.search_profile else None),
            (
                "chunking",
                f"{chunking.max_tokens} tokens, {chunking.overlap_tokens} overlap" if chunking else None,
            ),
            ("text retention", index.text_retention),
            ("metadata schema", index.metadata_schema or None),
            ("documents", stats.document_count if stats else None),
            ("chunks", stats.chunk_count if stats else None),
            ("pending items", stats.pending_items if stats else None),
            ("created", index.created_at),
        ]
    )


def cmd_indexes_list(ctx: Context) -> int:
    page = ctx.client().indexes.list(name=ctx.args.name, limit=_page_size(ctx.args))
    _list(ctx, page, ["id", "name", "model", "status", "docs", "chunks", "pending"], _index_rows)
    return EXIT_OK


def cmd_indexes_create(ctx: Context) -> int:
    a = ctx.args
    chunking = {
        k: v
        for k, v in {
            "max_tokens": a.chunk_max_tokens,
            "overlap_tokens": a.chunk_overlap_tokens,
            "minimum_chunk_tokens": a.chunk_min_tokens,
        }.items()
        if v is not None
    }
    schema = _pairs(a.metadata_field, "--metadata-field", sep=":")
    index = ctx.client().indexes.create(
        a.name,
        description=a.description,
        labels=_pairs(a.label, "--label"),
        model=a.model,
        search_profile=a.search_profile,
        chunking=chunking or None,
        metadata_schema=schema,
        text_retention=a.text_retention,
    )
    _show_index(ctx, index)
    return EXIT_OK


def cmd_indexes_get(ctx: Context) -> int:
    _show_index(ctx, ctx.client().indexes.get(ctx.args.index))
    return EXIT_OK


def cmd_indexes_delete(ctx: Context) -> int:
    ctx.confirm(f"Delete index {ctx.args.index!r} and all its documents?")
    result = ctx.client().indexes.delete(ctx.args.index)
    if ctx.json:
        ctx.emit_json(result)
    else:
        ctx.print(f"Deleted index {result.name} ({result.id}).")
    return EXIT_OK


# ---------------------------------------------------------------------------- ingest


class _Progress:
    def __init__(self, stream: TextIO, enabled: bool) -> None:
        self.stream = stream
        self.enabled = enabled
        self.tty = stream.isatty()
        self.last = 0.0

    def __call__(self, p: IngestProgress) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if not p.done and now - self.last < (0.2 if self.tty else 5.0):
            return
        self.last = now
        rate = p.documents_done / p.elapsed if p.elapsed > 0 else 0.0
        line = (
            f"{p.documents_read} read, {p.upserted} upserted, {p.unchanged} unchanged, "
            f"{p.failed} failed, {p.cancelled} cancelled | batches {p.batches_finished} done"
            f" + {p.batches_skipped} resumed, {p.in_flight} in flight | {rate:.0f} docs/s"
        )
        if self.tty:
            self.stream.write("\r\x1b[K" + line + ("\n" if p.done else ""))
        else:
            self.stream.write(line + "\n")
        self.stream.flush()


def _stdin_documents() -> Iterator[Any]:
    yield from iter_jsonl(sys.stdin)


def cmd_ingest(ctx: Context) -> int:
    a = ctx.args
    source: Any
    if a.file == "-":
        source = _stdin_documents()
        default_checkpoint = None
    else:
        path = Path(a.file)
        if not path.is_file():
            raise CLIError(f"{a.file}: no such file", EXIT_USAGE)
        source = path
        default_checkpoint = path.with_name(path.name + ".checkpoint")
    checkpoint: Path | None = None
    if a.checkpoint is not None or a.resume:
        if a.checkpoint:
            checkpoint = Path(a.checkpoint)
        elif default_checkpoint is None:
            raise CLIError("reading from stdin: pass --checkpoint PATH", EXIT_USAGE)
        else:
            checkpoint = default_checkpoint
        if a.resume and not checkpoint.exists():
            raise CLIError(f"--resume: {checkpoint} does not exist", EXIT_USAGE)
    if checkpoint is not None and checkpoint.exists() and not ctx.json:
        ctx.note(f"Resuming from {checkpoint}.")
    progress = _Progress(sys.stderr, enabled=not a.quiet)
    try:
        result = ctx.client().ingest(
            a.index,
            source,
            batch_size=a.batch_size,
            concurrency=a.concurrency,
            on_progress=progress,
            checkpoint=checkpoint,
            force=True if a.force else None,
        )
    except ValueError as exc:  # a checkpoint of another index, bad batch size, ...
        raise CLIError(str(exc), EXIT_USAGE) from None
    except IngestError as exc:
        _report_ingest(ctx, exc.result, checkpoint, stopped=str(exc))
        raise CLIError(str(exc), _exit_for(exc.__cause__) if exc.__cause__ else EXIT_ERROR) from None
    _report_ingest(ctx, result, checkpoint)
    return EXIT_OK if result.ok else EXIT_PARTIAL


def _report_ingest(
    ctx: Context, result: IngestResult, checkpoint: Path | None, stopped: str | None = None
) -> None:
    a = ctx.args
    if a.failures_out and result.failures:
        with open(a.failures_out, "w", encoding="utf-8") as fh:
            for failure in result.failures:
                fh.write(json.dumps(asdict(failure), ensure_ascii=False) + "\n")
    if ctx.json:
        payload = asdict(result)
        if stopped:
            payload["stopped"] = stopped
        ctx.emit_json(payload)
        return
    ctx.print(
        f"{result.documents} documents: {result.upserted} upserted, {result.unchanged} unchanged, "
        f"{result.failed} failed, {result.cancelled} cancelled ({result.input_tokens} input tokens, "
        f"{result.batches} batches, {result.batches_skipped} resumed, {result.elapsed:.1f} s)"
    )
    for failure in result.failures[:10]:
        where = f" (line {failure.position + 1})" if failure.position is not None and a.file != "-" else ""
        ctx.note(f"  failed {failure.doc_id or '?'}{where}: {failure.code}: {failure.message}")
    if len(result.failures) > 10:
        more = len(result.failures) - 10
        hint = (
            f"; all are in {a.failures_out}" if a.failures_out else "; use --failures-out FILE to save them"
        )
        ctx.note(f"  ... and {more} more{hint}")
    if stopped and checkpoint is not None:
        ctx.note(f"Run the same command again to resume from {checkpoint}.")


# ---------------------------------------------------------------------------- search


def cmd_search(ctx: Context) -> int:
    a = ctx.args
    filter_ = _json_arg(a.filter, "--filter") if a.filter else None
    include = _flatten(a.include)
    response = ctx.client().search(
        a.index,
        _read_text(a.query),
        top_k=a.top_k,
        candidate_k=a.candidate_k,
        filter=filter_,
        group_by=a.group_by,
        include=cast(Any, include),
        instruction=a.instruction,
    )
    if ctx.json:
        ctx.emit_json(response)
        return EXIT_OK
    if not response.results:
        ctx.note("No results.")
    for rank, r in enumerate(response.results, start=1):
        ctx.print(
            f"{rank:>2}. {r.doc_id}  chunk {r.chunk_index}  score {r.score:.4f}"
            f"  (routing {r.routing_score:.4f}, value {r.value_score:.4f})"
        )
        if r.metadata:
            ctx.print("    " + _cell(r.metadata, width=200))
        if r.text:
            ctx.print("    " + _cell(r.text, width=200))
    ctx.note(f"{response.usage.input_tokens} input tokens, {response.usage.latency_ms} ms")
    return EXIT_OK


# ---------------------------------------------------------------------------- documents


def cmd_docs_get(ctx: Context) -> int:
    a = ctx.args
    doc = ctx.client().indexes.documents.get(a.index, a.doc_id, include=_flatten(a.include))
    if ctx.json:
        ctx.emit_json(doc)
        return EXIT_OK
    ctx.fields(
        [
            ("doc_id", doc.doc_id),
            ("index", doc.index_id),
            ("metadata", doc.metadata or None),
            ("tokens", doc.token_count),
            ("chunks", doc.chunk_count),
            ("content hash", doc.content_hash),
            ("representation", doc.representation_id),
            ("updated", doc.updated_at),
        ]
    )
    if doc.text is not None:
        ctx.print()
        ctx.print(doc.text)
    for chunk in doc.chunks or []:
        span = f"[{chunk.char_start}, {chunk.char_end})" if chunk.char_start is not None else ""
        ctx.print(f"chunk {chunk.chunk_index}: {chunk.token_count} tokens {span}".rstrip())
    return EXIT_OK


def cmd_docs_list(ctx: Context) -> int:
    a = ctx.args
    page = ctx.client().indexes.documents.list(a.index, doc_id_prefix=a.prefix, limit=_page_size(a))
    _list(
        ctx,
        page,
        ["doc_id", "tokens", "chunks", "updated", "metadata"],
        lambda d: [d.doc_id, d.token_count, d.chunk_count, d.updated_at, d.metadata],
    )
    return EXIT_OK


def cmd_docs_delete(ctx: Context) -> int:
    a = ctx.args
    docs = ctx.client().indexes.documents
    if a.filter and a.doc_ids:
        raise CLIError("pass document ids or --filter, not both", EXIT_USAGE)
    if not a.filter and not a.doc_ids:
        raise CLIError("pass document ids or --filter", EXIT_USAGE)
    if len(a.doc_ids) == 1 and not a.filter:
        result = docs.delete(a.index, a.doc_ids[0])
        if ctx.json:
            ctx.emit_json(result)
        elif result.deleted:
            ctx.print(f"Deleted {result.doc_id} ({result.chunk_count} chunks).")
        else:
            ctx.print(f"{result.doc_id} was not found; nothing deleted.")
        return EXIT_OK
    filter_ = _json_arg(a.filter, "--filter") if a.filter else None
    if filter_ is not None:
        ctx.confirm(f"Delete every document of {a.index!r} matching {a.filter}?")
    op = docs.delete_many(a.index, doc_ids=a.doc_ids or None, filter=filter_)
    return _finish_operation(ctx, op, wait=not a.no_wait, timeout=a.timeout_wait)


# ---------------------------------------------------------------------------- operations


def _show_operation(ctx: Context, op: Operation) -> None:
    c = op.counts
    ctx.fields(
        [
            ("id", op.id),
            ("type", op.type),
            ("status", op.status + (" (cancel requested)" if op.cancel_requested and not op.done else "")),
            ("index", op.index_id),
            (
                "items",
                f"{c.total} total, {c.pending} pending, {c.upserted} upserted, {c.unchanged} unchanged, "
                f"{c.deleted} deleted, {c.not_found} not found, {c.failed} failed, {c.cancelled} cancelled",
            ),
            ("input tokens", op.usage.input_tokens if op.usage else None),
            ("error", f"{op.error.code}: {op.error.message}" if op.error else None),
            ("created", op.created_at),
            ("finished", op.finished_at),
        ]
    )


def _operation_exit(op: Operation) -> int:
    if op.status == "failed":
        return EXIT_ERROR
    if op.counts.failed or op.counts.cancelled or op.status == "cancelled":
        return EXIT_PARTIAL
    return EXIT_OK


def _finish_operation(ctx: Context, op: Operation, *, wait: bool, timeout: float | None) -> int:
    if wait and not op.done:
        op = op.wait(timeout=timeout)
    failed = op.failed_items() if op.done and op.counts.failed else []
    if ctx.json:
        payload = dict(op.raw)
        if failed and "items" not in payload:
            payload["failed_items"] = [i.raw for i in failed]
        ctx.emit_json(payload)
    else:
        _show_operation(ctx, op)
        for item in failed[:20]:
            err = item.error
            ctx.note(f"  failed {item.doc_id}: {err.code + ': ' + err.message if err else 'failed'}")
        if len(failed) > 20:
            ctx.note(f"  ... and {len(failed) - 20} more (breadbowl ops get {op.id} --items --status failed)")
    return _operation_exit(op) if op.done else EXIT_OK


def cmd_ops_list(ctx: Context) -> int:
    a = ctx.args
    page = ctx.client().operations.list(index=a.index, status=a.status, limit=_page_size(a))
    _list(
        ctx,
        page,
        ["id", "type", "status", "index", "total", "pending", "failed", "created"],
        lambda o: [
            o.id,
            o.type,
            o.status,
            o.index_id,
            o.counts.total,
            o.counts.pending,
            o.counts.failed,
            o.created_at,
        ],
    )
    return EXIT_OK


def cmd_ops_get(ctx: Context) -> int:
    a = ctx.args
    client = ctx.client()
    op = client.operations.get(a.operation_id)
    if not a.items:
        if ctx.json:
            ctx.emit_json(op)
        else:
            _show_operation(ctx, op)
        return EXIT_OK
    page = client.operations.list_items(op.id, status=a.status, limit=_page_size(a))
    if not ctx.json:
        _show_operation(ctx, op)
        ctx.print()
    _list(
        ctx,
        page,
        ["position", "doc_id", "status", "attempts", "error"],
        lambda i: [
            i.position,
            i.doc_id,
            i.status,
            i.attempts,
            f"{i.error.code}: {i.error.message}" if i.error else None,
        ],
    )
    return EXIT_OK


def cmd_ops_wait(ctx: Context) -> int:
    a = ctx.args
    op = ctx.client().operations.wait(a.operation_id, timeout=a.timeout_wait, poll_interval=a.poll_interval)
    return _finish_operation(ctx, op, wait=False, timeout=None)


def cmd_ops_cancel(ctx: Context) -> int:
    op = ctx.client().operations.cancel(ctx.args.operation_id)
    if ctx.json:
        ctx.emit_json(op)
    else:
        _show_operation(ctx, op)
    return EXIT_OK


# ---------------------------------------------------------------------------- api keys


def _show_key(ctx: Context, key: Any) -> None:
    if ctx.json:
        ctx.emit_json(key)
        return
    ctx.fields(
        [
            ("id", key.id),
            ("name", key.name),
            ("prefix", key.prefix),
            ("scopes", key.scopes),
            ("status", key.status),
            ("expires", key.expires_at),
            ("revokes at", key.revokes_at),
            ("revoked", key.revoked_at),
            ("last used", key.last_used_at),
            ("created", key.created_at),
        ]
    )
    if isinstance(key, CreatedApiKey):
        ctx.note("")
        ctx.note("Secret (shown only now; store it somewhere safe):")
        ctx.print(key.secret)


def cmd_keys_list(ctx: Context) -> int:
    a = ctx.args
    page = ctx.client().api_keys.list(status=a.status, limit=_page_size(a))
    _list(
        ctx,
        page,
        ["id", "name", "prefix", "status", "scopes", "last used", "expires"],
        lambda k: [k.id, k.name, k.prefix, k.status, k.scopes, k.last_used_at, k.expires_at],
    )
    return EXIT_OK


def cmd_keys_get(ctx: Context) -> int:
    _show_key(ctx, ctx.client().api_keys.get(ctx.args.key_id))
    return EXIT_OK


def cmd_keys_create(ctx: Context) -> int:
    a = ctx.args
    rate_limits = {
        k: v
        for k, v in {"requests_per_minute": a.rpm, "max_concurrent_requests": a.max_concurrent}.items()
        if v is not None
    }
    key = ctx.client().api_keys.create(
        a.name, scopes=cast(Any, _flatten(a.scope)), expires_at=a.expires_at, rate_limits=rate_limits or None
    )
    _show_key(ctx, key)
    return EXIT_OK


def cmd_keys_revoke(ctx: Context) -> int:
    ctx.confirm(f"Revoke API key {ctx.args.key_id}? Requests with it fail at once.")
    _show_key(ctx, ctx.client().api_keys.revoke(ctx.args.key_id))
    return EXIT_OK


def cmd_keys_rotate(ctx: Context) -> int:
    key = ctx.client().api_keys.rotate(ctx.args.key_id, grace_period_seconds=ctx.args.grace_period)
    _show_key(ctx, key)
    return EXIT_OK


# ---------------------------------------------------------------------------- usage and tokenize


def cmd_usage(ctx: Context) -> int:
    a = ctx.args
    client = ctx.client()
    if not a.daily:
        if a.start or a.end or a.group_by:
            raise CLIError("--start, --end and --group-by need --daily", EXIT_USAGE)
        summary = client.usage.summary()
        if ctx.json:
            ctx.emit_json(summary)
            return EXIT_OK
        m, s = summary.meters, summary.storage
        ctx.fields(
            [
                ("period", f"{summary.period.start} to {summary.period.end}"),
                ("input tokens", m.input_tokens),
                ("remaining tokens", summary.remaining.input_tokens if summary.remaining else None),
                ("encode requests", m.encode_requests),
                ("rerank requests", m.rerank_requests),
                ("searches", m.searches),
                ("documents upserted", m.documents_upserted),
                ("chunks upserted", m.chunks_upserted),
                ("indexes", s.indexes),
                ("stored documents", s.documents),
                ("stored chunks", s.chunks),
            ]
        )
        return EXIT_OK
    today = dt.datetime.now(dt.UTC).date()
    end = a.end or today.isoformat()
    start = a.start or (dt.date.fromisoformat(end) - dt.timedelta(days=29)).isoformat()
    daily = client.usage.daily(start, end, group_by=a.group_by)
    if ctx.json:
        ctx.emit_json(daily)
        return EXIT_OK
    grouped = daily.group_by not in (None, "none")
    headers = [
        "date",
        *([daily.group_by] if grouped else []),
        "input tokens",
        "encodes",
        "reranks",
        "searches",
    ]
    rows = []
    for row in daily.data:
        group = row.group
        label = None
        if grouped and group is not None:
            label = group.model or group.operation or group.index_id
        m = row.meters
        rows.append(
            [
                row.date,
                *([label] if grouped else []),
                m.input_tokens,
                m.encode_requests,
                m.rerank_requests,
                m.searches,
            ]
        )
    ctx.table(headers, rows)
    return EXIT_OK


def cmd_tokenize(ctx: Context) -> int:
    a = ctx.args
    texts = [_read_text(t) for t in a.text]
    response = ctx.client().tokenize(
        texts if len(texts) > 1 else texts[0],
        input_type=a.input_type,
        model=a.model,
        instruction=a.instruction,
        include_tokens=a.tokens or None,
    )
    if ctx.json:
        ctx.emit_json(response)
        return EXIT_OK
    for item in response.data:
        cut = f" (truncated from {item.untruncated_token_count})" if item.truncated else ""
        ctx.print(f"[{item.index}] {item.token_count} tokens{cut}")
        for token in item.tokens or []:
            ctx.print(f"    {token.id:>7}  {token.segment:<8}  {token.text!r}")
    return EXIT_OK


# ---------------------------------------------------------------------------- parser


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from None
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _non_negative_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
    if not number >= 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def _date(value: str) -> str:
    try:
        dt.date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a date (YYYY-MM-DD)") from None
    return value


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print JSON")

    parser = _Parser(
        prog="breadbowl",
        description="Command-line client for the BreadBowl Embed API.",
        epilog=EXIT_CODES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"breadbowl {__version__}")
    parser.add_argument("--json", action="store_true", default=False, help="print JSON instead of text")
    parser.add_argument(
        "--base-url", default=None, help="API base URL (default: $BREADBOWL_BASE_URL or stored)"
    )
    parser.add_argument(
        "--timeout", type=_non_negative_float, default=None, help="request timeout in seconds"
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", parser_class=_Parser)

    def command(
        group: Any, name: str, handler: Callable[[Context], int], help: str, **kw: Any
    ) -> argparse.ArgumentParser:
        p: argparse.ArgumentParser = group.add_parser(
            name, help=help, description=help, parents=[common], **kw
        )
        p.set_defaults(handler=handler)
        return p

    def listing(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--limit", type=_positive_int, default=DEFAULT_LIST_LIMIT, help="items to show (default 20)"
        )
        p.add_argument("--all", action="store_true", help="show every item")

    def group(name: str, help: str) -> Any:
        p = sub.add_parser(name, help=help, description=help)
        p.set_defaults(handler=None, group_parser=p)
        return p.add_subparsers(dest="subcommand", metavar="SUBCOMMAND", parser_class=_Parser)

    # account
    p = command(sub, "login", cmd_login, "store an API key (prompted, or read from stdin) after checking it")
    p = command(sub, "logout", cmd_logout, "remove the stored API key")

    # models
    g = group("models", "list and inspect models")
    listing(command(g, "list", cmd_models_list, "list models"))
    p = command(g, "get", cmd_models_get, "show a model (id or alias)")
    p.add_argument("model")

    # indexes
    g = group("indexes", "create, list, inspect and delete indexes")
    p = command(g, "list", cmd_indexes_list, "list indexes")
    p.add_argument("--name", help="only the index with this name")
    listing(p)
    p = command(g, "create", cmd_indexes_create, "create an index")
    p.add_argument("name")
    p.add_argument("--model", help="model id or alias (default: the deployment's default model)")
    p.add_argument("--search-profile")
    p.add_argument("--description")
    p.add_argument("--label", action="append", metavar="KEY=VALUE", help="a label (repeatable)")
    p.add_argument(
        "--metadata-field",
        action="append",
        metavar="NAME:TYPE",
        help="declare a metadata field type: string, number or boolean (repeatable)",
    )
    p.add_argument("--text-retention", choices=["none", "store"], help="store document text (default: none)")
    p.add_argument("--chunk-max-tokens", type=_positive_int)
    p.add_argument("--chunk-overlap-tokens", type=int)
    p.add_argument("--chunk-min-tokens", type=_positive_int)
    p = command(g, "get", cmd_indexes_get, "show an index (id or name)")
    p.add_argument("index")
    p = command(g, "delete", cmd_indexes_delete, "delete an index and its documents")
    p.add_argument("index")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")

    # ingest
    p = command(
        sub,
        "ingest",
        cmd_ingest,
        "upsert the documents of a JSONL file (one {doc_id, text, metadata} object per line)",
    )
    p.add_argument("index", help="index id or name")
    p.add_argument("file", help="JSONL file (.jsonl or .jsonl.gz), or - for stdin")
    p.add_argument(
        "--batch-size", type=_positive_int, help="documents per batch (default: the model's limit)"
    )
    p.add_argument("--concurrency", type=_positive_int, default=4, help="batches in flight (default 4)")
    p.add_argument(
        "--checkpoint",
        nargs="?",
        const="",
        metavar="PATH",
        help="record finished batches in PATH (default FILE.checkpoint); running again resumes",
    )
    p.add_argument("--resume", action="store_true", help="resume from FILE.checkpoint (must exist)")
    p.add_argument("--force", action="store_true", help="re-encode documents even when unchanged")
    p.add_argument("--failures-out", metavar="PATH", help="write every failed document to PATH (JSONL)")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr")

    # search
    p = command(sub, "search", cmd_search, "search an index")
    p.add_argument("index", help="index id or name")
    p.add_argument("query", help="query text, or - for stdin")
    p.add_argument("-k", "--top-k", type=_positive_int, help="results to return")
    p.add_argument("--candidate-k", type=_positive_int)
    p.add_argument(
        "--filter",
        metavar="JSON",
        help='metadata filter, e.g. \'{"field": "year", "op": "gte", "value": 2025}\'',
    )
    p.add_argument("--group-by", choices=["chunk", "document"])
    p.add_argument(
        "--include",
        type=_csv,
        action="append",
        metavar="FIELDS",
        help="comma-separated: metadata, text, explanation, vectors, attention",
    )
    p.add_argument("--instruction")

    # documents
    g = group("docs", "inspect and delete documents")
    p = command(g, "get", cmd_docs_get, "show a document")
    p.add_argument("index")
    p.add_argument("doc_id")
    p.add_argument("--include", type=_csv, action="append", metavar="FIELDS", help="chunks, text, vectors")
    p = command(g, "list", cmd_docs_list, "list documents by doc_id")
    p.add_argument("index")
    p.add_argument("--prefix", help="only doc_ids starting with this")
    listing(p)
    p = command(g, "delete", cmd_docs_delete, "delete documents by id or by metadata filter")
    p.add_argument("index")
    p.add_argument("doc_ids", nargs="*", metavar="DOC_ID")
    p.add_argument("--filter", metavar="JSON", help="delete every document matching this metadata filter")
    p.add_argument("--no-wait", action="store_true", help="print the operation without waiting for it")
    p.add_argument("--wait-timeout", dest="timeout_wait", type=_non_negative_float, metavar="SECONDS")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")

    # operations
    g = group("ops", "follow, wait for and cancel operations")
    p = command(g, "list", cmd_ops_list, "list operations, newest first")
    p.add_argument("--index")
    p.add_argument("--status", choices=["queued", "running", "completed", "failed", "cancelled"])
    listing(p)
    p = command(g, "get", cmd_ops_get, "show an operation")
    p.add_argument("operation_id")
    p.add_argument("--items", action="store_true", help="list its items")
    p.add_argument(
        "--status",
        choices=[
            "pending",
            "running",
            "upserted",
            "unchanged",
            "deleted",
            "not_found",
            "failed",
            "cancelled",
        ],
        help="with --items: only items in this status",
    )
    listing(p)
    p = command(g, "wait", cmd_ops_wait, "wait until an operation finishes")
    p.add_argument("operation_id")
    p.add_argument("--wait-timeout", dest="timeout_wait", type=_non_negative_float, metavar="SECONDS")
    p.add_argument("--poll-interval", type=_non_negative_float, metavar="SECONDS")
    p = command(g, "cancel", cmd_ops_cancel, "cancel an operation's pending items")
    p.add_argument("operation_id")

    # api keys
    g = group("keys", "manage API keys (scope keys:manage)")
    p = command(g, "list", cmd_keys_list, "list API keys")
    p.add_argument("--status", choices=["active", "revoked", "expired"])
    listing(p)
    p = command(g, "get", cmd_keys_get, "show an API key")
    p.add_argument("key_id")
    p = command(g, "create", cmd_keys_create, "create an API key (its secret is printed once)")
    p.add_argument("name")
    p.add_argument(
        "--scope",
        type=_csv,
        action="append",
        metavar="SCOPES",
        help="encode, rerank, indexes:read, indexes:write, keys:manage (default: this key's scopes)",
    )
    p.add_argument("--expires-at", metavar="TIMESTAMP", help="RFC 3339 time, e.g. 2027-01-01T00:00:00Z")
    p.add_argument("--rpm", type=_positive_int, help="requests per minute for this key")
    p.add_argument("--max-concurrent", type=_positive_int, help="concurrent requests for this key")
    p = command(g, "revoke", cmd_keys_revoke, "revoke an API key now")
    p.add_argument("key_id")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    p = command(g, "rotate", cmd_keys_rotate, "replace an API key (the new secret is printed once)")
    p.add_argument("key_id")
    p.add_argument("--grace-period", type=int, metavar="SECONDS", help="keep the old key working this long")

    # usage, tokenize
    p = command(sub, "usage", cmd_usage, "show usage for the billing period, or per day")
    p.add_argument("--daily", action="store_true", help="usage per UTC day (default: the last 30 days)")
    p.add_argument("--start", type=_date, metavar="YYYY-MM-DD")
    p.add_argument("--end", type=_date, metavar="YYYY-MM-DD")
    p.add_argument("--group-by", choices=["none", "model", "operation", "index"])
    p = command(sub, "tokenize", cmd_tokenize, "count tokens as the model sees them")
    p.add_argument("text", nargs="+", help="texts, or - for stdin")
    p.add_argument("--input-type", choices=["query", "document"], default="document")
    p.add_argument("--model")
    p.add_argument("--instruction")
    p.add_argument("--tokens", action="store_true", help="list the tokens")
    return parser


# ---------------------------------------------------------------------------- entry point


def _exit_for(exc: BaseException) -> int:
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return EXIT_AUTH
    if isinstance(exc, NotFoundError):
        return EXIT_NOT_FOUND
    if isinstance(exc, (APITimeoutError, OperationTimeoutError)):
        return EXIT_TIMEOUT
    if isinstance(exc, APIConnectionError):
        return EXIT_CONNECTION
    return EXIT_ERROR


def _describe(exc: BaseException) -> str:
    if isinstance(exc, APIStatusError):
        text = f"{exc.status_code} {exc.code}: {exc.message}"
        for issue in exc.issues[:5]:
            path = ".".join(str(p) for p in issue.get("path", [])) if isinstance(issue, dict) else ""
            message = issue.get("message") if isinstance(issue, dict) else issue
            text += f"\n  {path or '(request)'}: {message}"
        if exc.retry_after is not None:
            text += f"\n  retry after {exc.retry_after:g} s"
        if exc.request_id:
            text += f"\n  request id: {exc.request_id}"
        return text
    return str(exc)


def main(argv: Sequence[str] | None = None, *, http_client: httpx.Client | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        target = getattr(args, "group_parser", parser)
        target.print_help(sys.stderr)
        return EXIT_USAGE
    ctx = Context(args, http_client)
    try:
        return int(handler(ctx))
    except CLIError as exc:
        print(f"breadbowl: {exc.message}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        print("\nbreadbowl: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        # The reader went away (`breadbowl docs list ... | head`); exit quietly.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return EXIT_OK
    except (APIStatusError, APIConnectionError, OperationTimeoutError) as exc:
        print(f"breadbowl: {_describe(exc)}", file=sys.stderr)
        return _exit_for(exc)
    except (ValueError, TypeError) as exc:
        print(f"breadbowl: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except BreadBowlError as exc:
        print(f"breadbowl: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        ctx.close()

