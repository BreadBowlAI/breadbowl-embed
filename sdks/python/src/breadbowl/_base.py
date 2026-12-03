"""Transport-independent request building, retry policy and error mapping (shared by the sync
and async clients)."""

from __future__ import annotations

import json
import os
import random
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypedDict
from urllib.parse import quote

import httpx

from ._config import load_credentials
from ._errors import (
    APIConnectionError,
    APIResponseError,
    APIStatusError,
    APITimeoutError,
    BreadBowlError,
    error_class_for,
)
from ._generated import DEFAULT_BASE_URL, OPERATIONS, Endpoint
from ._models import BaseModel, Index, Model, Representation, ResponseMeta
from ._utils import REQUEST_ID, parse_retry_after
from ._version import __version__

__all__ = ["BaseClient", "Call", "RequestOptions", "ModelDeprecationWarning"]

USER_AGENT = f"breadbowl-python/{__version__}"
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_RETRY_WAIT = 60.0
INITIAL_BACKOFF = 0.5
MAX_BACKOFF = 8.0
# Extra read time on top of ``Prefer: wait=N`` (and putDocument's default 30 s wait).
WAIT_MARGIN = 15.0
PUT_DOCUMENT_DEFAULT_WAIT = 30.0
MAX_PREFER_WAIT = 60


class ModelDeprecationWarning(UserWarning):
    """A response concerned a deprecated model (``Deprecation``/``Sunset`` headers)."""


class RequestOptions(TypedDict, total=False):
    """Per-call options accepted by every method as keyword arguments.

    * ``timeout``: seconds (or an ``httpx.Timeout``) for this call instead of the client's.
    * ``max_retries``: retries for this call instead of the client's.
    * ``extra_headers``: more headers (``traceparent``, ...).
    * ``request_id``: sent as ``x-request-id`` (1–128 characters of ``A-Za-z0-9._:-``) and echoed
      by the server; quote it when reporting a problem.
    """

    timeout: float | httpx.Timeout | None
    max_retries: int
    extra_headers: Mapping[str, str]
    request_id: str


@dataclass
class Call[T]:
    """One API call: which operation, its parameters and how to parse a 2xx body."""

    operation_id: str
    parse: Callable[[Any, ResponseMeta], T]
    path_params: dict[str, str] = field(default_factory=dict)
    query: dict[str, Any] | None = None
    body: Any = None
    idempotency_key: str | None = None
    prefer_wait: int | None = None
    # Non-2xx statuses whose body is parsed as a result instead of raised (readyz's 503).
    accept_statuses: tuple[int, ...] = ()
    # Minimum read timeout this call needs (long polls).
    min_read_timeout: float | None = None
    options: RequestOptions = field(default_factory=lambda: RequestOptions())

    @property
    def endpoint(self) -> Endpoint:
        return OPERATIONS[self.operation_id]


@dataclass
class Prepared:
    method: str
    url: str
    headers: dict[str, str]
    content: bytes | None
    timeout: float | httpx.Timeout | None
    max_retries: int
    idempotency_key: str | None
    retryable: bool


def prefer_wait(wait: float | None) -> int | None:
    """``wait`` seconds as the integer N of ``Prefer: wait=N`` (0–60)."""
    if wait is None:
        return None
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait != wait:
        raise TypeError(f"wait must be a number of seconds, got {wait!r}")
    if wait < 0 or wait > MAX_PREFER_WAIT:
        raise ValueError(
            f"wait must be between 0 and {MAX_PREFER_WAIT} seconds (the server's limit), got {wait}; "
            "call .wait(timeout=...) on the returned operation to wait longer"
        )
    whole = int(wait)
    return whole if whole == wait else whole + 1


def _raise_timeout(base: float | httpx.Timeout | None, minimum: float | None) -> float | httpx.Timeout | None:
    if minimum is None or base is None:
        return base
    if isinstance(base, httpx.Timeout):
        if base.read is None or base.read >= minimum:
            return base
        return httpx.Timeout(connect=base.connect, read=minimum, write=base.write, pool=base.pool)
    return max(float(base), minimum)


class BaseClient:
    _is_async = False

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str | None,
        timeout: float | httpx.Timeout | None,
        max_retries: int,
        max_retry_wait: float,
        default_headers: Mapping[str, str] | None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("BREADBOWL_API_KEY")
        url = base_url or os.environ.get("BREADBOWL_BASE_URL")
        if not key:
            # Stored credentials (`breadbowl login`) are used as a pair: their base URL applies
            # only with their key, so a key from the environment never goes to a stored URL.
            stored = load_credentials()
            if stored is not None and stored.api_key:
                key = stored.api_key
                url = url or stored.base_url
        if not key:
            raise BreadBowlError(
                "No API key. Pass api_key=..., set BREADBOWL_API_KEY or run `breadbowl login`."
            )
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.api_key = key
        self.base_url = (url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout: float | httpx.Timeout | None = DEFAULT_TIMEOUT if timeout is None else timeout
        self.max_retries = max_retries
        self.max_retry_wait = max_retry_wait
        self.default_headers: dict[str, str] = dict(default_headers or {})
        # Representations by representation id and models by id and alias, learnt from responses.
        self._representations: dict[str, Representation] = {}
        self._models: dict[str, Model] = {}
        self._deprecations_seen: set[str] = set()

    # ------------------------------------------------------------------ request building
    def _url(self, endpoint: Endpoint, path_params: Mapping[str, str]) -> str:
        path = endpoint.path
        for name, value in path_params.items():
            # One path segment each: "/" in a doc_id is sent as %2F.
            path = path.replace("{" + name + "}", quote(value, safe=""))
        return self.base_url + path

    @staticmethod
    def new_idempotency_key() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def _content(body: Any) -> bytes | None:
        if body is None:
            return None
        # allow_nan=False: metadata numbers must be finite; fail here rather than with a 422.
        return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def _prepare(self, call: Call[Any]) -> Prepared:
        endpoint = call.endpoint
        options = call.options
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT, **self.default_headers}
        if endpoint.authenticated:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if call.body is not None:
            headers["Content-Type"] = "application/json"
        key = call.idempotency_key
        if endpoint.idempotency_key:
            key = key or self.new_idempotency_key()  # one key for every attempt of this call
            headers["Idempotency-Key"] = key
        elif key is not None:
            raise ValueError(f"{call.operation_id} does not take an Idempotency-Key")
        min_read = call.min_read_timeout
        if call.prefer_wait is not None:
            if not endpoint.prefer:
                raise ValueError(f"{call.operation_id} does not take Prefer: wait")
            headers["Prefer"] = f"wait={call.prefer_wait}"
            min_read = max(min_read or 0.0, call.prefer_wait + WAIT_MARGIN)
        request_id = options.get("request_id")
        if request_id is not None:
            if not isinstance(request_id, str) or not REQUEST_ID.match(request_id):
                raise ValueError("request_id must be 1-128 characters of A-Za-z0-9._:-")
            headers["x-request-id"] = request_id
        headers.update(options.get("extra_headers") or {})
        timeout = options.get("timeout", self.timeout)
        max_retries = options.get("max_retries", self.max_retries)
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        return Prepared(
            method=endpoint.method,
            url=self._url(endpoint, call.path_params),
            headers=headers,
            content=self._content(call.body),
            timeout=_raise_timeout(timeout, min_read),
            max_retries=max_retries,
            idempotency_key=key,
            # Health probes report the current state; everything else follows the contract.
            retryable=endpoint.authenticated,
        )

    # ------------------------------------------------------------------ responses
    @staticmethod
    def _meta(response: httpx.Response, prepared: Prepared) -> ResponseMeta:
        return ResponseMeta(
            request_id=response.headers.get("x-request-id"),
            status_code=response.status_code,
            headers={k.lower(): v for k, v in response.headers.items()},
            idempotency_key=prepared.idempotency_key,
        )

    def _parse_success[T](self, response: httpx.Response, call: Call[T], prepared: Prepared) -> T:
        meta = self._meta(response, prepared)
        try:
            data = response.json()
        except ValueError as exc:
            raise APIResponseError(
                f"expected a JSON body from {call.operation_id}, got {response.text[:200]!r}",
                status_code=response.status_code,
                request_id=meta.request_id,
                body=response.text,
            ) from exc
        if not isinstance(data, dict):
            raise APIResponseError(
                f"expected a JSON object from {call.operation_id}",
                status_code=response.status_code,
                request_id=meta.request_id,
                body=data,
            )
        self._warn_deprecation(meta, call)
        result = call.parse(data, meta)
        self._adopt(result)
        return result

    def _warn_deprecation(self, meta: ResponseMeta, call: Call[Any]) -> None:
        if meta.deprecation is None:
            return
        subject = call.path_params.get("model") or call.operation_id
        if isinstance(call.body, dict) and isinstance(call.body.get("model"), str):
            subject = call.body["model"]
        if subject in self._deprecations_seen:
            return
        self._deprecations_seen.add(subject)
        sunset = f"; it retires {meta.sunset}" if meta.sunset else ""
        warnings.warn(
            f"the model used by {call.operation_id} ({subject}) is deprecated{sunset}. "
            "See models.get(...).deprecation for its replacement.",
            ModelDeprecationWarning,
            stacklevel=4,
        )

    def _adopt(self, result: Any) -> None:
        """Bind models to this client and remember representations and models."""
        items = getattr(result, "data", None)
        for obj in [result, *(items if isinstance(items, list) else [])]:
            if isinstance(obj, BaseModel):
                obj._bind(self)
            if isinstance(obj, Model):
                self._models[obj.id] = obj
                for alias in obj.aliases or []:
                    self._models[alias] = obj
                self._remember(obj.representation)
            elif isinstance(obj, Index):
                self._remember(obj.representation)

    def _remember(self, representation: Representation | None) -> None:
        if isinstance(representation, Representation) and isinstance(representation.id, str):
            self._representations[representation.id] = representation

    @staticmethod
    def _make_error(response: httpx.Response) -> APIStatusError:
        request_id = response.headers.get("x-request-id")
        body: Any
        try:
            body = response.json()
        except ValueError:
            body = response.text
        code: str | None = None
        message = response.reason_phrase or f"HTTP {response.status_code}"
        details: dict[str, Any] | None = None
        issues = None
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            err = body["error"]
            code = err.get("code") if isinstance(err.get("code"), str) else None
            message = str(err.get("message") or message)
            details = err.get("details") if isinstance(err.get("details"), dict) else None
            issues = err.get("issues") if isinstance(err.get("issues"), list) else None
        elif isinstance(body, str) and body.strip():
            message = body.strip()[:500]
        cls = error_class_for(response.status_code, code)
        return cls(
            message,
            status_code=response.status_code,
            code=code,
            request_id=request_id,
            details=details,
            issues=issues,
            retry_after=parse_retry_after(response.headers.get("retry-after")),
            headers={k.lower(): v for k, v in response.headers.items()},
            body=body,
        )

    # ------------------------------------------------------------------ retries
    @staticmethod
    def _backoff(attempt: int) -> float:
        base: float = min(MAX_BACKOFF, INITIAL_BACKOFF * (2.0**attempt))
        return base * (0.5 + random.random() / 2)

    def _retry_delay(
        self,
        prepared: Prepared,
        attempt: int,
        *,
        error: APIStatusError | None = None,
        exc: Exception | None = None,
    ) -> float | None:
        """Seconds to wait before the next attempt, or ``None`` to give up.

        Retried, as the contract says: 429 except ``usage_limit_exceeded``, 409
        ``idempotency_request_in_progress``, 500/502/503/504, timeouts and connection failures.
        ``Retry-After`` is honoured; one longer than ``max_retry_wait`` is raised instead."""
        if not prepared.retryable or attempt >= prepared.max_retries:
            return None
        if exc is not None:
            return self._backoff(attempt)
        assert error is not None
        status, code, retry_after = error.status_code, error.code, error.retry_after
        if status == 429:
            retryable = code != "usage_limit_exceeded"
        elif status == 409:
            retryable = code == "idempotency_request_in_progress"
        else:
            retryable = status in (500, 502, 503, 504)
        if not retryable:
            return None
        if retry_after is not None:
            return retry_after if retry_after <= self.max_retry_wait else None
        return self._backoff(attempt)

    @staticmethod
    def _connection_error(exc: Exception, request: httpx.Request | None) -> APIConnectionError:
        if isinstance(exc, httpx.TimeoutException):
            return APITimeoutError(f"request timed out: {exc}", request=request)
        return APIConnectionError(f"connection failed: {exc}", request=request)
