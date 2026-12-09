"""Typed exceptions mapped from the contract's ``{"error": {code, message, issues?, details?}}``
envelope.

There is one class per HTTP status (``NotFoundError``, ``RateLimitError``, ...) and one per known
error code, subclassing its status class (``QueueFullError(RateLimitError)``). An unknown code,
or a known code arriving with an unexpected status, maps to the status class, as the contract
requires. Typed properties expose each code's ``details`` (``x-error-details``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from ._generated import ERROR_DETAILS

__all__ = [
    "BreadBowlError",
    "TensorDecodeError",
    "APIConnectionError",
    "APITimeoutError",
    "APIResponseError",
    "APIStatusError",
    "BadRequestError",
    "AuthenticationError",
    "ApiKeyExpiredError",
    "PaymentRequiredError",
    "InsufficientCreditError",
    "PermissionDeniedError",
    "OrganizationSuspendedError",
    "InsufficientScopeError",
    "NotFoundError",
    "ConflictError",
    "IndexNameConflictError",
    "ModelUnavailableError",
    "OperationFinishedError",
    "ApiKeyRevokedError",
    "IdempotencyRequestInProgressError",
    "GoneError",
    "ModelRetiredError",
    "PayloadTooLargeError",
    "UnsupportedMediaTypeError",
    "UnprocessableEntityError",
    "RequestValidationError",
    "InvalidCursorError",
    "UnsupportedModelError",
    "ModelDeprecatedError",
    "UnsupportedByModelError",
    "UnsupportedSearchProfileError",
    "UnsupportedFilterError",
    "AttentionLimitExceededError",
    "RepresentationMismatchError",
    "InvalidVectorsError",
    "QuotaExceededError",
    "ScopeNotGrantableError",
    "IdempotencyKeyReusedError",
    "RateLimitError",
    "RateLimitExceededError",
    "ConcurrencyLimitExceededError",
    "QueueFullError",
    "UsageLimitExceededError",
    "InternalServerError",
    "ServiceUnavailableError",
    "OperationError",
    "OperationTimeoutError",
    "OperationFailedError",
    "error_class_for",
]


class BreadBowlError(Exception):
    """Base class of every exception the SDK raises."""


class TensorDecodeError(BreadBowlError, ValueError):
    """A tensor's data does not match its ``dtype``/``shape``/``encoding``."""


class APIConnectionError(BreadBowlError):
    """The request never produced an HTTP response (DNS, TCP, TLS, connection reset)."""

    def __init__(self, message: str, *, request: httpx.Request | None = None) -> None:
        super().__init__(message)
        self.request = request


class APITimeoutError(APIConnectionError):
    """The request timed out."""


class APIResponseError(BreadBowlError):
    """A 2xx response whose body is not the JSON the contract promises."""

    def __init__(self, message: str, *, status_code: int, request_id: str | None, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id
        self.body = body


class APIStatusError(BreadBowlError):
    """A non-2xx response.

    ``code`` is the stable machine-readable error code, ``message`` the human explanation,
    ``issues`` the problems of a ``validation_error`` (``path``, ``code``, ``message``),
    ``details`` the structured data of codes listed in ``x-error-details`` and ``request_id``
    the ``x-request-id`` to quote when reporting a problem.
    """

    status_code: int = 0

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: str | None,
        request_id: str | None,
        details: dict[str, Any] | None = None,
        issues: list[dict[str, Any]] | None = None,
        retry_after: float | None = None,
        headers: Mapping[str, str] | None = None,
        body: Any = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.code = code
        self.request_id = request_id
        self.details: dict[str, Any] = details or {}
        self.issues: list[dict[str, Any]] = issues or []
        self.retry_after = retry_after
        self.headers: Mapping[str, str] = headers or {}
        self.body = body
        rid = f" (request id {request_id})" if request_id else ""
        super().__init__(f"{status_code} {code or 'error'}: {message}{rid}")

    def details_for(self, code: str) -> dict[str, Any] | None:
        """``details`` if this error has ``code`` and the contract defines details for it
        (``x-error-details``); ``breadbowl.types`` has a TypedDict for each shape."""
        if self.code != code or code not in ERROR_DETAILS or not self.details:
            return None
        return self.details

    def _str(self, name: str) -> str | None:
        value = self.details.get(name)
        return value if isinstance(value, str) else None

    def _int(self, name: str) -> int | None:
        value = self.details.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def _list(self, name: str) -> list[Any] | None:
        value = self.details.get(name)
        return value if isinstance(value, list) else None


class BadRequestError(APIStatusError):
    """400 ``bad_request``: the request could not be parsed."""

    status_code = 400


class AuthenticationError(APIStatusError):
    """401: the key is missing, malformed, unknown or revoked."""

    status_code = 401


class ApiKeyExpiredError(AuthenticationError):
    """401 ``api_key_expired``: the key passed its ``expires_at``."""


class PaymentRequiredError(APIStatusError):
    status_code = 402


class InsufficientCreditError(PaymentRequiredError):
    """402 ``insufficient_credit``: the organization pays from prepaid credit and its balance is
    used up. Never retried: add credit in the console, then send the request again. Reading,
    listing and deleting keep working."""

    @property
    def balance_usd(self) -> str | None:
        """The credit balance in US dollars (a decimal string), zero or slightly below."""
        return self._str("balance_usd")


class PermissionDeniedError(APIStatusError):
    status_code = 403


class OrganizationSuspendedError(PermissionDeniedError):
    """403 ``organization_suspended``."""


class InsufficientScopeError(PermissionDeniedError):
    """403 ``insufficient_scope``: the key lacks ``required_scope``."""

    @property
    def required_scope(self) -> str | None:
        return self._str("required_scope")


class NotFoundError(APIStatusError):
    """404 ``not_found``: the model, index, document, operation or key does not exist (or belongs
    to another organization)."""

    status_code = 404


class ConflictError(APIStatusError):
    status_code = 409


class IndexNameConflictError(ConflictError):
    """409 ``index_name_conflict``: an index with this name exists."""

    @property
    def index_id(self) -> str | None:
        """The existing index with that name."""
        return self._str("index_id")


class ModelUnavailableError(ConflictError):
    """409 ``model_unavailable``: the index's model or representation is not served. Not
    retried: it resolves only if the deployment serves the model again."""

    @property
    def model(self) -> str | None:
        return self._str("model")

    @property
    def representation_id(self) -> str | None:
        return self._str("representation_id")

    @property
    def reason(self) -> str | None:
        """``not_served`` or ``representation_changed``."""
        return self._str("reason")


class OperationFinishedError(ConflictError):
    """409 ``operation_finished``: the operation already finished (``status``)."""

    @property
    def status(self) -> str | None:
        return self._str("status")


class ApiKeyRevokedError(ConflictError):
    """409 ``api_key_revoked``: a revoked key cannot be rotated."""


class IdempotencyRequestInProgressError(ConflictError):
    """409 ``idempotency_request_in_progress``: a request with this ``Idempotency-Key`` is still
    running. Retried automatically after ``Retry-After``."""


class GoneError(APIStatusError):
    status_code = 410


class ModelRetiredError(GoneError):
    """410 ``model_retired``: ``replacement`` names the successor, if any."""

    @property
    def model(self) -> str | None:
        return self._str("model")

    @property
    def replacement(self) -> str | None:
        return self._str("replacement")


class PayloadTooLargeError(APIStatusError):
    """413 ``payload_too_large``."""

    status_code = 413


class UnsupportedMediaTypeError(APIStatusError):
    """415 ``unsupported_media_type``."""

    status_code = 415


class UnprocessableEntityError(APIStatusError):
    status_code = 422


class RequestValidationError(UnprocessableEntityError):
    """422 ``validation_error``: see ``issues`` for each problem (``path``, ``code``, ``message``)."""


class InvalidCursorError(UnprocessableEntityError):
    """422 ``invalid_cursor``: a cursor was reused with another list or other filters."""


class UnsupportedModelError(UnprocessableEntityError):
    """422 ``unsupported_model``: ``available`` lists the served ids and aliases."""

    @property
    def model(self) -> str | None:
        return self._str("model")

    @property
    def available(self) -> list[str] | None:
        return self._list("available")


class ModelDeprecatedError(UnprocessableEntityError):
    """422 ``model_deprecated``: deprecated models cannot get new indexes."""

    @property
    def model(self) -> str | None:
        return self._str("model")

    @property
    def sunset_at(self) -> str | None:
        return self._str("sunset_at")

    @property
    def replacement(self) -> str | None:
        return self._str("replacement")


class UnsupportedByModelError(UnprocessableEntityError):
    """422 ``unsupported_by_model``: the model does not support ``feature``."""

    @property
    def model(self) -> str | None:
        return self._str("model")

    @property
    def feature(self) -> str | None:
        return self._str("feature")


class UnsupportedSearchProfileError(UnprocessableEntityError):
    @property
    def search_profile(self) -> str | None:
        return self._str("search_profile")

    @property
    def available(self) -> list[str] | None:
        return self._list("available")


class UnsupportedFilterError(UnprocessableEntityError):
    """422 ``unsupported_filter``: ``path`` locates the condition in ``filter``."""

    @property
    def path(self) -> list[str | int] | None:
        return self._list("path")

    @property
    def reason(self) -> str | None:
        return self._str("reason")


class AttentionLimitExceededError(UnprocessableEntityError):
    @property
    def limit(self) -> int | None:
        return self._int("limit")

    @property
    def requested(self) -> int | None:
        return self._int("requested")


class RepresentationMismatchError(UnprocessableEntityError):
    """422 ``representation_mismatch``: precomputed vectors of another representation."""

    @property
    def expected(self) -> str | None:
        """The index's (or model's) representation id."""
        return self._str("expected")

    @property
    def received(self) -> str | None:
        return self._str("received")


class InvalidVectorsError(UnprocessableEntityError):
    """422 ``invalid_vectors``: shapes do not match or routing slots are not L2-normalized."""

    @property
    def path(self) -> list[str | int] | None:
        return self._list("path")

    @property
    def reason(self) -> str | None:
        return self._str("reason")


class QuotaExceededError(UnprocessableEntityError):
    """422 ``quota_exceeded``: ``quota`` is ``indexes``, ``stored_chunks``, ``index_chunks``,
    ``chunks_per_document`` or ``api_keys``."""

    @property
    def quota(self) -> str | None:
        return self._str("quota")

    @property
    def limit(self) -> int | None:
        return self._int("limit")

    @property
    def current(self) -> int | None:
        return self._int("current")

    @property
    def requested(self) -> int | None:
        return self._int("requested")


class ScopeNotGrantableError(UnprocessableEntityError):
    """422 ``scope_not_grantable``: a key can only grant scopes it holds."""

    @property
    def scopes(self) -> list[str] | None:
        return self._list("scopes")


class IdempotencyKeyReusedError(UnprocessableEntityError):
    """422 ``idempotency_key_reused``: the same ``Idempotency-Key`` with another body."""


class RateLimitError(APIStatusError):
    status_code = 429


class RateLimitExceededError(RateLimitError):
    """429 ``rate_limit_exceeded``: retried automatically after ``Retry-After``."""


class ConcurrencyLimitExceededError(RateLimitError):
    """429 ``concurrency_limit_exceeded``: retried automatically after ``Retry-After``."""


class QueueFullError(RateLimitError):
    """429 ``queue_full``: too many pending operation items; retried after ``Retry-After``."""

    @property
    def pending_items(self) -> int | None:
        return self._int("pending_items")

    @property
    def limit(self) -> int | None:
        return self._int("limit")


class UsageLimitExceededError(RateLimitError):
    """429 ``usage_limit_exceeded``: the period's allowance is exhausted. Never retried;
    ``retry_after`` points at the next period."""

    @property
    def limit(self) -> str | None:
        """The period's allowance (a decimal string)."""
        return self._str("limit")

    @property
    def period_end(self) -> str | None:
        return self._str("period_end")


class InternalServerError(APIStatusError):
    """500 and any other 5xx except 503."""

    status_code = 500


class ServiceUnavailableError(APIStatusError):
    status_code = 503


class OperationError(BreadBowlError):
    """Base class of problems with an operation's outcome (not HTTP errors)."""

    def __init__(self, message: str, operation: Any) -> None:
        super().__init__(message)
        self.operation = operation


class OperationTimeoutError(OperationError, TimeoutError):
    """``Operation.wait(timeout=...)`` ran out of time. ``operation`` is its last state; the
    operation keeps running on the server."""


class OperationFailedError(OperationError):
    """Raised by ``raise_for_failures()``: the operation failed as a whole (``operation.error``)
    or some items failed (``failed_items``)."""

    def __init__(self, message: str, operation: Any, failed_items: list[Any]) -> None:
        super().__init__(message, operation)
        self.failed_items = failed_items


_BY_CODE: dict[str, type[APIStatusError]] = {
    "bad_request": BadRequestError,
    "authentication_failed": AuthenticationError,
    "api_key_expired": ApiKeyExpiredError,
    "insufficient_credit": InsufficientCreditError,
    "organization_suspended": OrganizationSuspendedError,
    "insufficient_scope": InsufficientScopeError,
    "not_found": NotFoundError,
    "index_name_conflict": IndexNameConflictError,
    "model_unavailable": ModelUnavailableError,
    "operation_finished": OperationFinishedError,
    "api_key_revoked": ApiKeyRevokedError,
    "idempotency_request_in_progress": IdempotencyRequestInProgressError,
    "model_retired": ModelRetiredError,
    "payload_too_large": PayloadTooLargeError,
    "unsupported_media_type": UnsupportedMediaTypeError,
    "validation_error": RequestValidationError,
    "invalid_cursor": InvalidCursorError,
    "unsupported_model": UnsupportedModelError,
    "model_deprecated": ModelDeprecatedError,
    "unsupported_by_model": UnsupportedByModelError,
    "unsupported_search_profile": UnsupportedSearchProfileError,
    "unsupported_filter": UnsupportedFilterError,
    "attention_limit_exceeded": AttentionLimitExceededError,
    "representation_mismatch": RepresentationMismatchError,
    "invalid_vectors": InvalidVectorsError,
    "quota_exceeded": QuotaExceededError,
    "scope_not_grantable": ScopeNotGrantableError,
    "idempotency_key_reused": IdempotencyKeyReusedError,
    "rate_limit_exceeded": RateLimitExceededError,
    "concurrency_limit_exceeded": ConcurrencyLimitExceededError,
    "queue_full": QueueFullError,
    "usage_limit_exceeded": UsageLimitExceededError,
    "internal_error": InternalServerError,
    "service_unavailable": ServiceUnavailableError,
}

_BY_STATUS: dict[int, type[APIStatusError]] = {
    400: BadRequestError,
    401: AuthenticationError,
    402: PaymentRequiredError,
    403: PermissionDeniedError,
    404: NotFoundError,
    409: ConflictError,
    410: GoneError,
    413: PayloadTooLargeError,
    415: UnsupportedMediaTypeError,
    422: UnprocessableEntityError,
    429: RateLimitError,
    503: ServiceUnavailableError,
}


def _status_class(status: int) -> type[APIStatusError]:
    if status in _BY_STATUS:
        return _BY_STATUS[status]
    if status >= 500:
        return InternalServerError
    return APIStatusError


def error_class_for(status: int, code: str | None) -> type[APIStatusError]:
    """The exception class for a status and code. A known code only wins when its status
    matches; anything else is handled by status, as the contract requires."""
    base = _status_class(status)
    specific = _BY_CODE.get(code or "")
    if specific is not None and issubclass(specific, base):
        return specific
    return base
