"""Error mapping: a class per HTTP status family and per documented code, with typed details."""

from __future__ import annotations

import httpx
import pytest

import breadbowl
from breadbowl import (
    APIConnectionError,
    APIResponseError,
    APIStatusError,
    APITimeoutError,
    BreadBowl,
    InsufficientScopeError,
    InternalServerError,
    QuotaExceededError,
    RequestValidationError,
    UnprocessableEntityError,
)
from breadbowl._errors import error_class_for
from tests.conftest import BASE_URL, FIXTURES, STATUS_OF_CODE, MockAPI, error_body

# Every code of the contract's error_codes and the class it raises.
EXPECTED = {
    "bad_request": "BadRequestError",
    "authentication_failed": "AuthenticationError",
    "api_key_expired": "ApiKeyExpiredError",
    "insufficient_credit": "InsufficientCreditError",
    "organization_suspended": "OrganizationSuspendedError",
    "insufficient_scope": "InsufficientScopeError",
    "not_found": "NotFoundError",
    "idempotency_request_in_progress": "IdempotencyRequestInProgressError",
    "index_name_conflict": "IndexNameConflictError",
    "model_unavailable": "ModelUnavailableError",
    "operation_finished": "OperationFinishedError",
    "api_key_revoked": "ApiKeyRevokedError",
    "model_retired": "ModelRetiredError",
    "payload_too_large": "PayloadTooLargeError",
    "unsupported_media_type": "UnsupportedMediaTypeError",
    "validation_error": "RequestValidationError",
    "invalid_cursor": "InvalidCursorError",
    "unsupported_model": "UnsupportedModelError",
    "unsupported_by_model": "UnsupportedByModelError",
    "attention_limit_exceeded": "AttentionLimitExceededError",
    "idempotency_key_reused": "IdempotencyKeyReusedError",
    "model_deprecated": "ModelDeprecatedError",
    "unsupported_search_profile": "UnsupportedSearchProfileError",
    "quota_exceeded": "QuotaExceededError",
    "representation_mismatch": "RepresentationMismatchError",
    "invalid_vectors": "InvalidVectorsError",
    "unsupported_filter": "UnsupportedFilterError",
    "scope_not_grantable": "ScopeNotGrantableError",
    "rate_limit_exceeded": "RateLimitExceededError",
    "concurrency_limit_exceeded": "ConcurrencyLimitExceededError",
    "usage_limit_exceeded": "UsageLimitExceededError",
    "queue_full": "QueueFullError",
    "internal_error": "InternalServerError",
    "service_unavailable": "ServiceUnavailableError",
}
STATUS_CLASS = {
    400: "BadRequestError",
    401: "AuthenticationError",
    402: "PaymentRequiredError",
    403: "PermissionDeniedError",
    404: "NotFoundError",
    409: "ConflictError",
    410: "GoneError",
    413: "PayloadTooLargeError",
    415: "UnsupportedMediaTypeError",
    422: "UnprocessableEntityError",
    429: "RateLimitError",
    500: "InternalServerError",
    503: "ServiceUnavailableError",
}


def _client(api: MockAPI) -> BreadBowl:
    return BreadBowl(
        "k",
        base_url=BASE_URL,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(api.handler)),
    )


def test_expected_covers_every_documented_code() -> None:
    codes = {code for codes in FIXTURES["error_codes"].values() for code in codes}
    assert codes == set(EXPECTED)


@pytest.mark.parametrize("code", sorted(EXPECTED))
def test_every_code_maps_to_its_class(code: str, api: MockAPI) -> None:
    status = STATUS_OF_CODE[code]
    body = error_body(code, "it went wrong")
    body["error"]["issues"] = [{"path": ["input"], "message": "bad"}] if code == "validation_error" else None
    if body["error"]["issues"] is None:
        del body["error"]["issues"]
    api.add(body, status, headers={"x-request-id": "req-err-1", "Retry-After": "7"})
    with pytest.raises(APIStatusError) as info:
        _client(api).organization.get()
    err = info.value
    assert type(err).__name__ == EXPECTED[code]
    assert getattr(breadbowl, type(err).__name__) is type(err)
    assert isinstance(err, getattr(breadbowl, STATUS_CLASS[status]))
    assert isinstance(err, breadbowl.BreadBowlError)
    assert (err.status_code, err.code, err.message) == (status, code, "it went wrong")
    assert err.request_id == "req-err-1" and "req-err-1" in str(err) and code in str(err)
    assert err.retry_after == 7.0
    assert err.body == body
    if code == "validation_error":
        assert err.issues == [{"path": ["input"], "message": "bad"}]


@pytest.mark.parametrize("case", FIXTURES["errors"], ids=lambda e: f"{e['status']}-{e['code']}")
def test_contract_error_examples(case: dict, api: MockAPI) -> None:  # type: ignore[type-arg]
    api.add(case["body"], case["status"], headers={"x-request-id": "req-err-2"})
    with pytest.raises(APIStatusError) as info:
        _client(api).usage.summary()
    err = info.value
    assert type(err).__name__ == EXPECTED[case["code"]]
    assert err.message == case["body"]["error"]["message"]
    assert err.details == case["body"]["error"].get("details", {})
    assert err.issues == case["body"]["error"].get("issues", [])


def test_every_documented_code_has_a_specific_class() -> None:
    for status, codes in FIXTURES["error_codes"].items():
        for code in codes:
            cls = error_class_for(int(status), code)
            assert cls.__name__ == EXPECTED[code], (status, code)


@pytest.mark.parametrize(
    "status, expected",
    [
        (400, "BadRequestError"),
        (401, "AuthenticationError"),
        (403, "PermissionDeniedError"),
        (404, "NotFoundError"),
        (409, "ConflictError"),
        (410, "GoneError"),
        (413, "PayloadTooLargeError"),
        (415, "UnsupportedMediaTypeError"),
        (422, "UnprocessableEntityError"),
        (429, "RateLimitError"),
        (500, "InternalServerError"),
        (502, "InternalServerError"),
        (503, "ServiceUnavailableError"),
        (504, "InternalServerError"),
        (418, "APIStatusError"),
    ],
)
def test_unknown_codes_fall_back_to_the_status_class(status: int, expected: str, api: MockAPI) -> None:
    assert error_class_for(status, "brand_new_code").__name__ == expected
    assert error_class_for(status, None).__name__ == expected
    api.add(error_body("brand_new_code", "new"), status)
    with pytest.raises(APIStatusError) as info:
        _client(api).organization.get()
    assert type(info.value).__name__ == expected and info.value.code == "brand_new_code"


def test_known_code_with_another_status_is_handled_by_its_status() -> None:
    assert error_class_for(400, "not_found") is breadbowl.BadRequestError
    assert error_class_for(500, "quota_exceeded") is InternalServerError


def test_typed_details() -> None:
    err = InsufficientScopeError(
        "x",
        status_code=403,
        code="insufficient_scope",
        request_id=None,
        details={"required_scope": "indexes:write"},
    )
    assert err.required_scope == "indexes:write"
    details = {"quota": "stored_chunks", "limit": 100000, "current": 99990, "requested": 46}
    full = QuotaExceededError("x", status_code=422, code="quota_exceeded", request_id=None, details=details)
    assert (full.quota, full.limit, full.current, full.requested) == ("stored_chunks", 100000, 99990, 46)
    assert full.details_for("quota_exceeded") == details
    assert full.details_for("validation_error") is None
    assert isinstance(full, UnprocessableEntityError)
    # Malformed details never raise; accessors return None.
    odd = QuotaExceededError(
        "x", status_code=422, code="quota_exceeded", request_id=None, details={"limit": "lots"}
    )
    assert odd.limit is None and odd.quota is None


def test_validation_issues_are_exposed(api: MockAPI) -> None:
    body = error_body("validation_error", "invalid request")
    body["error"]["issues"] = [
        {"path": ["documents", 3, "doc_id"], "message": "must not be empty"},
        {"path": [], "message": "bad"},
    ]
    api.add(body, 422)
    with pytest.raises(RequestValidationError) as info:
        _client(api).indexes.documents.upsert("idx", [{"doc_id": "d", "text": "t"}])
    assert info.value.issues[0]["path"] == ["documents", 3, "doc_id"]


def test_non_json_error_body(api: MockAPI) -> None:
    api.add(None, 502, text="<html>Bad gateway</html>", request_id=None)
    with pytest.raises(InternalServerError) as info:
        _client(api).models.get("breadbowl-embed")
    assert info.value.code is None and "Bad gateway" in info.value.message and info.value.request_id is None


def test_empty_error_body_uses_the_reason_phrase(api: MockAPI) -> None:
    api.add(None, 404)
    with pytest.raises(breadbowl.NotFoundError) as info:
        _client(api).models.get("x")
    assert info.value.message == "Not Found"


def test_401_exposes_www_authenticate(api: MockAPI) -> None:
    client = BreadBowl(
        "k", base_url=BASE_URL, http_client=httpx.Client(transport=httpx.MockTransport(api.handler))
    )
    api.add(
        error_body("authentication_failed"),
        401,
        headers={"WWW-Authenticate": 'Bearer realm="bb-embed", error="invalid_token"'},
    )
    with pytest.raises(breadbowl.AuthenticationError) as info:
        client.usage.summary()
    assert info.value.headers["www-authenticate"].startswith("Bearer")
    assert len(api.requests) == 1  # 4xx is never retried


def test_success_without_json_body(api: MockAPI) -> None:
    api.add(None, 200, text="not json")
    with pytest.raises(APIResponseError, match="expected a JSON body"):
        _client(api).usage.summary()
    api.add([1, 2], 200)
    with pytest.raises(APIResponseError, match="JSON object"):
        _client(api).usage.summary()


def test_connection_errors(api: MockAPI) -> None:
    api.fail(httpx.ConnectError, "refused")
    with pytest.raises(APIConnectionError, match="refused") as info:
        _client(api).usage.summary()
    assert not isinstance(info.value, APITimeoutError) and info.value.request is not None
    api.fail(httpx.ReadTimeout, "slow")
    with pytest.raises(APITimeoutError):
        _client(api).usage.summary()


def test_hierarchy() -> None:
    assert issubclass(breadbowl.APITimeoutError, breadbowl.APIConnectionError)
    assert issubclass(breadbowl.UsageLimitExceededError, breadbowl.RateLimitError)
    assert issubclass(breadbowl.QueueFullError, breadbowl.RateLimitError)
    assert issubclass(breadbowl.RequestValidationError, breadbowl.UnprocessableEntityError)
    assert issubclass(breadbowl.ApiKeyExpiredError, breadbowl.AuthenticationError)
    assert issubclass(breadbowl.InsufficientCreditError, breadbowl.PaymentRequiredError)
    assert issubclass(breadbowl.OperationTimeoutError, TimeoutError)
    assert issubclass(breadbowl.OperationFailedError, breadbowl.OperationError)
    for name in EXPECTED.values():
        assert issubclass(getattr(breadbowl, name), breadbowl.APIStatusError)


def test_the_api_key_never_appears_in_errors_or_reprs(api: MockAPI) -> None:
    secret = "bb_test_SECRET_value_123"
    client = BreadBowl(
        secret, base_url=BASE_URL, http_client=httpx.Client(transport=httpx.MockTransport(api.handler))
    )
    api.error("authentication_failed")
    with pytest.raises(breadbowl.AuthenticationError) as info:
        client.usage.summary()
    for text in (str(info.value), repr(info.value), repr(client), repr(client.with_options(max_retries=0))):
        assert secret not in text
