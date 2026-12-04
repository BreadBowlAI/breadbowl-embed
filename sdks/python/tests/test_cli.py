"""The ``breadbowl`` command line: parsing, output, exit codes and stored credentials."""

from __future__ import annotations

import io
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from breadbowl import BreadBowl, __version__
from breadbowl._cli import main
from breadbowl._config import credentials_path, load_credentials, save_credentials
from tests.conftest import (
    API_KEY,
    INDEX_ID,
    OPERATION_ID,
    MockAPI,
    error_body,
    item_body,
    operation_body,
    page_body,
)
from tests.spec import response_body

SECRET = "bb_live_NEWSECRETvalue_0123456789"


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    return sleeps


@pytest.fixture
def env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BREADBOWL_API_KEY", API_KEY)
    monkeypatch.setenv("BREADBOWL_BASE_URL", "https://api.test")


@pytest.fixture
def stdin(monkeypatch: pytest.MonkeyPatch) -> Any:
    def set_stdin(text: str, tty: bool = False) -> None:
        stream = io.StringIO(text)
        stream.isatty = lambda: tty  # type: ignore[method-assign]
        monkeypatch.setattr(sys, "stdin", stream)

    set_stdin("")
    return set_stdin


def run(api: MockAPI, *argv: str) -> int:
    return main(list(argv), http_client=httpx.Client(transport=httpx.MockTransport(api.handler)))


# ---------------------------------------------------------------------------- parsing


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0 and capsys.readouterr().out.strip() == f"breadbowl {__version__}"


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    assert run(api) == 2
    assert "COMMAND" in capsys.readouterr().err
    assert run(api, "indexes") == 2
    assert "SUBCOMMAND" in capsys.readouterr().err


def test_bad_arguments_exit_2(capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    with pytest.raises(SystemExit) as info:
        run(api, "search", "kb")
    assert info.value.code == 2
    with pytest.raises(SystemExit) as info:
        run(api, "ingest", "kb", "f.jsonl", "--concurrency", "0")
    assert info.value.code == 2
    assert api.requests == []


def test_missing_key_exits_3(capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    assert run(api, "models", "list") == 3
    assert "breadbowl login" in capsys.readouterr().err


def test_json_flag_before_or_after_the_command(
    env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI
) -> None:
    body = response_body("getOrganization")
    api.add(response_body("getModel")).add(response_body("getModel"))
    assert run(api, "--json", "models", "get", "breadbowl-embed") == 0
    first = json.loads(capsys.readouterr().out)
    assert run(api, "models", "get", "breadbowl-embed", "--json") == 0
    assert json.loads(capsys.readouterr().out) == first == response_body("getModel")
    assert body  # the organization body is valid too


# ---------------------------------------------------------------------------- credentials


def test_login_stores_the_key_privately_and_it_is_used(
    capsys: pytest.CaptureFixture[str], api: MockAPI, stdin: Any, _isolated_config: Path
) -> None:
    stdin(SECRET + "\n")
    api.add(response_body("getOrganization"))
    assert run(api, "--base-url", "https://staging.test", "login") == 0
    out, err = capsys.readouterr()
    assert "Logged in to" in out and SECRET not in out + err
    assert api.last.headers["authorization"] == f"Bearer {SECRET}" and api.last.path == "/v1/organization"
    assert str(api.last.raw_path) == "/v1/organization" and api.last.headers["host"] == "staging.test"
    path = credentials_path()
    assert path.parent == _isolated_config / "breadbowl"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    stored = load_credentials()
    assert stored is not None and stored.api_key == SECRET and stored.base_url == "https://staging.test"
    assert SECRET not in repr(stored)
    # Later commands use the stored key and URL.
    api.add(page_body([]))
    assert run(api, "models", "list") == 0
    assert (
        api.last.headers["authorization"] == f"Bearer {SECRET}" and api.last.headers["host"] == "staging.test"
    )


def test_environment_overrides_stored_credentials(
    monkeypatch: pytest.MonkeyPatch, api: MockAPI, capsys: pytest.CaptureFixture[str]
) -> None:
    save_credentials("stored-key", "https://stored.test")
    monkeypatch.setenv("BREADBOWL_API_KEY", "env-key")
    api.add(page_body([]))
    assert run(api, "models", "list") == 0
    # An environment key never goes to the stored URL.
    assert (
        api.last.headers["authorization"] == "Bearer env-key"
        and api.last.headers["host"] == "embed.breadbowl.ai"
    )
    client = BreadBowl()
    assert client.api_key == "env-key" and client.base_url == "https://embed.breadbowl.ai"


def test_login_with_a_rejected_key_saves_nothing(
    capsys: pytest.CaptureFixture[str], api: MockAPI, stdin: Any
) -> None:
    stdin("bad-key\n")
    api.add(error_body("authentication_failed"), 401)
    assert run(api, "login") == 3
    assert "rejected" in capsys.readouterr().err
    assert not credentials_path().exists()
    stdin("\n")
    assert run(api, "login") == 2


def test_login_prompts_without_echo_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch, api: MockAPI, stdin: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    stdin("", tty=True)
    prompts: list[str] = []
    monkeypatch.setattr("getpass.getpass", lambda prompt: prompts.append(prompt) or SECRET)
    api.add(response_body("getOrganization"))
    assert run(api, "login") == 0
    assert prompts == ["BreadBowl API key: "]
    assert SECRET not in capsys.readouterr().out


def test_logout(capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    save_credentials("k")
    assert run(api, "logout") == 0
    assert "Removed" in capsys.readouterr().out and not credentials_path().exists()
    assert run(api, "logout") == 0
    assert "Not logged in" in capsys.readouterr().out


def test_loose_permissions_are_warned_about() -> None:
    path = save_credentials("k")
    os.chmod(path, 0o644)
    with pytest.warns(UserWarning, match="chmod 600"):
        load_credentials()


def test_relative_xdg_config_home_is_ignored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/dir")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert credentials_path() == tmp_path / ".config" / "breadbowl" / "credentials.json"


# ---------------------------------------------------------------------------- models and indexes


def test_models_list_and_get(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    model = response_body("getModel")
    api.add(page_body([model]))
    assert run(api, "models", "list") == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].split()[0] == "ID" and model["id"] in out
    api.add(model)
    assert run(api, "models", "get", "breadbowl-embed") == 0
    out = capsys.readouterr().out
    assert model["representation"]["id"] in out and "max docs/batch:" in out


def test_list_limits_and_all(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    index = response_body("getIndex")
    api.add(page_body([{**index, "id": "i1"}, {**index, "id": "i2"}], "c1"))
    assert run(api, "indexes", "list", "--limit", "1") == 0
    out, err = capsys.readouterr()
    assert "i1" in out and "i2" not in out and "--all" in err
    assert api.last.params["limit"] == "1"
    api.add(page_body([{**index, "id": "i1"}], "c1")).add(page_body([{**index, "id": "i2"}]))
    assert run(api, "indexes", "list", "--all", "--json") == 0
    assert [i["id"] for i in json.loads(capsys.readouterr().out)] == ["i1", "i2"]
    assert api.last.params == {"limit": "100", "cursor": "c1"}


def test_indexes_create(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    api.add(response_body("createIndex", 201), 201)
    code = run(
        api,
        "indexes",
        "create",
        "support-articles",
        "--model",
        "breadbowl-embed",
        "--label",
        "team=support",
        "--metadata-field",
        "year:number",
        "--metadata-field",
        "source:string",
        "--text-retention",
        "store",
        "--chunk-max-tokens",
        "256",
        "--chunk-overlap-tokens",
        "32",
    )
    assert code == 0
    assert api.last.body == {
        "name": "support-articles",
        "labels": {"team": "support"},
        "model": "breadbowl-embed",
        "chunking": {"max_tokens": 256, "overlap_tokens": 32},
        "metadata_schema": {"year": "number", "source": "string"},
        "text_retention": "store",
    }
    assert "idempotency-key" in api.last.headers
    assert INDEX_ID in capsys.readouterr().out
    assert run(api, "indexes", "create", "x", "--label", "novalue") == 2


def test_indexes_delete_needs_confirmation(
    env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI, stdin: Any
) -> None:
    assert run(api, "indexes", "delete", "kb") == 2
    assert "--yes" in capsys.readouterr().err and api.requests == []
    stdin("n\n", tty=True)
    assert run(api, "indexes", "delete", "kb") == 2
    stdin("y\n", tty=True)
    api.add(response_body("deleteIndex"))
    assert run(api, "indexes", "delete", "kb") == 0
    api.add(response_body("deleteIndex"))
    assert run(api, "indexes", "delete", "kb", "--yes") == 0
    assert [r.method for r in api.requests] == ["DELETE", "DELETE"]


# ---------------------------------------------------------------------------- search


def test_search(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    body = response_body("searchIndex")
    api.add(body)
    flt = '{"field": "source", "op": "eq", "value": "docs"}'
    code = run(
        api,
        "search",
        "kb",
        "rotate keys",
        "-k",
        "3",
        "--filter",
        flt,
        "--group-by",
        "document",
        "--include",
        "metadata,text",
    )
    assert code == 0
    assert api.last.body == {
        "query": "rotate keys",
        "top_k": 3,
        "filter": {"field": "source", "op": "eq", "value": "docs"},
        "group_by": "document",
        "include": ["metadata", "text"],
    }
    out, err = capsys.readouterr()
    assert body["results"][0]["doc_id"] in out and "input tokens" in err
    assert run(api, "search", "kb", "q", "--filter", "{nope") == 2
    assert "not valid JSON" in capsys.readouterr().err


# ---------------------------------------------------------------------------- ingest


class IngestServer:
    def __init__(self, fail: set[str] | None = None) -> None:
        self.fail = fail or set()
        self.posts: list[list[str]] = []

    def __call__(self, req: Any) -> httpx.Response:
        if req.path == "/v1/indexes/kb":
            return httpx.Response(200, json={**response_body("getIndex"), "id": INDEX_ID})
        if req.path.startswith("/v1/models/"):
            return httpx.Response(200, json=response_body("getModel"))
        if req.method == "POST":
            ids = [d["doc_id"] for d in req.body["documents"]]
            self.posts.append(ids)
            self.last_ids = ids
            return httpx.Response(202, json=operation_body("queued", op_id=f"op_{len(self.posts)}"))
        n = int(req.path.rsplit("_", 1)[1]) - 1
        ids = self.posts[n]
        items = [item_body(i, d, "failed") if d in self.fail else item_body(i, d) for i, d in enumerate(ids)]
        failed = len([d for d in ids if d in self.fail])
        body = operation_body(
            "completed", op_id=f"op_{n + 1}", items=items, upserted=len(ids) - failed, failed=failed
        )
        return httpx.Response(200, json=body, headers={"Preference-Applied": "wait=10"})


def _jsonl(tmp_path: Path, n: int) -> Path:
    path = tmp_path / "docs.jsonl"
    path.write_text("".join(json.dumps({"doc_id": f"d{i}", "text": f"t {i}"}) + "\n" for i in range(n)))
    return path


def test_ingest(env_key: None, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    server = IngestServer()
    api = MockAPI(responder=server)
    path = _jsonl(tmp_path, 7)
    assert run(api, "ingest", "kb", str(path), "--batch-size", "3", "--concurrency", "2") == 0
    out, err = capsys.readouterr()
    assert "7 documents: 7 upserted" in out
    assert "7 read" in err  # progress goes to stderr
    assert sorted(d for batch in server.posts for d in batch) == [f"d{i}" for i in range(7)]


def test_ingest_failures_json_and_failures_out(
    env_key: None, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server = IngestServer(fail={"d2"})
    api = MockAPI(responder=server)
    path = _jsonl(tmp_path, 4)
    failures = tmp_path / "failed.jsonl"
    assert run(api, "--json", "ingest", "kb", str(path), "-q", "--failures-out", str(failures)) == 5
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["failed"] == 1 and result["upserted"] == 3 and result["failures"][0]["doc_id"] == "d2"
    assert err == ""  # --quiet
    assert json.loads(failures.read_text())["doc_id"] == "d2"


def test_ingest_checkpoint_and_resume(
    env_key: None, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    server = IngestServer()
    api = MockAPI(responder=server)
    path = _jsonl(tmp_path, 6)
    assert run(api, "ingest", "kb", str(path), "--resume") == 2
    assert "does not exist" in capsys.readouterr().err
    assert run(api, "ingest", "kb", str(path), "--batch-size", "2", "--checkpoint", "-q") == 0
    checkpoint = tmp_path / "docs.jsonl.checkpoint"
    assert checkpoint.exists() and len(server.posts) == 3
    capsys.readouterr()
    assert run(api, "ingest", "kb", str(path), "--batch-size", "2", "--resume", "-q") == 0
    out, err = capsys.readouterr()
    assert len(server.posts) == 3 and "3 resumed" in out and "Resuming" in err
    custom = tmp_path / "custom.ckpt"
    assert run(api, "ingest", "kb", str(path), "--checkpoint", str(custom), "-q") == 0
    assert custom.exists()


def test_ingest_from_stdin(env_key: None, capsys: pytest.CaptureFixture[str], stdin: Any) -> None:
    server = IngestServer()
    api = MockAPI(responder=server)
    stdin('{"doc_id": "a", "text": "x"}\nnot json\n{"doc_id": "b", "text": "y"}\n')
    assert run(api, "ingest", "kb", "-", "-q") == 5
    out, err = capsys.readouterr()
    assert server.posts == [["a", "b"]] and "invalid_json" in err
    assert run(api, "ingest", "kb", "-", "--checkpoint") == 2


def test_ingest_missing_file(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    assert run(api, "ingest", "kb", "/nonexistent/file.jsonl") == 2


# ---------------------------------------------------------------------------- documents and operations


def test_docs_get_list_delete(
    env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI, stdin: Any
) -> None:
    doc = response_body("getDocument")
    api.add(doc)
    assert run(api, "docs", "get", "kb", "doc-1", "--include", "chunks,text") == 0
    assert api.last.params == {"include": "chunks,text"} and doc["text"] in capsys.readouterr().out
    api.add(page_body([response_body("listDocuments")["data"][0]]))
    assert run(api, "docs", "list", "kb", "--prefix", "doc-") == 0
    assert api.last.params["doc_id_prefix"] == "doc-"
    api.add(response_body("deleteDocument"))
    assert run(api, "docs", "delete", "kb", "doc-1") == 0
    assert api.last.method == "DELETE"
    api.add(operation_body("queued"), 202).add(
        operation_body("completed", deleted=1, not_found=1), headers={"Preference-Applied": "wait=60"}
    )
    capsys.readouterr()
    assert run(api, "docs", "delete", "kb", "a", "b") == 0
    assert api.requests[-2].body == {"doc_ids": ["a", "b"]} and "1 not found" in capsys.readouterr().out
    assert run(api, "docs", "delete", "kb", "--filter", '{"field": "x", "op": "exists", "value": true}') == 2
    assert run(api, "docs", "delete", "kb") == 2
    api.add(operation_body("queued"), 202)
    assert (
        run(
            api,
            "docs",
            "delete",
            "kb",
            "--filter",
            '{"field": "x", "op": "exists", "value": true}',
            "--yes",
            "--no-wait",
        )
        == 0
    )


def test_ops(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    api.add(page_body([operation_body("running")]))
    assert run(api, "ops", "list", "--index", "kb", "--status", "running") == 0
    assert api.last.params == {"index": "kb", "status": "running", "limit": "20"}
    assert OPERATION_ID in capsys.readouterr().out
    api.add(operation_body("completed", upserted=1, failed=1)).add(page_body([item_body(1, "b", "failed")]))
    assert run(api, "ops", "get", OPERATION_ID, "--items", "--status", "failed") == 0
    out = capsys.readouterr().out
    assert "encoding_failed" in out and "1 failed" in out
    api.add(operation_body("running")).add(
        operation_body(
            "completed", upserted=1, failed=1, items=[item_body(0, "a"), item_body(1, "b", "failed")]
        ),
        headers={"Preference-Applied": "wait=60"},
    )
    assert run(api, "ops", "wait", OPERATION_ID) == 5
    assert "failed b" in capsys.readouterr().err
    api.add(operation_body("running"))
    assert run(api, "ops", "wait", OPERATION_ID, "--wait-timeout", "0") == 6
    api.add(operation_body("cancelled"))
    assert run(api, "ops", "cancel", OPERATION_ID) == 0
    api.add(operation_body("failed"))
    assert run(api, "ops", "wait", OPERATION_ID) == 1


# ---------------------------------------------------------------------------- api keys


def test_keys_secret_is_printed_once(
    env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI, stdin: Any
) -> None:
    created = {**response_body("createApiKey", 201), "secret": SECRET}
    api.add(created, 201)
    assert run(api, "keys", "create", "ci", "--scope", "encode,indexes:read", "--rpm", "60") == 0
    out, err = capsys.readouterr()
    assert out.count(SECRET) == 1 and "only now" in err
    assert api.last.body == {
        "name": "ci",
        "scopes": ["encode", "indexes:read"],
        "rate_limits": {"requests_per_minute": 60},
    }
    api.add(page_body([response_body("getApiKey")]))
    assert run(api, "keys", "list") == 0
    assert SECRET not in capsys.readouterr().out
    assert run(api, "keys", "revoke", "key_1") == 2
    api.add(response_body("revokeApiKey"))
    assert run(api, "keys", "revoke", "key_1", "--yes") == 0
    capsys.readouterr()
    api.add({**response_body("rotateApiKey", 201), "secret": SECRET}, 201)
    assert run(api, "--json", "keys", "rotate", "key_1", "--grace-period", "3600") == 0
    assert json.loads(capsys.readouterr().out)["secret"] == SECRET
    assert api.last.body == {"grace_period_seconds": 3600}


# ---------------------------------------------------------------------------- usage, tokenize, errors


def test_usage(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    api.add(response_body("getUsage"))
    assert run(api, "usage") == 0
    assert "input tokens:" in capsys.readouterr().out
    api.add(response_body("getDailyUsage"))
    assert (
        run(api, "usage", "--daily", "--start", "2026-11-01", "--end", "2026-11-30", "--group-by", "model")
        == 0
    )
    assert api.last.params == {"start": "2026-11-01", "end": "2026-11-30", "group_by": "model"}
    api.add(response_body("getDailyUsage"))
    assert run(api, "usage", "--daily") == 0
    assert set(api.last.params) == {"start", "end"}
    assert run(api, "usage", "--start", "2026-11-01") == 2
    with pytest.raises(SystemExit):
        run(api, "usage", "--daily", "--start", "yesterday")


def test_tokenize(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    body = response_body("tokenize")
    api.add(body)
    assert run(api, "tokenize", "hello world", "--input-type", "query", "--tokens") == 0
    assert api.last.body == {"input": "hello world", "input_type": "query", "include_tokens": True}
    assert "tokens" in capsys.readouterr().out


@pytest.mark.parametrize(
    "status, code, exit_code",
    [
        (404, "not_found", 4),
        (401, "authentication_failed", 3),
        (403, "insufficient_scope", 3),
        (422, "validation_error", 1),
    ],
)
def test_api_errors_map_to_exit_codes(
    env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI, status: int, code: str, exit_code: int
) -> None:
    api.add(error_body(code, "nope"), status, request_id="req-cli-1")
    assert run(api, "indexes", "get", "kb") == exit_code
    err = capsys.readouterr().err
    assert code in err and "req-cli-1" in err


def test_connection_errors_exit_7(env_key: None, capsys: pytest.CaptureFixture[str], api: MockAPI) -> None:
    for _ in range(3):
        api.fail(httpx.ConnectError, "refused")
    assert run(api, "indexes", "get", "kb") == 7
    assert "refused" in capsys.readouterr().err


def test_python_dash_m(env_key: None) -> None:
    import runpy

    with pytest.raises(SystemExit) as info:
        sys.argv = ["breadbowl", "--version"]
        runpy.run_module("breadbowl", run_name="__main__")
    assert info.value.code == 0
