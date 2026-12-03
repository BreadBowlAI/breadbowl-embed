"""Representation ids reproduce the shared conformance cases exactly."""

from __future__ import annotations

import json
from typing import Any

import pytest

from breadbowl import Representation, compute_representation_id
from breadbowl._utils import REPRESENTATION_ID, canonical_json
from tests.conftest import CONFORMANCE, example

if not CONFORMANCE.exists():  # pragma: no cover - e.g. running from an sdist
    pytest.skip("conformance cases not available", allow_module_level=True)

CASES: list[dict[str, Any]] = json.loads(CONFORMANCE.read_text(encoding="utf-8"))["cases"]


def test_there_are_cases() -> None:
    assert len(CASES) >= 5


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_canonical_json_and_id(case: dict[str, Any]) -> None:
    assert canonical_json(case["fields"]) == case["canonical_json"]
    assert compute_representation_id(case["fields"]) == case["id"]
    assert REPRESENTATION_ID.fullmatch(case["id"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_representation_model_recomputes_its_id(case: dict[str, Any]) -> None:
    fields = {k: v for k, v in case["fields"].items() if k != "format"}
    rep = Representation.from_dict({"id": case["id"], **fields})
    assert rep.compute_id() == rep.id


def test_format_defaults_to_v1() -> None:
    fields = dict(CASES[0]["fields"])
    assert fields.pop("format") == "breadbowl_representation_v1"
    assert compute_representation_id(fields) == CASES[0]["id"]
    with pytest.raises(ValueError, match="missing"):
        compute_representation_id({"compute_dtype": "bfloat16"})


def test_contract_examples_carry_consistent_ids() -> None:
    for body in (example("getModel")["representation"], example("getIndex")["representation"]):
        rep = Representation.from_dict(body)
        assert rep.compute_id() == rep.id
