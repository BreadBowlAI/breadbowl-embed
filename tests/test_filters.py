"""breadbowl_embed.filters against conformance/filters.json (shared with the SDKs and the service)."""
import json
import math

import pytest
from conftest import conformance_tool, read_conformance

from breadbowl_embed import Filter, FilterError
from breadbowl_embed.filters import format_path, matches, validate_filter

FIXTURE = read_conformance("filters.json") or {"records": [], "cases": [], "invalid": []}
RECORDS = FIXTURE["records"]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=[c["name"] for c in FIXTURE["cases"]])
def test_conformance_matches(case):
    spec = Filter(case["filter"])
    assert [r["id"] for r in RECORDS if spec.matches(r["metadata"])] == case["expected"]
    assert [r["id"] for r in RECORDS if matches(case["filter"], r["metadata"])] == case["expected"]


@pytest.mark.parametrize("case", FIXTURE["invalid"], ids=[c["name"] for c in FIXTURE["invalid"]])
def test_conformance_invalid(case):
    with pytest.raises(FilterError) as caught:
        validate_filter(case["filter"])
    assert list(caught.value.path) == case["path"]
    assert isinstance(caught.value, ValueError)
    assert format_path(case["path"]) in str(caught.value)


def test_fixture_is_current():
    """conformance/filters.json is what tools/make_conformance.py writes (its cases are hand-written)."""
    if not FIXTURE["cases"]:
        pytest.skip("conformance/filters.json is not available")
    expected = json.dumps(conformance_tool().build_filters(), indent=2, ensure_ascii=True) + "\n"
    assert json.dumps(FIXTURE, indent=2, ensure_ascii=True) + "\n" == expected


def test_limits_match_the_fixture():
    from breadbowl_embed import filters
    if "limits" not in FIXTURE:
        pytest.skip("conformance/filters.json is not available")
    assert FIXTURE["limits"] == {"max_depth": filters.MAX_DEPTH, "max_conditions": filters.MAX_CONDITIONS,
                                 "max_values": filters.MAX_LIST_VALUES, "max_string_length": filters.MAX_STRING_LENGTH}


def test_python_specific_values():
    # NaN and infinity cannot be written in JSON; the API requires finite numbers.
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(FilterError, match="finite"):
            Filter({"field": "x", "op": "eq", "value": bad})
        with pytest.raises(FilterError):
            Filter({"field": "x", "op": "gt", "value": bad})
    # Tuples are accepted where JSON has arrays.
    assert Filter({"and": ({"field": "x", "op": "in", "value": (1, 2)},)}).matches({"x": 2.0})
    # Null and non-scalar metadata values: null counts as missing; arrays and objects match no
    # eq/in/range condition (so ne/nin match) but the field exists.
    assert Filter({"field": "x", "op": "exists", "value": False}).matches({"x": None})
    assert Filter({"field": "x", "op": "ne", "value": 1}).matches({"x": None})
    assert Filter({"field": "x", "op": "exists", "value": True}).matches({"x": [1]})
    assert not Filter({"field": "x", "op": "eq", "value": 1}).matches({"x": [1]})
    assert Filter({"field": "x", "op": "nin", "value": [1]}).matches({"x": {"y": 1}})
    assert not Filter({"field": "x", "op": "gte", "value": 0}).matches({"x": True})
    assert Filter({"field": "x", "op": "gte", "value": 0}).matches({"x": 10 ** 30})


def test_filter_object():
    spec = {"and": [{"field": "source", "op": "eq", "value": "docs"}, {"not": {"field": "y", "op": "lt", "value": 3}}]}
    compiled = Filter(spec)
    assert compiled.conditions == 2 and compiled.depth == 2
    assert compiled.to_dict() == spec and compiled.to_dict() is not spec
    assert Filter(compiled).spec == spec
    spec["and"].append("mutated")  # the Filter keeps its own copy
    assert compiled.matches({"source": "docs", "y": 4}) and not compiled({"source": "docs", "y": 1})
    with pytest.raises(TypeError):
        compiled.matches([("source", "docs")])
    assert Filter({"field": "a", "op": "eq", "value": 1}, max_conditions=1).conditions == 1
    with pytest.raises(FilterError, match="at most 1 conditions"):
        Filter({"or": [{"field": "a", "op": "eq", "value": 1}] * 2}, max_conditions=1)
    with pytest.raises(FilterError, match="nest at most 1 deep"):
        Filter({"not": {"not": {"field": "a", "op": "eq", "value": 1}}}, max_depth=1)


def test_error_messages_name_the_path():
    with pytest.raises(ValueError, match=r"filter\.and\[1\]\.op: unknown operator 'like'"):
        Filter({"and": [{"field": "a", "op": "eq", "value": 1}, {"field": "a", "op": "like", "value": "x"}]})
    with pytest.raises(ValueError, match=r"^Invalid filter at filter: "):
        Filter(None)
