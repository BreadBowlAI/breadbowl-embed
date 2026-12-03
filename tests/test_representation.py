"""breadbowl_embed.Representation: the API's representation id, computed by the library."""
import hashlib
import json
from pathlib import Path

import pytest
from conftest import read_conformance

from breadbowl_embed import BreadBowl, Dimensions, Index, Representation
from breadbowl_embed.representation import REPRESENTATION_FORMAT

CONFORMANCE = read_conformance("representation_ids.json") or {"cases": []}
# The hosted v1.3 representation (the first conformance case), written out for when the shared
# fixtures are not shipped.
HOSTED = {"fields": {"format": "breadbowl_representation_v1",
                     "model_representation_id": "a3a28d3a58c1cfca4443dbee40d004cb3d1199a1a74661e6430c469e8ad4c316",
                     "compute_dtype": "bfloat16", "stored_dtype": "float16", "slot_schema_version": 1,
                     "routing_normalization": "l2", "value_normalization": "none",
                     "dimensions": {"slots": 16, "routing_dim": 256, "value_dim": 256, "attention_heads": 4}},
          "id": "sha256:93153068f8158c80d43e99ec2861fc54cac5e47976e6cd85d79ab729a090db97"}
HOSTED_FLOAT32_STORAGE = "sha256:39d96998bb8798ae92d34b6a69ab23405a72ffe5a9def9b34641ed1b87c75126"


@pytest.mark.parametrize("case", CONFORMANCE["cases"], ids=[c["name"] for c in CONFORMANCE["cases"]])
def test_conformance_cases(case):
    representation = Representation.from_dict(case["fields"])
    assert representation.canonical_json() == case["canonical_json"]
    assert representation.id == case["id"]
    assert representation.id == "sha256:" + hashlib.sha256(case["canonical_json"].encode()).hexdigest()
    assert representation.id_fields() == case["fields"]
    fields = {k: v for k, v in case["fields"].items() if k != "format"}
    assert Representation(**fields).id == case["id"]  # the dataclass, built from keywords


def test_api_object_round_trip_and_id_check():
    representation = Representation.from_dict(HOSTED["fields"])
    data = representation.to_dict()
    assert list(data) == ["id", "model_representation_id", "compute_dtype", "stored_dtype", "slot_schema_version",
                          "routing_normalization", "value_normalization", "dimensions"]
    assert data["id"] == HOSTED["id"] and "format" not in data
    assert Representation.from_dict(data) == representation
    assert Representation.from_dict(json.loads(json.dumps(data))) == representation
    with pytest.raises(ValueError, match="does not match its fields"):
        Representation.from_dict({**data, "stored_dtype": "float32"})
    with pytest.raises(ValueError, match="sha256"):
        Representation.from_dict({**data, "id": "93153068"})
    with pytest.raises(ValueError, match="Unknown representation fields"):
        Representation.from_dict({**data, "kind": "slot-embedding"})
    with pytest.raises(ValueError, match="missing"):
        Representation.from_dict({k: v for k, v in data.items() if k != "dimensions"})
    with pytest.raises(ValueError, match="format"):
        Representation.from_dict({**HOSTED["fields"], "format": "breadbowl_representation_v2"})
    with pytest.raises(TypeError):
        Representation.from_dict([("id", HOSTED["id"])])
    with pytest.raises(TypeError):
        Dimensions.from_dict([16, 256, 256, 4])
    assert representation.with_stored_dtype("float32").id == HOSTED_FLOAT32_STORAGE
    assert hash(representation) == hash(Representation.from_dict(data))


def test_field_validation():
    base = {k: v for k, v in HOSTED["fields"].items() if k != "format"}
    for change in ({"model_representation_id": "sha256:" + "a" * 64}, {"model_representation_id": "A" * 64},
                   {"compute_dtype": ""}, {"stored_dtype": None}, {"slot_schema_version": 0},
                   {"slot_schema_version": True}, {"dimensions": {"slots": 16}},
                   {"dimensions": {**base["dimensions"], "slots": 0}}):
        with pytest.raises(ValueError):
            Representation(**{**base, **change})
    assert isinstance(Representation(**base).dimensions, Dimensions)


def _release(tmp_path, tiny_model) -> Path:
    tiny_model.save_pretrained(tmp_path / "release")
    return tmp_path / "release"


def test_for_model_and_hosted(tmp_path, tiny_model):
    release = _release(tmp_path, tiny_model)
    model = BreadBowl.from_pretrained(release, dtype="bfloat16")
    representation = model.representation()
    assert representation.model_representation_id == model.representation_id
    assert (representation.compute_dtype, representation.stored_dtype) == ("bfloat16", "float16")
    assert representation.dimensions == Dimensions(slots=3, routing_dim=8, value_dim=8, attention_heads=2)
    assert (representation.slot_schema_version, representation.routing_normalization,
            representation.value_normalization) == (1, "l2", "none")
    assert Representation.hosted(model) == representation
    assert model.representation("float32") == Representation.for_model(model, stored_dtype="float32")
    assert model.representation("float32").id != representation.id
    with pytest.raises(ValueError, match="stored_dtype"):
        model.representation("int8")
    # The model id covers the compute dtype, so other dtypes are other representations.
    float32 = BreadBowl.from_pretrained(release, dtype="float32")
    assert float32.representation().model_representation_id != representation.model_representation_id
    with pytest.raises(ValueError, match=r'dtype="bfloat16"'):
        Representation.hosted(float32)
    # A native load reports the parameters' dtype, as the hosted worker does.
    native = BreadBowl.from_pretrained(release)
    assert native.representation().compute_dtype == "float32"
    assert native.representation().id == Representation(
        model_representation_id=native.representation_id, compute_dtype="float32", stored_dtype="float16",
        dimensions={"slots": 3, "routing_dim": 8, "value_dim": 8, "attention_heads": 2}).id


def test_index_reports_and_keeps_its_representation(tmp_path, tiny_model):
    model = BreadBowl.from_pretrained(_release(tmp_path, tiny_model), dtype="bfloat16")
    documents = model.encode_documents(["cats land", "fish water"])
    for storage in ("float16", "float32"):
        index = model.index(documents, ids=["a", "b"], storage=storage)
        assert index.representation == model.representation(storage)
        assert index.describe()["representation"]["id"] == model.representation(storage).id
        index.save(tmp_path / storage)
        manifest = json.loads((tmp_path / storage / "index.json").read_text())
        assert manifest["representation_spec"]["id"] == model.representation(storage).id
        assert Index.load(tmp_path / storage).representation == model.representation(storage)
    int8 = model.index(documents, ids=["a", "b"], storage="int8")
    assert int8.representation is None and int8.describe()["representation"] is None
    # Indexes without a model know only the model's id; load_index fills the rest in.
    plain = Index(documents, ["a", "b"], storage="float16")
    assert plain.representation is None
    plain.save(tmp_path / "plain")
    assert "representation_spec" not in json.loads((tmp_path / "plain/index.json").read_text())
    assert Index.load(tmp_path / "plain").representation is None
    assert model.load_index(tmp_path / "plain").representation == model.representation("float16")
    plain.representation = model.representation("float32")  # any stored dtype: the index's storage wins
    assert plain.representation == model.representation("float16")
    other = BreadBowl.from_pretrained(tmp_path / "release", dtype="float32")
    with pytest.raises(ValueError, match="another model"):
        plain.representation = other.representation()
    with pytest.raises(TypeError):
        plain.representation = model.representation().to_dict()


def test_tampered_recorded_representation_is_refused(tmp_path, tiny_model):
    model = BreadBowl.from_pretrained(_release(tmp_path, tiny_model), dtype="bfloat16")
    index = model.index(model.encode_documents(["cats"]), ids=["a"], storage="float16")
    index.save(tmp_path / "index")
    path = tmp_path / "index/index.json"
    manifest = json.loads(path.read_text())
    manifest["representation_spec"]["compute_dtype"] = "float32"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match its fields"):
        Index.load(tmp_path / "index")


def test_format_constant_and_hosted_case_match_the_fixture():
    assert REPRESENTATION_FORMAT == HOSTED["fields"]["format"]
    if CONFORMANCE["cases"]:
        assert CONFORMANCE["cases"][0]["fields"] == HOSTED["fields"] and CONFORMANCE["cases"][0]["id"] == HOSTED["id"]
        assert CONFORMANCE["cases"][3]["id"] == HOSTED_FLOAT32_STORAGE
