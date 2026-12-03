"""What stored vectors mean, and the id that says whether two sets of vectors are comparable.

A `Representation` is the BreadBowl Embed API's `Representation` object, computed by the library:
the model's representation id (weights, encoding configuration and compute dtype), the dtype
vectors are stored in, the slot schema, the normalisation of each slot type and the dimensions.
Two vectors are comparable only if their representation ids are equal, so vectors computed with
the library can be sent to a hosted index (and hosted vectors used locally) exactly when
`Representation.id` equals the index's `representation.id`.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
import re

from .config import canonical_json, fingerprint

REPRESENTATION_FORMAT = "breadbowl_representation_v1"
SLOT_SCHEMA_VERSION = 1
# Dtypes the library (and the API's tensors) store slot vectors in.
STORED_DTYPES = ("float16", "float32")
# The hosted service computes in bfloat16 and stores float16.
HOSTED_COMPUTE_DTYPE = "bfloat16"
HOSTED_STORED_DTYPE = "float16"

_HEX64 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"sha256:[0-9a-f]{64}")
_FIELD_ORDER = ("id", "model_representation_id", "compute_dtype", "stored_dtype", "slot_schema_version",
                "routing_normalization", "value_normalization", "dimensions")


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


@dataclass(frozen=True)
class Dimensions:
    """Slot count and widths of a representation (the API's `ModelDimensions`)."""
    slots: int
    routing_dim: int
    value_dim: int
    attention_heads: int

    def __post_init__(self):
        for item in dataclass_fields(self):
            _positive_int(getattr(self, item.name), f"dimensions.{item.name}")

    def to_dict(self) -> dict:
        return {"slots": self.slots, "routing_dim": self.routing_dim, "value_dim": self.value_dim,
                "attention_heads": self.attention_heads}

    @classmethod
    def from_dict(cls, value: Mapping) -> Dimensions:
        if not isinstance(value, Mapping):
            raise ValueError("dimensions must be an object.")
        names = {item.name for item in dataclass_fields(cls)}
        if set(value) != names:
            raise ValueError(f"dimensions needs exactly the keys {sorted(names)}, got {sorted(value)}.")
        return cls(**{name: value[name] for name in names})


@dataclass(frozen=True, kw_only=True)
class Representation:
    """Everything stored vectors depend on; `id` is the API's `Representation.id`.

    model_representation_id: `BreadBowl.representation_id` (weights, encoding configuration and
        compute dtype); library `Embeddings` carry it as `representation_id`.
    compute_dtype:   the dtype the model computed in ("bfloat16" on the hosted service).
    stored_dtype:    the dtype vectors are stored in ("float16" on the hosted service).
    dimensions:      a `Dimensions` (or a mapping with its four keys).
    """
    model_representation_id: str
    compute_dtype: str
    stored_dtype: str
    slot_schema_version: int = SLOT_SCHEMA_VERSION
    routing_normalization: str = "l2"
    value_normalization: str = "none"
    dimensions: Dimensions

    def __post_init__(self):
        if not isinstance(self.dimensions, Dimensions):
            object.__setattr__(self, "dimensions", Dimensions.from_dict(self.dimensions))
        if not isinstance(self.model_representation_id, str) or not _HEX64.fullmatch(self.model_representation_id):
            raise ValueError("model_representation_id must be 64 lowercase hexadecimal characters "
                             "(BreadBowl.representation_id).")
        for name in ("compute_dtype", "stored_dtype", "routing_normalization", "value_normalization"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string.")
        _positive_int(self.slot_schema_version, "slot_schema_version")

    # ---- identity ---------------------------------------------------------------------------
    def id_fields(self) -> dict:
        """The object hashed into `id` (the contract's formula), including its "format"."""
        return {"format": REPRESENTATION_FORMAT, "model_representation_id": self.model_representation_id,
                "compute_dtype": self.compute_dtype, "stored_dtype": self.stored_dtype,
                "slot_schema_version": self.slot_schema_version,
                "routing_normalization": self.routing_normalization,
                "value_normalization": self.value_normalization, "dimensions": self.dimensions.to_dict()}

    def canonical_json(self) -> str:
        """Sorted keys, no whitespace, non-ASCII escaped: the bytes `id` is the SHA-256 of."""
        return canonical_json(self.id_fields())

    @property
    def id(self) -> str:
        return "sha256:" + fingerprint(self.id_fields())

    # ---- the API's object -------------------------------------------------------------------
    def to_dict(self) -> dict:
        """The API's `Representation` object, with `id`."""
        out = {k: v for k, v in self.id_fields().items() if k != "format"}
        out["id"] = self.id
        return {k: out[k] for k in _FIELD_ORDER}

    @classmethod
    def from_dict(cls, value: Mapping) -> Representation:
        """Parse an API `Representation` object (or the `fields` of a conformance case).

        Unknown keys are rejected. When `id` is present it must equal the id these fields hash
        to, so a tampered or mistyped representation is caught before vectors are mixed.
        """
        if not isinstance(value, Mapping):
            raise ValueError("A representation must be an object.")
        allowed = set(_FIELD_ORDER) | {"format"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"Unknown representation fields: {unknown}.")
        if "format" in value and value["format"] != REPRESENTATION_FORMAT:
            raise ValueError(f"Unsupported representation format {value['format']!r}; "
                             f"expected {REPRESENTATION_FORMAT!r}.")
        required = [k for k in _FIELD_ORDER if k != "id"]
        missing = [k for k in required if k not in value]
        if missing:
            raise ValueError(f"Representation is missing {missing}.")
        representation = cls(**{k: value[k] for k in required})
        claimed = value.get("id")
        if claimed is not None:
            if not isinstance(claimed, str) or not _ID.fullmatch(claimed):
                raise ValueError("Representation id must look like 'sha256:<64 hex characters>'.")
            if claimed != representation.id:
                raise ValueError(f"Representation id {claimed} does not match its fields "
                                 f"(they hash to {representation.id}).")
        return representation

    def with_stored_dtype(self, stored_dtype: str) -> Representation:
        """The same vectors stored as `stored_dtype` (a different representation id)."""
        return replace(self, stored_dtype=stored_dtype)

    # ---- from a loaded model ----------------------------------------------------------------
    @classmethod
    def for_model(cls, model, stored_dtype: str = "float16") -> Representation:
        """The representation of `model`'s vectors when stored as `stored_dtype`.

        stored_dtype is "float16" (what the hosted service and an Index(storage="float16")
        store) or "float32". For a model loaded with its native dtypes (dtype=None) the compute
        dtype is the parameters' dtype ("float32" for v1.3), as the hosted worker reports it.
        """
        if stored_dtype not in STORED_DTYPES:
            raise ValueError(f"stored_dtype must be one of {STORED_DTYPES}, got {stored_dtype!r}.")
        info = model.info()
        config = model.config
        if config.get("routing_normalized") is not True or config.get("value_normalized") is not False:
            raise ValueError("Only L2-normalised routing slots with raw value slots have a v1 representation.")
        architecture = info["architecture"]
        return cls(model_representation_id=model.representation_id, compute_dtype=_compute_dtype(info),
                   stored_dtype=stored_dtype, dimensions=Dimensions(
                       slots=architecture["slots"], routing_dim=architecture["d_k"],
                       value_dim=architecture["d_v"], attention_heads=architecture["slot_heads"]))

    @classmethod
    def hosted(cls, model) -> Representation:
        """The hosted service's representation for this model: bfloat16 compute, float16 storage.

        Vectors from `model` are interchangeable with a hosted index's only if this id equals the
        index's `representation.id`; that needs the model loaded with
        `BreadBowl.from_pretrained(..., dtype="bfloat16")`.
        """
        if model.compute_dtype != HOSTED_COMPUTE_DTYPE:
            raise ValueError(
                f"The hosted service computes in {HOSTED_COMPUTE_DTYPE}, but this model was loaded with compute "
                f"dtype {model.compute_dtype!r}, so its vectors are a different representation. Load it with "
                f"BreadBowl.from_pretrained(..., dtype=\"{HOSTED_COMPUTE_DTYPE}\") (compute_dtype "
                f"\"{HOSTED_COMPUTE_DTYPE}\") to compute vectors that a hosted index accepts.")
        return cls.for_model(model, stored_dtype=HOSTED_STORED_DTYPE)


def _compute_dtype(info: dict) -> str:
    """A model's compute dtype as the API reports it: a native load reports its parameter dtype."""
    if info["compute_dtype"] != "native":
        return info["compute_dtype"]
    dtypes = info["parameter_dtypes"]
    return dtypes[0] if len(dtypes) == 1 else "mixed:" + "+".join(dtypes)
