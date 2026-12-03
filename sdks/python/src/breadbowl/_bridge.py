"""The bridge to the open-source ``breadbowl-embed`` library.

* ``EncodeResponse.to_embeddings()`` turns hosted vectors into library ``Embeddings``.
* Searches and upserts accept vectors computed locally (library ``Embeddings``, numpy arrays,
  torch tensors or anything with ``.routing``/``.value``) together with an explicit
  representation id (a ``sha256:…`` string, or any object with an ``.id`` attribute such as
  ``breadbowl_embed.Representation`` from library 0.3).

Nothing here imports numpy, torch or the library at import time.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ._errors import BreadBowlError
from ._tensor import Tensor
from ._utils import REPRESENTATION_ID

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    from ._models import EncodeResponse

__all__ = [
    "representation_id_of",
    "query_vectors",
    "document_chunks",
    "item_chunks",
    "encode_response_to_embeddings",
    "stack_slots",
]

_BARE_HASH = re.compile(r"^[0-9a-f]{64}$")
SLOT_AXES = ("slot", "dim")
L2_TOLERANCE = 1e-2  # the contract's tolerance for routing-slot norms


def _require_embed() -> tuple[Any, Any]:
    try:
        import breadbowl_embed
        import torch
    except ImportError as exc:
        raise ImportError(
            'The library bridge needs the open-source library: pip install "breadbowl[embed]"'
        ) from exc
    return breadbowl_embed, torch


# ---------------------------------------------------------------------------- representation ids


def representation_id_of(value: Any) -> str:
    """A ``sha256:…`` representation id from a string or an object with an ``.id`` attribute
    (``breadbowl_embed.Representation``, ``breadbowl.Representation``)."""
    rid = value if isinstance(value, str) else getattr(value, "id", None)
    if not isinstance(rid, str):
        raise TypeError(
            "representation_id must be a 'sha256:…' string or an object with an .id attribute, such as "
            f"breadbowl_embed.Representation or index.representation; got {type(value).__name__}"
        )
    if not REPRESENTATION_ID.match(rid):
        if _BARE_HASH.match(rid):
            raise ValueError(
                f"{rid!r} looks like a model_representation_id (the library's BreadBowl.representation_id). "
                "Pass the index's representation id instead: index.representation.id, or "
                "breadbowl_embed.Representation.hosted(model).id"
            )
        raise ValueError(f"representation_id must be 'sha256:' and 64 hex digits, got {rid!r}")
    return rid


def check_same_model(vectors: Any, representation: Any) -> None:
    """When both sides say which model computed them, they must agree (library ``Embeddings``
    carry ``representation_id`` = the model representation id; library 0.3's
    ``Representation`` has ``model_representation_id``)."""
    mine = getattr(vectors, "representation_id", None)
    theirs = getattr(representation, "model_representation_id", None)
    if isinstance(mine, str) and isinstance(theirs, str) and _BARE_HASH.match(mine) and mine != theirs:
        raise ValueError(
            f"these vectors were computed by model representation {mine}, but representation_id "
            f"describes {theirs}; they are not comparable"
        )


# ---------------------------------------------------------------------------- array plumbing


def _parts(vectors: Any) -> tuple[Any, Any]:
    if isinstance(vectors, Mapping):
        try:
            return vectors["routing"], vectors["value"]
        except KeyError:
            raise TypeError("vectors mapping needs 'routing' and 'value'") from None
    if isinstance(vectors, tuple) and len(vectors) == 2:
        return vectors[0], vectors[1]
    if hasattr(vectors, "routing") and hasattr(vectors, "value"):
        return vectors.routing, vectors.value
    raise TypeError(
        "vectors must have .routing and .value (breadbowl_embed.Embeddings, breadbowl.SlotVectors), "
        f"be a (routing, value) tuple or a mapping with those keys; got {type(vectors).__name__}"
    )


def _ndim(x: Any) -> int:
    nd = getattr(x, "ndim", None)
    if isinstance(nd, int):
        return nd
    depth = 0
    while isinstance(x, (list, tuple)):
        depth += 1
        x = x[0] if x else None
    return depth


def _length(x: Any) -> int:
    shape = getattr(x, "shape", None)
    if shape is not None:
        return int(shape[0])
    return len(x)


def _check_l2(tensor: Tensor, where: str) -> None:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - the server checks it anyway
        return
    norms = np.linalg.norm(tensor.to_numpy("float32"), axis=-1)
    worst = float(np.max(np.abs(norms - 1.0))) if norms.size else 0.0
    if worst > L2_TOLERANCE:
        raise ValueError(
            f"{where}: routing slots must be L2-normalized (a row's norm is off by {worst:.3g}); "
            "use the library's routing vectors as they are"
        )


def _slot_tensors(routing: Any, value: Any, dtype: str, where: str) -> tuple[Tensor, Tensor]:
    r = Tensor.from_array(routing, axes=SLOT_AXES, dtype=dtype)
    v = Tensor.from_array(value, axes=SLOT_AXES, dtype=dtype)
    if r.shape[0] != v.shape[0]:
        raise ValueError(f"{where}: routing has {r.shape[0]} slots but value has {v.shape[0]}")
    _check_l2(r, where)
    return r, v


def query_vectors(vectors: Any, representation_id: Any, *, dtype: str = "float16") -> dict[str, Any]:
    """The contract's ``QueryVectors`` for one query: ``[slots, dim]`` arrays, or a batch of one."""
    rid = representation_id_of(representation_id)
    check_same_model(vectors, representation_id)
    routing, value = _parts(vectors)
    if _ndim(routing) == 3:
        if _length(routing) != 1 or _length(value) != 1:
            raise ValueError(f"a search takes one query; these vectors hold {_length(routing)}")
        routing, value = routing[0], value[0]
    if _ndim(routing) != 2 or _ndim(value) != 2:
        raise ValueError("query vectors must have shape [slots, dim] (or [1, slots, dim])")
    r, v = _slot_tensors(routing, value, dtype, "query")
    return {"routing": r.to_dict(), "value": v.to_dict(), "representation_id": rid}


def _chunk(
    routing: Any, value: Any, *, dtype: str, where: str, offsets: Any = None, token_count: Any = None
) -> dict[str, Any]:
    r, v = _slot_tensors(routing, value, dtype, where)
    chunk: dict[str, Any] = {"routing": r.to_dict(), "value": v.to_dict()}
    if offsets is not None:
        start, end = offsets
        chunk["char_start"], chunk["char_end"] = int(start), int(end)
    if token_count is not None:
        chunk["token_count"] = int(token_count)
    return chunk


def document_chunks(
    vectors: Any,
    *,
    offsets: Sequence[Any] | None = None,
    token_counts: Sequence[int] | None = None,
    dtype: str = "float16",
    where: str = "document",
) -> list[dict[str, Any]]:
    """``PrecomputedChunk``s of one document from ``[chunks, slots, dim]`` vectors (a
    ``[slots, dim]`` pair is one chunk)."""
    routing, value = _parts(vectors)
    if _ndim(routing) == 2:
        routing, value = [routing], [value]
    n = _length(routing)
    if _length(value) != n:
        raise ValueError(f"{where}: {n} routing chunks but {_length(value)} value chunks")
    if offsets is not None and len(offsets) != n:
        raise ValueError(f"{where}: {len(offsets)} offsets for {n} chunks")
    if token_counts is not None and len(token_counts) != n:
        raise ValueError(f"{where}: {len(token_counts)} token counts for {n} chunks")
    return [
        _chunk(
            routing[i],
            value[i],
            dtype=dtype,
            where=f"{where} chunk {i}",
            offsets=offsets[i] if offsets is not None else None,
            token_count=token_counts[i] if token_counts is not None else None,
        )
        for i in range(n)
    ]


def item_chunks(vectors: Any, count: int, *, dtype: str = "float16") -> list[dict[str, Any]]:
    """One ``PrecomputedChunk`` per item of ``[items, slots, dim]`` vectors."""
    routing, value = _parts(vectors)
    if _ndim(routing) != 3 or _ndim(value) != 3:
        raise ValueError("vectors must have shape [documents, slots, dim]")
    if _length(routing) != count or _length(value) != count:
        raise ValueError(f"{count} documents but vectors for {_length(routing)}")
    return [_chunk(routing[i], value[i], dtype=dtype, where=f"document {i}") for i in range(count)]


def convert_chunk(chunk: Mapping[str, Any], *, dtype: str, where: str) -> dict[str, Any]:
    """A caller's chunk whose ``routing``/``value`` may be arrays or tensors, as contract JSON."""
    out = dict(chunk)
    routing, value = out.get("routing"), out.get("value")
    if routing is None or value is None:
        raise ValueError(f"{where}: a precomputed chunk needs routing and value")
    if _is_wire_tensor(routing) and _is_wire_tensor(value):
        return out
    out.update(_chunk(routing, value, dtype=dtype, where=where))
    return out


def _is_wire_tensor(x: Any) -> bool:
    return isinstance(x, Mapping) and "encoding" in x and "data" in x


# ---------------------------------------------------------------------------- hosted -> library


def stack_slots(response: EncodeResponse, dtype: str = "float32") -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    routing, value = [], []
    for item in response.data:
        if item.routing is None or item.value is None:
            raise ValueError('encode with include=["routing", "value"] to get both slot tensors')
        routing.append(item.routing.to_numpy(dtype))
        value.append(item.value.to_numpy(dtype))
    return np.stack(routing), np.stack(value)


def encode_response_to_embeddings(response: EncodeResponse, model_representation_id: str) -> Any:
    embed, torch = _require_embed()
    routing, value = stack_slots(response, "float32")
    extras: dict[str, Any] = {}
    if response.data and all(item.attention is not None for item in response.data):
        extras["attention"] = tuple(
            torch.from_numpy(item.attention.to_numpy("float32"))  # type: ignore[union-attr]
            for item in response.data
        )
    return embed.Embeddings(
        torch.from_numpy(routing),
        torch.from_numpy(value),
        model_representation_id,
        response.input_type,
        **extras,
    )


def _cached_mrid(response: EncodeResponse) -> tuple[Any, str | None]:
    client = getattr(response, "_client", None)
    if client is None:
        raise BreadBowlError(
            "this response is not bound to a client; pass model_representation_id=... "
            "(the model's representation.model_representation_id)"
        )
    rep = client._representations.get(response.model.representation_id)
    return client, (rep.model_representation_id if rep is not None else None)


def _from_model(response: EncodeResponse, model: Any) -> str:
    rep = model.representation
    if rep.id != response.model.representation_id:
        raise BreadBowlError(
            f"model {model.id} is now served with representation {rep.id}, but these vectors have "
            f"{response.model.representation_id}; pass model_representation_id explicitly"
        )
    mrid: str = rep.model_representation_id
    return mrid


def model_representation_id_for(response: EncodeResponse) -> str:
    client, mrid = _cached_mrid(response)
    if mrid is not None:
        return mrid
    if getattr(client, "_is_async", False):
        raise BreadBowlError(
            "with AsyncBreadBowl use `await response.ato_embeddings()` (or pass model_representation_id=...)"
        )
    return _from_model(response, client.models.get(response.model.id))


async def amodel_representation_id_for(response: EncodeResponse) -> str:
    client, mrid = _cached_mrid(response)
    if mrid is not None:
        return mrid
    if getattr(client, "_is_async", False):
        model = await client.models.get(response.model.id)
    else:
        model = client.models.get(response.model.id)
    return _from_model(response, model)
