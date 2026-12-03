"""Model families: how a release's architecture is built, keyed by its architecture name.

A release's `config.json` names its architecture (`release.architecture`, e.g.
"qkv-slot-encoder"). `BreadBowl.from_pretrained` and `BreadBowlTokenizer.from_pretrained` look the
name up here, so a new family loads through the same calls without changing callers. Releases
written before the name was recorded (schema 1) are "qkv-slot-encoder".

A family supplies two functions of the release config and its directory:
  build(config, root)          -> (network, tokenizer): the network without its weights (they are
                                  loaded and verified by the caller) and the configured tokenizer.
  load_tokenizer(config, root) -> the same tokenizer, without building the network.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ARCHITECTURE_NAME


class UnknownArchitectureError(ValueError):
    """A release names an architecture no registered family builds."""


@dataclass(frozen=True)
class ModelFamily:
    """How to build the models of one architecture.

    architecture: the release's `release.architecture` name.
    kind:         what the models produce, as the API's `Model.kind` ("slot-embedding").
    build:        (config, root) -> (torch.nn.Module without weights, tokenizer).
    load_tokenizer: (config, root) -> tokenizer, configured exactly as `build` configures it.
    """
    architecture: str
    kind: str
    build: Callable[[dict, Path], tuple[Any, Any]]
    load_tokenizer: Callable[[dict, Path], Any]
    description: str = ""

    def __post_init__(self):
        if not isinstance(self.architecture, str) or not self.architecture:
            raise ValueError("A model family needs an architecture name.")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("A model family needs a kind.")
        if not callable(self.build) or not callable(self.load_tokenizer):
            raise TypeError("build and load_tokenizer must be callables.")


_FAMILIES: dict[str, ModelFamily] = {}


def register_family(family: ModelFamily, *, replace: bool = False) -> None:
    """Make `family` loadable by `from_pretrained`; refuses to shadow a registered name."""
    if not isinstance(family, ModelFamily):
        raise TypeError("register_family expects a ModelFamily.")
    if family.architecture in _FAMILIES and not replace:
        raise ValueError(f"A family for architecture {family.architecture!r} is already registered; "
                         "pass replace=True to override it.")
    _FAMILIES[family.architecture] = family


def unregister_family(architecture: str) -> None:
    """Remove a registered family (for tests and plugins); unknown names raise KeyError."""
    del _FAMILIES[architecture]


def available_families() -> tuple[str, ...]:
    """Registered architecture names, sorted."""
    return tuple(sorted(_FAMILIES))


def architecture_of(config: dict) -> str:
    """The architecture a release config declares (schema-1 releases predate the field)."""
    release = config.get("release")
    if isinstance(release, dict) and release.get("architecture") is not None:
        return release["architecture"]
    return ARCHITECTURE_NAME


def get_family(architecture: str) -> ModelFamily:
    """The family registered for `architecture`, or UnknownArchitectureError naming what is known."""
    family = _FAMILIES.get(architecture)
    if family is None:
        from ._version import __version__
        known = ", ".join(available_families()) or "none"
        raise UnknownArchitectureError(
            f"This release declares architecture {architecture!r} (config.json release.architecture), which "
            f"breadbowl-embed {__version__} cannot load; it knows: {known}. Upgrade breadbowl-embed, or register "
            "a family for it with breadbowl_embed.families.register_family().")
    return family


def family_for(config: dict) -> ModelFamily:
    return get_family(architecture_of(config))


# ---- qkv-slot-encoder (v1.2-preview, v1.3) ----------------------------------------------------
def _qkv_build(config: dict, root: Path):
    from .architecture import QKVRetriever
    return QKVRetriever.from_config(
        config["architecture"], train_config=config.get("inference_setup", {}), backbone_init="config",
        backbone_source_override=str(root / "backbone"), tokenizer_source_override=str(root / "tokenizer"),
        local_files_only_override=True, enable_gradient_checkpointing=False)


def _qkv_tokenizer(config: dict, root: Path):
    """The tokenizer `_qkv_build` returns, without the network.

    Mirrors QKVRetriever.from_config with a tokenizer override (local files, no revision) and
    the tokenizer half of configure_tokenizer_and_model: a missing pad token falls back to EOS,
    and a JEPA sentinel stage registers its sentinel as an additional special token.
    """
    from transformers import AutoTokenizer

    from .architecture import resolve_jepa_sentinel_token
    backbone = config["architecture"]["backbone"]
    tokenizer = AutoTokenizer.from_pretrained(str(root / "tokenizer"),
                                              trust_remote_code=backbone.get("trust_remote_code", False),
                                              local_files_only=True, revision=None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    sentinel = resolve_jepa_sentinel_token(config.get("inference_setup", {}))
    if sentinel is not None:
        tokenizer.add_special_tokens({"additional_special_tokens": [sentinel]})
        if tokenizer.convert_tokens_to_ids(sentinel) is None:  # pragma: no cover - as the model builder
            raise ValueError(f"Failed to register JEPA sentinel token {sentinel!r} in the tokenizer.")
    return tokenizer


QKV_SLOT_ENCODER = ModelFamily(
    architecture=ARCHITECTURE_NAME, kind="slot-embedding", build=_qkv_build, load_tokenizer=_qkv_tokenizer,
    description="Causal-LM backbone with learned slot queries: 16 L2-normalised routing slots and 16 raw "
                "value slots per text (BreadBowl v1.2-preview, v1.3).")
register_family(QKV_SLOT_ENCODER)
