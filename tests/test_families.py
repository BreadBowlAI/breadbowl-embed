"""breadbowl_embed.families: from_pretrained dispatches on the release's architecture name."""
import json

import pytest
import torch

from breadbowl_embed import BreadBowl, BreadBowlTokenizer, ModelFamily, UnknownArchitectureError, register_family
from breadbowl_embed.config import ARCHITECTURE_NAME
from breadbowl_embed.families import (QKV_SLOT_ENCODER, architecture_of, available_families, get_family,
                                      unregister_family)
from breadbowl_embed.model import write_manifest


def _set_architecture(root, name):
    config = json.loads((root / "config.json").read_text())
    config["schema_version"] = 2
    config["release"] = {"architecture": name, "license": "Apache-2.0", "weights_sha256": None,
                         "huggingface": {"repository": None, "revision": None}}
    (root / "config.json").write_text(json.dumps(config))
    write_manifest(root, config)


def test_registry_contents_and_lookup():
    assert ARCHITECTURE_NAME == "qkv-slot-encoder"
    assert ARCHITECTURE_NAME in available_families()
    family = get_family(ARCHITECTURE_NAME)
    assert family is QKV_SLOT_ENCODER and family.kind == "slot-embedding"
    assert architecture_of({"schema_version": 1}) == ARCHITECTURE_NAME  # schema 1 predates the name
    assert architecture_of({"release": {"architecture": "x"}}) == "x"
    with pytest.raises(UnknownArchitectureError, match="'nope'.*knows: qkv-slot-encoder"):
        get_family("nope")
    with pytest.raises(ValueError, match="already registered"):
        register_family(QKV_SLOT_ENCODER)
    with pytest.raises(TypeError):
        register_family("qkv-slot-encoder")
    with pytest.raises(ValueError):
        ModelFamily(architecture="", kind="slot-embedding", build=print, load_tokenizer=print)


def test_unknown_architecture_is_a_clear_error(tmp_path, tiny_model):
    tiny_model.save_pretrained(tmp_path / "release")
    _set_architecture(tmp_path / "release", "qkv-slot-encoder-v9")
    with pytest.raises(UnknownArchitectureError, match="qkv-slot-encoder-v9.*Upgrade breadbowl-embed"):
        BreadBowl.from_pretrained(tmp_path / "release")
    with pytest.raises(ValueError, match="qkv-slot-encoder-v9"):
        BreadBowlTokenizer.from_pretrained(tmp_path / "release")


def test_a_registered_family_loads_through_from_pretrained(tmp_path, tiny_model):
    """A new architecture plugs in without changing callers; weights are still loaded and verified."""
    tiny_model.save_pretrained(tmp_path / "release")
    _set_architecture(tmp_path / "release", "test-family")
    calls = []

    def build(config, root):
        calls.append(("build", root))
        return QKV_SLOT_ENCODER.build(config, root)

    def load_tokenizer(config, root):
        calls.append(("tokenizer", root))
        return QKV_SLOT_ENCODER.load_tokenizer(config, root)

    register_family(ModelFamily(architecture="test-family", kind="slot-embedding", build=build,
                                load_tokenizer=load_tokenizer))
    try:
        assert "test-family" in available_families()
        loaded = BreadBowl.from_pretrained(tmp_path / "release")
        light = BreadBowlTokenizer.from_pretrained(tmp_path / "release")
        assert [name for name, _ in calls] == ["build", "tokenizer"]
        original = tiny_model.encode_documents(["cats land"])
        torch.testing.assert_close(loaded.encode_documents(["cats land"]).routing, original.routing, atol=0, rtol=0)
        assert loaded.info()["release"]["architecture"] == "test-family"
        assert light.tokenize(["cats"], "document")[0].input_ids.tolist() == \
            loaded.tokenize(["cats"], "document")[0].input_ids.tolist()
    finally:
        unregister_family("test-family")
    with pytest.raises(UnknownArchitectureError):
        BreadBowl.from_pretrained(tmp_path / "release")


@pytest.mark.parametrize("keep_sentinel", [False, True], ids=["v1.3-layout", "v1.2-layout-with-sentinel"])
def test_qwen_release_loads_unchanged(tmp_path, tiny_qwen, keep_sentinel):
    """The qkv family builds what the loader built before the registry (tiny Qwen3.5 releases).

    With keep_sentinel the release keeps the <jepa_mask> training token, which the loaders add to
    the tokenizer: the tokenizer-only loader must add it the same way.
    """
    from breadbowl_embed.export import from_checkpoint
    model = from_checkpoint(tiny_qwen["checkpoint"], base_model_path=str(tiny_qwen["base"]), local_files_only=True,
                            keep_sentinel=keep_sentinel)
    model.save_pretrained(tmp_path / "release")
    loaded = BreadBowl.from_pretrained(tmp_path / "release")
    assert loaded.config["release"]["architecture"] == ARCHITECTURE_NAME
    texts = ["cats land", "fish water dogs"]
    # The exported model and its reloaded copy agree exactly without the sentinel; with it they
    # differ by ~1e-7, as they did before the registry (0.2.0a1 gives the same difference).
    tolerance = {"atol": 1e-6, "rtol": 1e-5} if keep_sentinel else {"atol": 0, "rtol": 0}
    for kind in ("queries", "documents"):
        a = getattr(model, f"encode_{kind}")(texts)
        b = getattr(loaded, f"encode_{kind}")(texts)
        torch.testing.assert_close(a.routing, b.routing, **tolerance)
        torch.testing.assert_close(a.value, b.value, **tolerance)
    light = BreadBowlTokenizer.from_pretrained(tmp_path / "release")
    assert len(light.tokenizer) == len(loaded.tokenizer)
    assert light.tokenizer.pad_token == loaded.tokenizer.pad_token
    assert light.special_ids == loaded.special_ids
    marked = ["cats <jepa_mask> land"]
    assert light.tokenize(marked, "document")[0].input_ids.tolist() == \
        loaded.tokenize(marked, "document")[0].input_ids.tolist()
    assert ("<jepa_mask>" in light.tokenizer.get_vocab()) == keep_sentinel
