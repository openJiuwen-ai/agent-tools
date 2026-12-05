"""Security regression tests for TokenizerManager trust_remote_code and local_dir traversal."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

from openjiuwentools.infer_router.preprocess.tokenizer import TokenizerManager


def test_tokenizer_defaults_trust_remote_code_to_false(monkeypatch):
    captured = {}

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            captured["path"] = path
            captured["kwargs"] = kwargs
            return MagicMock()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    mgr = TokenizerManager(load_from_file=True, local_dir=None)
    tok = mgr._get_tokenizer("org/model-name")
    assert tok is not None
    assert captured["path"] == "org/model-name"
    assert captured["kwargs"]["trust_remote_code"] is False


def test_resolve_model_path_blocks_local_dir_traversal(tmp_path):
    local_dir = tmp_path / "models"
    local_dir.mkdir()
    outside = tmp_path / "outside_model"
    outside.mkdir()

    mgr = TokenizerManager(load_from_file=True, local_dir=str(local_dir))
    resolved = mgr._resolve_model_path("../outside_model")
    assert resolved != str(outside.resolve())
