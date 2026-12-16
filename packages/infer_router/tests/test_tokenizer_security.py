"""Security regression tests for TokenizerManager trust_remote_code and local_dir traversal."""

from __future__ import annotations

import os
import sys
import types
from unittest.mock import MagicMock

from openjiuwentools.infer_router.preprocess.tokenizer import TokenizerManager


def test_tokenizer_defaults_trust_remote_code_to_false(monkeypatch):
    """Verify AutoTokenizer.from_pretrained defaults trust_remote_code to False."""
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
    get_tok = getattr(mgr, "_get_tokenizer")
    tok = get_tok("org/model-name")
    assert tok is not None
    assert captured["path"] == "org/model-name"
    assert captured["kwargs"]["trust_remote_code"] is False


def test_resolve_model_path_blocks_local_dir_traversal_and_suffixes(tmp_path):
    """Verify traversal inputs cannot escape local_dir via direct or suffix lookup."""
    local_dir = tmp_path / "models"
    local_dir.mkdir()
    outside = tmp_path / "outside_model"
    outside.mkdir()
    outside_suffix = tmp_path / "outside_model-tokenizer"
    outside_suffix.mkdir()
    inside = local_dir / "safe_model"
    inside.mkdir()

    mgr = TokenizerManager(load_from_file=True, local_dir=str(local_dir))
    resolve_path = getattr(mgr, "_resolve_model_path")

    # Legitimate in-dir model resolves inside local_dir
    ok = resolve_path("safe_model")
    assert os.path.realpath(ok) == str(inside.resolve())

    # Parent traversal (direct and suffix) must not resolve to outside directories
    resolved = resolve_path("../outside_model")
    assert resolved == "../outside_model"
    assert os.path.realpath(os.path.join(str(local_dir), resolved)) != str(inside.resolve())
    assert resolved != str(outside.resolve())
    assert resolved != str(outside_suffix.resolve())
