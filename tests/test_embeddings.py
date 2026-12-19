"""Tests for embedding model selection (no ChromaDB / model download needed)."""
import pytest

from embeddings import (
    DEFAULT_EMBED_MODEL,
    ENV_VAR,
    check_embedding_model,
    resolve_embed_model,
)


def test_resolve_prefers_explicit_over_env(monkeypatch):
    monkeypatch.setenv(ENV_VAR, "env-model")
    assert resolve_embed_model("cli-model") == "cli-model"


def test_resolve_uses_env_then_default(monkeypatch):
    monkeypatch.setenv(ENV_VAR, "env-model")
    assert resolve_embed_model() == "env-model"
    monkeypatch.delenv(ENV_VAR)
    assert resolve_embed_model() == DEFAULT_EMBED_MODEL
    assert resolve_embed_model("   ") == DEFAULT_EMBED_MODEL


def test_matching_model_passes():
    check_embedding_model("intfloat/multilingual-e5-small", "intfloat/multilingual-e5-small")


def test_legacy_collection_counts_as_default_model():
    check_embedding_model(None, DEFAULT_EMBED_MODEL)
    with pytest.raises(ValueError):
        check_embedding_model(None, "intfloat/multilingual-e5-small")


def test_mismatched_model_raises_with_hint():
    with pytest.raises(ValueError, match="--db-path"):
        check_embedding_model(DEFAULT_EMBED_MODEL, "intfloat/multilingual-e5-small")
