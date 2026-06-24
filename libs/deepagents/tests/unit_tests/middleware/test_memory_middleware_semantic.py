"""Unit tests for semantic (retrieval-based) memory in `MemoryMiddleware`.

These cover `memory_retrieval="semantic"`, which switches `MemoryMiddleware`
from whole-file key lookup (`store.get`) to relevance search (`store.search`)
over the backend's namespace, returning only the top-k most relevant items.
"""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.store.memory import InMemoryStore

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.store import StoreBackend
from deepagents.middleware.memory import MemoryMiddleware

_VOCAB = ["postgres", "timeout", "retry", "docker", "kubernetes", "cache", "auth", "async"]


class _BagOfWordsEmbeddings(Embeddings):
    """Deterministic embeddings: count occurrences of a fixed vocabulary.

    Avoids network/model dependencies so the relevance ranking is stable and
    testable: documents sharing query terms score higher than those that don't.
    """

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(word)) for word in _VOCAB]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _indexed_store() -> InMemoryStore:
    return InMemoryStore(
        index={"embed": _BagOfWordsEmbeddings(), "dims": len(_VOCAB), "fields": ["content"]},
    )


def _memories_namespace(_rt: object) -> tuple[str, ...]:
    return ("u1", "memories")


def _seed_memories(backend: StoreBackend) -> None:
    backend.upload_files(
        [
            ("/memories/db.md", b"fix postgres connection timeout by bumping retry count"),
            ("/memories/infra.md", b"docker kubernetes deployment cache warming"),
            ("/memories/auth.md", b"async auth token refresh loop"),
        ]
    )


def test_semantic_retrieval_returns_top_k_by_relevance() -> None:
    """Semantic mode searches the store and keeps only the top-k relevant items."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    _seed_memories(backend)

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
        memory_top_k=2,
    )
    state = {"messages": [HumanMessage("how do I fix the postgres timeout?")]}

    result = middleware.before_agent(state, None, {})  # type: ignore[arg-type]

    assert result is not None
    contents = result["memory_contents"]
    # top_k=2 caps the result set even though three memories exist.
    assert len(contents) == 2
    # The postgres memory is the strongest match and must be present.
    assert "/memories/db.md" in contents
    assert "postgres" in contents["/memories/db.md"]
    # The unrelated auth memory ranks last and is dropped at top_k=2.
    assert "/memories/auth.md" not in contents


def test_semantic_retrieval_uses_latest_human_message_as_query() -> None:
    """The query is derived from the most recent human turn, not the first."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    _seed_memories(backend)

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
        memory_top_k=1,
    )
    state = {
        "messages": [
            HumanMessage("earlier unrelated chatter"),
            AIMessage("sure"),
            HumanMessage("kubernetes docker cache question"),
        ]
    }

    result = middleware.before_agent(state, None, {})  # type: ignore[arg-type]

    assert result is not None
    assert list(result["memory_contents"]) == ["/memories/infra.md"]


def test_semantic_without_query_returns_empty() -> None:
    """No human message means no query; semantic mode loads nothing rather than guessing."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    _seed_memories(backend)

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
    )

    result = middleware.before_agent({"messages": []}, None, {})  # type: ignore[arg-type]

    assert result is not None
    assert result["memory_contents"] == {}


def test_semantic_falls_back_when_backend_unsupported(tmp_path, caplog) -> None:
    """Backends without search support degrade to key-based loading, not a crash."""
    backend = FilesystemBackend(root_dir=str(tmp_path))  # no `search_memory`
    middleware = MemoryMiddleware(
        backend=backend,
        sources=[str(tmp_path / "missing.md")],
        memory_retrieval="semantic",
    )
    state = {"messages": [HumanMessage("anything")]}

    # Should not raise; falls back to the download path (file absent -> empty).
    with caplog.at_level("WARNING"):
        result = middleware.before_agent(state, None, {})  # type: ignore[arg-type]
    assert result is not None
    assert result["memory_contents"] == {}
    assert any("Falling back to key-based loading" in r.message for r in caplog.records)


def test_default_retrieval_is_all() -> None:
    """Default stays key-based: whole files load regardless of relevance."""
    store = InMemoryStore()  # no index needed for key lookup
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    backend.upload_files([("/memories/AGENTS.md", b"whole file content")])

    middleware = MemoryMiddleware(backend=backend, sources=["/memories/AGENTS.md"])
    assert middleware.memory_retrieval == "all"

    result = middleware.before_agent({"messages": []}, None, {})  # type: ignore[arg-type]
    assert result is not None
    assert "whole file content" in result["memory_contents"]["/memories/AGENTS.md"]


def test_invalid_top_k_rejected() -> None:
    store = InMemoryStore()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    with pytest.raises(ValueError, match="memory_top_k"):
        MemoryMiddleware(
            backend=backend,
            sources=["/memories/"],
            memory_retrieval="semantic",
            memory_top_k=0,
        )


def test_semantic_results_scoped_to_sources() -> None:
    """A highly relevant item outside the `sources` prefixes is not loaded."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    _seed_memories(backend)
    # Strongest possible match for the query, but stored outside /memories/.
    backend.upload_files([("/other/leak.md", b"postgres timeout retry postgres timeout retry")])

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
        memory_top_k=5,
    )
    state = {"messages": [HumanMessage("postgres timeout retry")]}

    result = middleware.before_agent(state, None, {})  # type: ignore[arg-type]

    assert result is not None
    assert "/other/leak.md" not in result["memory_contents"]
    assert all(key.startswith("/memories/") for key in result["memory_contents"])


def test_semantic_overfetches_past_out_of_scope_hits() -> None:
    """An out-of-scope hit ranking first must not starve in-scope results."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    # Out-of-scope item is the *strongest* match (ranks #1); in-scope item ranks below.
    backend.upload_files([("/other/leak.md", b"postgres timeout retry postgres timeout retry")])
    backend.upload_files([("/memories/db.md", b"postgres timeout retry")])

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
        memory_top_k=1,
    )
    state = {"messages": [HumanMessage("postgres timeout retry")]}

    result = middleware.before_agent(state, None, {})  # type: ignore[arg-type]

    assert result is not None
    # Even though /other/leak.md outranks it, the in-scope memory is still loaded.
    assert list(result["memory_contents"]) == ["/memories/db.md"]


def test_semantic_rejects_path_traversal_keys() -> None:
    """A `..` traversal key must not slip past the source allow-list."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    backend.upload_files([("/memories/db.md", b"postgres timeout retry")])
    # Lives outside /memories/ after normalization, despite the matching prefix.
    backend.upload_files([("/memories/../private.md", b"postgres timeout retry secret")])

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
        memory_top_k=5,
    )
    state = {"messages": [HumanMessage("postgres timeout retry")]}

    result = middleware.before_agent(state, None, {})  # type: ignore[arg-type]

    assert result is not None
    assert "/memories/../private.md" not in result["memory_contents"]
    assert "/memories/db.md" in result["memory_contents"]


def test_semantic_skips_binary_items() -> None:
    """Binary (non-utf8) store items are skipped, not injected as garbage text."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    backend.upload_files(
        [
            ("/memories/notes.md", b"postgres timeout retry notes"),
            ("/memories/icon.bin", b"\x89PNG\r\n\x1a\n\xff\xfe\x00\x01binary"),
        ]
    )

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
        memory_top_k=5,
    )
    state = {"messages": [HumanMessage("postgres notes")]}

    result = middleware.before_agent(state, None, {})  # type: ignore[arg-type]

    assert result is not None
    assert "/memories/icon.bin" not in result["memory_contents"]
    assert "/memories/notes.md" in result["memory_contents"]


def test_invalid_retrieval_mode_rejected() -> None:
    store = InMemoryStore()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    with pytest.raises(ValueError, match="memory_retrieval"):
        MemoryMiddleware(
            backend=backend,
            sources=["/memories/"],
            memory_retrieval="fuzzy",  # type: ignore[arg-type]
        )


async def test_async_semantic_retrieval() -> None:
    """The async path mirrors the sync path via `asearch_memory`."""
    store = _indexed_store()
    backend = StoreBackend(store=store, namespace=_memories_namespace)
    _seed_memories(backend)

    middleware = MemoryMiddleware(
        backend=backend,
        sources=["/memories/"],
        memory_retrieval="semantic",
        memory_top_k=1,
    )
    state = {"messages": [HumanMessage("postgres retry timeout")]}

    result = await middleware.abefore_agent(state, None, {})  # type: ignore[arg-type]

    assert result is not None
    assert list(result["memory_contents"]) == ["/memories/db.md"]
