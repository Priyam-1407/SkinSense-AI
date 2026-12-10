"""Sentence Transformers embedder and FAISS IndexFlatIP vector index."""

from collections.abc import Sequence
from typing import Any, Literal

from app.config import DEFAULT_EMBEDDING_MODEL_NAME
from app.models.matching import IngredientRecord
from app.services.ingredient_normalizer import normalize_text_for_matching
from app.services.matching_interfaces import (
    IngredientKnowledgeRepository,
    TextEmbedder,
    VectorEntryMetadata,
    VectorIndex,
    VectorSearchHit,
)


def _l2_normalize_rows(matrix: Any) -> Any:
    """Return float32 L2-normalized rows so inner product equals cosine similarity."""
    import numpy as np

    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Vectors must form a non-empty 2D array.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Lazy-loading ``TextEmbedder`` backed by Sentence Transformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL_NAME,
        device: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)
        return self._model

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into L2-normalized embedding vectors."""
        if not texts:
            return []

        model = self._get_model()
        raw_embeddings = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        normalized = _l2_normalize_rows(raw_embeddings)
        return normalized.tolist()


class FaissVectorIndex:
    """Lazy-initialized ``VectorIndex`` backed by FAISS ``IndexFlatIP``."""

    def __init__(self) -> None:
        self._index: Any = None
        self._dimension: int | None = None
        self._metadata: list[VectorEntryMetadata] = []

    @property
    def is_initialized(self) -> bool:
        return self._index is not None

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def size(self) -> int:
        return len(self._metadata)

    def add(
        self,
        vectors: Sequence[Sequence[float]],
        metadata: Sequence[VectorEntryMetadata],
    ) -> None:
        """Add normalized vectors and aligned ingredient metadata to ``IndexFlatIP``."""
        if len(vectors) != len(metadata):
            raise ValueError("vectors and metadata must have the same length.")
        if not vectors:
            return

        import faiss

        normalized = _l2_normalize_rows(vectors)
        dim = int(normalized.shape[1])

        if self._index is None:
            self._dimension = dim
            self._index = faiss.IndexFlatIP(dim)
        elif dim != self._dimension:
            raise ValueError(
                f"Vector dimension {dim} does not match index dimension {self._dimension}."
            )

        self._index.add(normalized)
        self._metadata.extend(metadata)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int,
    ) -> list[VectorSearchHit]:
        """Search ``IndexFlatIP`` with a normalized query vector for cosine similarity hits."""
        if self._index is None or self.size() == 0 or top_k <= 0:
            return []

        normalized_query = _l2_normalize_rows([query_vector])
        dim = int(normalized_query.shape[1])
        if dim != self._dimension:
            raise ValueError(
                f"Query vector dimension {dim} does not match index dimension {self._dimension}."
            )

        k = min(top_k, self.size())
        scores, indices = self._index.search(normalized_query, k)

        hits: list[VectorSearchHit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            entry = self._metadata[int(idx)]
            hits.append(
                VectorSearchHit(
                    ingredient_id=entry.ingredient_id,
                    matched_term=entry.term,
                    similarity_score=float(score),
                )
            )
        return hits


def collect_index_entries(records: Sequence[IngredientRecord]) -> list[VectorEntryMetadata]:
    """Collect canonical INCI names, common names, and aliases with ``ingredient_id`` metadata."""
    entries: list[VectorEntryMetadata] = []

    for record in records:
        seen_for_record: set[str] = set()
        candidates: list[tuple[str, Literal["inci_name", "common_name", "alias"]]] = [
            (record.inci_name, "inci_name"),
            *((name, "common_name") for name in record.common_names),
            *((alias, "alias") for alias in record.aliases),
        ]
        for raw_term, term_type in candidates:
            normalized = normalize_text_for_matching(raw_term)
            if not normalized or normalized in seen_for_record:
                continue
            seen_for_record.add(normalized)
            entries.append(
                VectorEntryMetadata(
                    ingredient_id=record.ingredient_id,
                    term=raw_term,
                    term_type=term_type,
                )
            )

    return entries


def populate_vector_index(
    repository: IngredientKnowledgeRepository,
    embedder: TextEmbedder,
    vector_index: VectorIndex,
) -> int:
    """Encode repository terms and insert them into ``vector_index``."""
    entries = collect_index_entries(repository.list_all())
    if not entries:
        return 0

    texts_to_encode = [normalize_text_for_matching(entry.term) for entry in entries]
    vectors = embedder.encode(texts_to_encode)
    vector_index.add(vectors, entries)
    return len(entries)
