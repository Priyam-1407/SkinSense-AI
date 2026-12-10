"""Abstract interfaces for future Sentence Transformers and FAISS integration."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from app.models.matching import IngredientRecord, MatchCandidate


@dataclass(frozen=True)
class VectorEntryMetadata:
    """Metadata stored alongside each indexed ingredient term vector."""

    ingredient_id: str
    term: str
    term_type: Literal["inci_name", "common_name", "alias"]


@dataclass(frozen=True)
class VectorSearchHit:
    """Raw vector similarity search result returned by a ``VectorIndex``."""

    ingredient_id: str
    matched_term: str
    similarity_score: float


class TextEmbedder(Protocol):
    """Protocol for text embedding backends (for example, Sentence Transformers)."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a sequence of ingredient strings into embedding vectors."""
        ...


class VectorIndex(Protocol):
    """Protocol for vector similarity backends (for example, FAISS)."""

    def add(
        self,
        vectors: Sequence[Sequence[float]],
        metadata: Sequence[VectorEntryMetadata],
    ) -> None:
        """Insert embedding vectors and corresponding metadata into the index."""
        ...

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int,
    ) -> list[VectorSearchHit]:
        """Return up to ``top_k`` nearest vector hits ordered by similarity descending."""
        ...

    def size(self) -> int:
        """Return the number of indexed vectors."""
        ...


class IngredientKnowledgeRepository(Protocol):
    """Repository interface used by the ingredient matching orchestrator."""

    def get_by_id(self, ingredient_id: str) -> IngredientRecord | None:
        """Retrieve an ingredient record by its unique identifier."""
        ...

    def list_all(self) -> list[IngredientRecord]:
        """Return all ingredient records in the knowledge base."""
        ...

    def find_exact_matches(self, raw_name: str) -> list[MatchCandidate]:
        """Find exact normalized matches across INCI names, common names, and aliases."""
        ...
