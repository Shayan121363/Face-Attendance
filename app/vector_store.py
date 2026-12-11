from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from app.config import settings


@dataclass
class MatchResult:
    name: Optional[str]
    similarity: float
    confidence: float
    matched: bool


class VectorFaceIndex:
    """
    Vectorized cosine-similarity index over L2-normalized 128D face embeddings.
    Computes all similarities in a single BLAS matrix-vector product.
    """

    def __init__(self, threshold: float = settings.cosine_match_threshold):
        self.threshold = threshold
        self._names: List[str] = []
        self._matrix: Optional[np.ndarray] = None

    def build(self, database: Dict[str, List[np.ndarray]]) -> None:
        names: List[str] = []
        vectors: List[np.ndarray] = []
        for person_name, samples in database.items():
            for vec in samples:
                arr = np.asarray(vec, dtype=np.float32).flatten()
                norm = float(np.linalg.norm(arr))
                if norm > 0.0:
                    arr = arr / norm
                names.append(person_name)
                vectors.append(arr)

        self._names = names
        self._matrix = np.vstack(vectors) if vectors else None

    @property
    def size(self) -> int:
        return len(self._names)

    def search(self, query_embedding: np.ndarray) -> MatchResult:
        if self._matrix is None or not self._names:
            return MatchResult(name=None, similarity=0.0, confidence=0.0, matched=False)

        q = np.asarray(query_embedding, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(q))
        if norm > 0.0:
            q = q / norm

        # Cosine similarity for L2-normalized vectors is the dot product
        similarities = self._matrix @ q
        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])

        if best_sim < self.threshold:
            return MatchResult(name=None, similarity=best_sim, confidence=0.0, matched=False)

        # Map [threshold, 1.0] -> [50%, 100%] intuitive confidence
        span = max(1e-6, 1.0 - self.threshold)
        conf = min(100.0, max(0.0, 50.0 + 50.0 * ((best_sim - self.threshold) / span)))
        return MatchResult(
            name=self._names[best_idx],
            similarity=best_sim,
            confidence=round(conf, 1),
            matched=True,
        )
