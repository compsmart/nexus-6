"""Dual-Stream Memory — routes reads/writes across commitment store and contextual pyramid.

Nexus-6 enhancement: retrieve_with_embeddings() for pre-processor distiller.
"""

import logging
import re
from typing import List, Optional, Set, Tuple

import numpy as np

from .store import CommitmentStore, Slot
from .contextual_pyramid import ContextualPyramid, PyramidEntry

log = logging.getLogger(__name__)


class DualStreamMemory:
    """Routes memory operations across commitment store and contextual pyramid."""

    def __init__(self, encoder, config):
        self.encoder = encoder
        self.config = config

        self.commitment = CommitmentStore(
            encoder=encoder,
            max_slots=config.max_slots,
            dedup_threshold=config.dedup_threshold,
            bm25_title_threshold=getattr(config, 'bm25_title_threshold', 0.5),
        )
        self.pyramid = ContextualPyramid(
            encoder=encoder,
            tier_sizes=config.pyramid_tier_sizes,
            recency_weight=config.pyramid_recency_weight,
        )

    def store(self, text: str, slot_type: str = "fact"):
        """Store a fact in both streams."""
        self.commitment.store(text, slot_type=slot_type)
        self.pyramid.store(text)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve from both streams, merge by score, dedup by text."""
        commit_results = self.commitment.retrieve(query, top_k=top_k * 2)
        pyramid_results = self.pyramid.retrieve(query, top_k=top_k * 2)

        seen = set()
        merged = []

        for slot, score in commit_results:
            if slot.text not in seen:
                seen.add(slot.text)
                merged.append((slot.text, score))

        for entry, score in pyramid_results:
            if entry.text not in seen:
                seen.add(entry.text)
                merged.append((entry.text, score))

        merged.sort(key=lambda x: x[1], reverse=True)
        return merged[:top_k]

    def retrieve_with_embeddings(
        self, query: str, top_k: int = 3,
    ) -> List[Tuple[str, float, np.ndarray]]:
        """Retrieve from commitment store with embeddings for the distiller.

        Returns List[(text, score, embedding_384d)].
        """
        results = self.commitment.retrieve(
            query, top_k=top_k, return_embeddings=True,
        )
        return [(slot.text, score, emb) for slot, score, emb in results]

    def retrieve_typed(self, query: str, relation_type: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve from commitment store only, filtered by PTC predicate."""
        results = self.commitment.retrieve_typed(query, relation_type, top_k=top_k)
        return [(slot.text, score) for slot, score in results]

    def text_search(self, entity: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Exact text-based entity search via commitment store."""
        results = self.commitment.text_search(entity, top_k=top_k)
        return [(slot.text, score) for slot, score in results]

    def title_lookup(self, title: str) -> List[Tuple[str, float]]:
        """Direct page-title lookup for bridge recovery."""
        results = self.commitment.title_lookup(title)
        return [(slot.text, score) for slot, score in results]

    def get_all_titles(self) -> List[str]:
        """Return all indexed page titles (for constrained bridge extraction)."""
        return self.commitment.get_all_titles()

    def get_all_texts(self) -> List[str]:
        """Return all stored texts (for full-context fallback)."""
        return [slot.text for slot in self.commitment.slots]

    @staticmethod
    def extract_entities(text: str) -> Set[str]:
        """Extract entity mentions from text for pair reranking (A4)."""
        entities = set()
        for m in re.finditer(r'\[([^\]]+)\]', text):
            entities.add(m.group(1).strip().lower())
        for m in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text):
            entities.add(m.group(1).lower())
        for m in re.finditer(r'\b([A-Z][a-z]{2,})\b', text):
            entities.add(m.group(1).lower())
        return entities

    def clear(self):
        """Reset both streams."""
        self.commitment.clear()
        self.pyramid.clear()

    def __len__(self):
        return len(self.commitment)
