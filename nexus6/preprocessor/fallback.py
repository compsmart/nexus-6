"""Passthrough Distiller — graceful degradation when no checkpoint exists.

Returns evidence in cosine-similarity order with no neural processing.
This ensures nexus-5-equivalent behavior from day zero.
"""

import logging
from typing import List, Optional

import numpy as np

from .context_distiller import DistilledContext

log = logging.getLogger(__name__)


class PassthroughDistiller:
    """No-op distiller that returns evidence in cosine-similarity order.

    Active when preprocessor_enabled=False or no checkpoint exists.
    Ensures nexus-5-equivalent behavior as a baseline.
    """

    def __init__(self):
        self.is_passthrough = True

    def distill_hop(
        self,
        evidence_embeds: np.ndarray,
        evidence_texts: List[str],
        query_embed: np.ndarray,
        hop_index: int,
        accumulated_state=None,
    ) -> DistilledContext:
        """Return evidence in cosine-similarity order (no neural processing)."""
        if len(evidence_embeds.shape) == 1:
            evidence_embeds = evidence_embeds.reshape(1, -1)

        q = query_embed
        if q.ndim == 2:
            q = q[0]

        # Cosine similarity ranking
        norms_ev = np.linalg.norm(evidence_embeds, axis=1, keepdims=True)
        norms_ev = np.maximum(norms_ev, 1e-10)
        norm_q = max(np.linalg.norm(q), 1e-10)

        sims = (evidence_embeds @ q) / (norms_ev.squeeze() * norm_q)
        if sims.ndim == 0:
            sims = np.array([sims])

        ranked_indices = np.argsort(-sims)
        reranked_texts = [evidence_texts[i] for i in ranked_indices]

        return DistilledContext(
            reranked_texts=reranked_texts,
            vector=q,
            relevance_scores=sims[ranked_indices],
            bridge_query=None,
            intermediate_logits=None,
            next_state=None,
        )
