"""Per-hop projection modules with intermediate supervision decoders.

Each hop gets its own:
- query_proj, key_proj: Linear d->d for query/key transformation
- intermediate_decoder: Linear d->vocab for supervision loss
- bridge_proj: Linear d->d for next-hop query vector
- relevance_head: Linear d->1 for evidence ranking
"""

import torch
import torch.nn as nn


class HopProjection(nn.Module):
    """Per-hop projection with intermediate supervision and relevance head."""

    def __init__(self, d_model: int = 384, vocab_size: int = 30522):
        super().__init__()
        self.d_model = d_model

        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)

        # Intermediate decoder for supervision loss (predicts next-hop entity token)
        self.intermediate_decoder = nn.Linear(d_model, vocab_size)

        # Bridge projection for next-hop query vector
        self.bridge_proj = nn.Linear(d_model, d_model)

        # Relevance head: score each evidence item
        self.relevance_head = nn.Linear(d_model, 1)

    def forward(
        self,
        query: torch.Tensor,
        evidence: torch.Tensor,
    ) -> dict:
        """Compute hop-level projections.

        Args:
            query: [B, d_model] — current query vector.
            evidence: [B, S, d_model] — evidence embeddings from Mamba.

        Returns:
            dict with:
                relevance_scores: [B, S] — per-evidence relevance
                bridge_query: [B, d_model] — next-hop query vector
                intermediate_logits: [B, vocab_size] — for supervision loss
                projected_query: [B, d_model]
                projected_keys: [B, S, d_model]
        """
        projected_query = self.query_proj(query)
        projected_keys = self.key_proj(evidence)

        # Relevance scoring
        relevance_scores = self.relevance_head(evidence).squeeze(-1)  # [B, S]

        # Bridge query for next hop (from query-attended evidence)
        # Use relevance-weighted evidence pooling
        attn_weights = torch.softmax(relevance_scores, dim=-1)  # [B, S]
        pooled = torch.bmm(attn_weights.unsqueeze(1), evidence).squeeze(1)  # [B, d]
        bridge_query = self.bridge_proj(pooled)

        # Intermediate prediction (for supervision)
        intermediate_logits = self.intermediate_decoder(pooled)

        return {
            "relevance_scores": relevance_scores,
            "bridge_query": bridge_query,
            "intermediate_logits": intermediate_logits,
            "projected_query": projected_query,
            "projected_keys": projected_keys,
        }
