"""Mamba Context Distiller — core Nexus-6 innovation.

Trained SSM+AMM pre-processor that compresses noisy evidence into
structured context for the LLM.

Architecture (per hop):
1. Evidence embeddings [n, 384] from frozen SentenceTransformer
2. Mamba blocks compress sequence -> SSM state absorbs redundant evidence
3. AMM write+read for content-addressable compression
4. Alpha gate blends SSM output with AMM output (D-406)
5. Per-hop relevance head ranks evidence items -> reorders text for LLM
6. Bridge extractor produces next-hop query vector
7. Intermediate supervision loss at each hop (D-511 pattern)
"""

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .mamba_block import MambaBlock
from .amm_module import BatchedAMMMemory
from .hop_projections import HopProjection

log = logging.getLogger(__name__)


@dataclass
class DistilledContext:
    """Output of a single distillation hop."""
    reranked_texts: List[str]          # evidence texts reordered by relevance
    vector: np.ndarray                  # compressed representation [d_model]
    relevance_scores: np.ndarray        # per-evidence scores [n]
    bridge_query: Optional[np.ndarray]  # next-hop query vector [d_model]
    intermediate_logits: Optional[np.ndarray]  # for supervision [vocab_size]
    next_state: Optional[torch.Tensor]  # accumulated SSM state for next hop


class MambaContextDistiller(nn.Module):
    """Mamba+AMM evidence compressor with per-hop intermediate supervision.

    The distiller sits between retrieval and the LLM, compressing and
    reranking evidence to improve context structure.
    """

    def __init__(
        self,
        d_model: int = 384,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        n_layers: int = 2,
        amm_slots: int = 64,
        amm_n_reads: int = 2,
        amm_write_temp: float = 0.1,
        amm_read_temp: float = 0.1,
        max_hops: int = 5,
        vocab_size: int = 30522,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_hops = max_hops

        # Mamba stack for sequence compression
        self.mamba_layers = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        ])

        # AMM for content-addressable compression
        self.amm = BatchedAMMMemory(
            d_model=d_model,
            memory_slots=amm_slots,
            n_reads=amm_n_reads,
            write_temp=amm_write_temp,
            read_temp=amm_read_temp,
        )

        # Alpha gate: blend SSM output with AMM output (D-406)
        self.alpha_gate = nn.Sequential(
            nn.Linear(d_model * 2, 1),
            nn.Sigmoid(),
        )

        # Per-hop projections with intermediate supervision
        self.hop_projections = nn.ModuleList([
            HopProjection(d_model=d_model, vocab_size=vocab_size)
            for _ in range(max_hops)
        ])

        self._device = None

    @property
    def device(self):
        if self._device is None:
            self._device = next(self.parameters()).device
        return self._device

    def distill_hop(
        self,
        evidence_embeds: np.ndarray,
        evidence_texts: List[str],
        query_embed: np.ndarray,
        hop_index: int,
        accumulated_state: Optional[torch.Tensor] = None,
    ) -> DistilledContext:
        """Distill evidence for a single hop.

        Args:
            evidence_embeds: [n, d_model] numpy array of evidence embeddings.
            evidence_texts: list of n evidence text strings.
            query_embed: [d_model] numpy array of query embedding.
            hop_index: current hop (0-indexed), selects per-hop projection.
            accumulated_state: optional state from previous hop.

        Returns:
            DistilledContext with reranked texts, compressed vector, etc.
        """
        device = self.device
        hop_idx = min(hop_index, self.max_hops - 1)

        # Convert to tensors
        if len(evidence_embeds.shape) == 1:
            evidence_embeds = evidence_embeds.reshape(1, -1)
        ev_tensor = torch.from_numpy(evidence_embeds.astype(np.float32)).unsqueeze(0).to(device)
        q_tensor = torch.from_numpy(query_embed.astype(np.float32))
        if q_tensor.dim() == 2:
            q_tensor = q_tensor.squeeze(0)
        q_tensor = q_tensor.to(device)

        with torch.no_grad():
            # Pass through Mamba stack
            hidden = ev_tensor  # [1, n, d_model]
            for mamba in self.mamba_layers:
                hidden = mamba(hidden)

            # AMM compression
            amm_output = self.amm(hidden)  # [1, d_model]

            # SSM last-position output
            ssm_output = hidden[:, -1, :]  # [1, d_model]

            # Alpha gate blend (D-406)
            gate_input = torch.cat([ssm_output, amm_output], dim=-1)
            alpha = self.alpha_gate(gate_input)  # [1, 1]
            blended = alpha * amm_output + (1 - alpha) * ssm_output  # [1, d_model]

            # Per-hop projections
            hop_out = self.hop_projections[hop_idx](q_tensor.unsqueeze(0), hidden)

            relevance_scores = hop_out["relevance_scores"][0].cpu().numpy()  # [n]
            bridge_query = hop_out["bridge_query"][0].cpu().numpy()  # [d_model]
            intermediate_logits = hop_out["intermediate_logits"][0].cpu().numpy()

        # Rerank evidence texts by relevance score
        ranked_indices = np.argsort(-relevance_scores)
        reranked_texts = [evidence_texts[i] for i in ranked_indices]

        return DistilledContext(
            reranked_texts=reranked_texts,
            vector=blended[0].cpu().numpy(),
            relevance_scores=relevance_scores[ranked_indices],
            bridge_query=bridge_query,
            intermediate_logits=intermediate_logits,
            next_state=hidden,  # pass SSM state to next hop
        )

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, config) -> "MambaContextDistiller":
        """Load a trained distiller from checkpoint."""
        distiller = cls(
            d_model=config.preprocessor_d_model,
            d_state=config.preprocessor_d_state,
            d_conv=config.preprocessor_d_conv,
            expand=config.preprocessor_expand,
            n_layers=config.preprocessor_n_layers,
            amm_slots=config.amm_slots,
            amm_n_reads=config.amm_n_reads,
            amm_write_temp=config.amm_write_temp,
            amm_read_temp=config.amm_read_temp,
            max_hops=config.preprocessor_max_hops,
        )

        if os.path.exists(checkpoint_path):
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            distiller.load_state_dict(state["model_state_dict"])
            log.info("Loaded distiller checkpoint from %s", checkpoint_path)
        else:
            log.warning("No checkpoint at %s — distiller is untrained", checkpoint_path)

        return distiller
