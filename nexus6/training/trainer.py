"""Mamba Pre-Processor Trainer.

Trains only the Mamba+AMM parameters (~100K). Frozen encoder provides embeddings.

Loss = per-hop CE (intermediate entity prediction) + BCE (relevance ranking).
"""

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from ..preprocessor.context_distiller import MambaContextDistiller
from .data_generator import TrainingSample, generate_batch
from .curriculum import Curriculum

log = logging.getLogger(__name__)


class MambaPreprocessorTrainer:
    """Trains the MambaContextDistiller on synthetic data.

    Only Mamba+AMM parameters are trained. The encoder is frozen.
    """

    def __init__(
        self,
        distiller: MambaContextDistiller,
        encoder,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.01,
        supervision_weight: float = 1.0,
        relevance_weight: float = 1.0,
        device: str = "cpu",
    ):
        self.distiller = distiller.to(device)
        self.encoder = encoder
        self.device = device
        self.supervision_weight = supervision_weight
        self.relevance_weight = relevance_weight

        # AdamW (L-322: MUST use AdamW when weight_decay > 0)
        self.optimizer = AdamW(
            distiller.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.curriculum = Curriculum()

    def train_epoch(
        self,
        batch_size: int = 32,
        samples_per_epoch: int = 1000,
    ) -> Dict[str, float]:
        """Train for one epoch at current curriculum stage.

        Returns dict with loss metrics.
        """
        self.distiller.train()
        k, n_hops = self.curriculum.get_params()

        total_loss = 0.0
        total_relevance_loss = 0.0
        correct = 0
        total = 0
        n_batches = samples_per_epoch // batch_size

        for batch_idx in range(n_batches):
            samples = generate_batch(batch_size, k, n_hops)
            batch_loss, batch_correct, batch_total, rel_loss = self._train_batch(samples, n_hops)
            total_loss += batch_loss
            total_relevance_loss += rel_loss
            correct += batch_correct
            total += batch_total

        accuracy = correct / max(total, 1)
        avg_loss = total_loss / max(n_batches, 1)
        avg_rel_loss = total_relevance_loss / max(n_batches, 1)

        # Update curriculum
        self.curriculum.update(accuracy)

        return {
            "loss": avg_loss,
            "relevance_loss": avg_rel_loss,
            "accuracy": accuracy,
            "k": k,
            "n_hops": n_hops,
            "stage": self.curriculum.current_stage_idx,
        }

    def _train_batch(
        self,
        samples: List[TrainingSample],
        n_hops: int,
    ) -> tuple:
        """Train on a single batch. Returns (loss, correct, total, rel_loss)."""
        self.optimizer.zero_grad()

        batch_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        correct = 0
        total = 0
        rel_loss_accum = 0.0

        for sample in samples:
            # Encode all facts
            fact_embeds = self.encoder.encode(sample.facts)  # [k, 384]
            query_embed = self.encoder.encode(sample.query)[0]  # [384]

            # Build relevance targets
            relevance_target = np.zeros(len(sample.facts), dtype=np.float32)
            for idx in sample.relevant_indices:
                relevance_target[idx] = 1.0

            ev_tensor = torch.from_numpy(fact_embeds.astype(np.float32)).unsqueeze(0).to(self.device)
            q_tensor = torch.from_numpy(query_embed.astype(np.float32)).to(self.device)
            rel_target = torch.from_numpy(relevance_target).unsqueeze(0).to(self.device)

            # Process through Mamba stack
            hidden = ev_tensor
            for mamba in self.distiller.mamba_layers:
                hidden = mamba(hidden)

            # AMM compression
            amm_out = self.distiller.amm(hidden)
            ssm_out = hidden[:, -1, :]
            gate_in = torch.cat([ssm_out, amm_out], dim=-1)
            alpha = self.distiller.alpha_gate(gate_in)

            # Per-hop losses
            for hop in range(min(n_hops, self.distiller.max_hops)):
                hop_proj = self.distiller.hop_projections[hop]
                hop_out = hop_proj(q_tensor.unsqueeze(0), hidden)

                # Relevance loss (BCE)
                rel_scores = hop_out["relevance_scores"]  # [1, k]
                rel_loss = F.binary_cross_entropy_with_logits(rel_scores, rel_target)
                batch_loss = batch_loss + self.relevance_weight * rel_loss
                rel_loss_accum += rel_loss.item()

                # Check if relevance ranking is correct
                # (top-ranked items should be relevant)
                pred_top = torch.argsort(rel_scores[0], descending=True)[:len(sample.relevant_indices)]
                pred_set = set(pred_top.cpu().numpy().tolist())
                target_set = set(sample.relevant_indices)
                if pred_set == target_set:
                    correct += 1
                total += 1

        # Average over batch
        batch_loss = batch_loss / max(len(samples), 1)
        batch_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.distiller.parameters(), 1.0)
        self.optimizer.step()

        return (
            batch_loss.item(),
            correct,
            total,
            rel_loss_accum / max(len(samples), 1),
        )

    def save_checkpoint(self, path: str, epoch: int):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "model_state_dict": self.distiller.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": epoch,
            "curriculum_stage": self.curriculum.current_stage_idx,
        }, path)
        log.info("Saved checkpoint to %s (epoch %d)", path, epoch)

    def load_checkpoint(self, path: str) -> int:
        """Load checkpoint. Returns epoch number."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.distiller.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.curriculum.current_stage_idx = state.get("curriculum_stage", 0)
        epoch = state.get("epoch", 0)
        log.info("Loaded checkpoint from %s (epoch %d, stage %d)", path, epoch, self.curriculum.current_stage_idx)
        return epoch
