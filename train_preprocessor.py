#!/usr/bin/env python3
"""CLI entry point for training the Mamba pre-processor.

Usage:
    python train_preprocessor.py                          # Full curriculum
    python train_preprocessor.py --k-max 25 --hops-max 3  # Partial curriculum
    python train_preprocessor.py --epochs 50 --batch-size 64
    python train_preprocessor.py --checkpoint-dir checkpoints/
    python train_preprocessor.py --resume checkpoints/preprocessor.pt
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Ensure nexus-6 root is importable
_NEXUS6_DIR = Path(__file__).resolve().parent
if str(_NEXUS6_DIR) not in sys.path:
    sys.path.insert(0, str(_NEXUS6_DIR))

import torch
from nexus6.config import Nexus6Config
from nexus6.memory.encoder import FrozenEncoder
from nexus6.preprocessor.context_distiller import MambaContextDistiller
from nexus6.training.trainer import MambaPreprocessorTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train Nexus-6 Mamba Pre-Processor")
    parser.add_argument("--epochs", type=int, default=500, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--samples-per-epoch", type=int, default=1000, help="Samples per epoch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--k-max", type=int, default=100, help="Max k in curriculum")
    parser.add_argument("--hops-max", type=int, default=5, help="Max hops in curriculum")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto/cuda/cpu)")
    parser.add_argument("--save-every", type=int, default=10, help="Save checkpoint every N epochs")
    args = parser.parse_args()

    # Device setup
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    log.info("Using device: %s", device)

    # Load frozen encoder (on CPU to save GPU memory for distiller)
    config = Nexus6Config()
    encoder = FrozenEncoder(model_name=config.encoder_model, device="cpu")

    # Create distiller
    distiller = MambaContextDistiller(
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

    # Count parameters
    n_params = sum(p.numel() for p in distiller.parameters() if p.requires_grad)
    log.info("Distiller parameters: %d (~%.1fK)", n_params, n_params / 1000)

    # Create trainer
    trainer = MambaPreprocessorTrainer(
        distiller=distiller,
        encoder=encoder,
        learning_rate=args.lr,
        device=device,
    )

    # Configure curriculum
    k_levels = [k for k in [5, 10, 25, 50, 100] if k <= args.k_max]
    hop_levels = [h for h in [1, 2, 3, 4, 5] if h <= args.hops_max]
    trainer.curriculum.k_levels = k_levels
    trainer.curriculum.hop_levels = hop_levels
    # Rebuild stages
    from nexus6.training.curriculum import CurriculumStage
    trainer.curriculum.stages = [
        CurriculumStage(k=k, n_hops=h)
        for h in hop_levels
        for k in k_levels
    ]

    # Resume if requested
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        start_epoch = trainer.load_checkpoint(args.resume)

    # Checkpoint path
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, "preprocessor.pt")

    log.info("Starting training: %d epochs, batch_size=%d", args.epochs, args.batch_size)
    log.info("Curriculum: k_levels=%s, hop_levels=%s", k_levels, hop_levels)
    log.info("Total stages: %d", len(trainer.curriculum.stages))

    best_accuracy = 0.0

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        metrics = trainer.train_epoch(
            batch_size=args.batch_size,
            samples_per_epoch=args.samples_per_epoch,
        )
        dt = time.time() - t0

        log.info(
            "Epoch %d/%d [%.1fs] | loss=%.4f rel_loss=%.4f acc=%.3f | k=%d hops=%d stage=%d/%d",
            epoch + 1, args.epochs, dt,
            metrics["loss"], metrics["relevance_loss"], metrics["accuracy"],
            metrics["k"], metrics["n_hops"],
            metrics["stage"] + 1, len(trainer.curriculum.stages),
        )

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0 or metrics["accuracy"] > best_accuracy:
            trainer.save_checkpoint(ckpt_path, epoch + 1)

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_path = os.path.join(args.checkpoint_dir, "preprocessor_best.pt")
            trainer.save_checkpoint(best_path, epoch + 1)

        # Check if curriculum is complete
        if trainer.curriculum.is_complete:
            log.info("Curriculum complete at epoch %d! Best accuracy: %.3f", epoch + 1, best_accuracy)
            trainer.save_checkpoint(ckpt_path, epoch + 1)
            break

    log.info("\nFinal curriculum state:\n%s", trainer.curriculum.summary())
    log.info("Training complete. Best accuracy: %.3f", best_accuracy)


if __name__ == "__main__":
    main()
