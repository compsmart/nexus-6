"""2-axis curriculum for pre-processor training.

Axes:
- k-curriculum: number of evidence items (5 -> 10 -> 25 -> 50 -> 100)
- hop-curriculum: number of hops (1 -> 2 -> 3 -> 4 -> 5)

Advance when accuracy >= 95% on current stage.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

log = logging.getLogger(__name__)


@dataclass
class CurriculumStage:
    """A single stage in the 2-axis curriculum."""
    k: int
    n_hops: int
    accuracy: float = 0.0
    epochs_at_stage: int = 0
    completed: bool = False


class Curriculum:
    """2-axis curriculum: k-curriculum x hop-curriculum.

    Progression order: fix hops=1, sweep k; then hops=2, sweep k; etc.
    """

    def __init__(
        self,
        k_levels: Optional[List[int]] = None,
        hop_levels: Optional[List[int]] = None,
        advance_threshold: float = 0.95,
        max_epochs_per_stage: int = 200,
    ):
        self.k_levels = k_levels or [5, 10, 25, 50, 100]
        self.hop_levels = hop_levels or [1, 2, 3, 4, 5]
        self.advance_threshold = advance_threshold
        self.max_epochs_per_stage = max_epochs_per_stage

        # Build stage grid
        self.stages: List[CurriculumStage] = []
        for h in self.hop_levels:
            for k in self.k_levels:
                self.stages.append(CurriculumStage(k=k, n_hops=h))

        self.current_stage_idx = 0

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.current_stage_idx]

    @property
    def is_complete(self) -> bool:
        return self.current_stage_idx >= len(self.stages)

    def get_params(self) -> Tuple[int, int]:
        """Get current (k, n_hops) for data generation."""
        if self.is_complete:
            # Stay at hardest stage
            s = self.stages[-1]
            return s.k, s.n_hops
        s = self.current_stage
        return s.k, s.n_hops

    def update(self, accuracy: float) -> bool:
        """Update current stage with epoch accuracy. Returns True if advanced."""
        if self.is_complete:
            return False

        stage = self.current_stage
        stage.accuracy = accuracy
        stage.epochs_at_stage += 1

        if accuracy >= self.advance_threshold:
            log.info(
                "Curriculum: stage (k=%d, hops=%d) passed at acc=%.3f after %d epochs",
                stage.k, stage.n_hops, accuracy, stage.epochs_at_stage,
            )
            stage.completed = True
            self.current_stage_idx += 1
            if not self.is_complete:
                ns = self.current_stage
                log.info("Advancing to (k=%d, hops=%d)", ns.k, ns.n_hops)
            else:
                log.info("Curriculum complete!")
            return True

        if stage.epochs_at_stage >= self.max_epochs_per_stage:
            log.warning(
                "Curriculum: stage (k=%d, hops=%d) stalled at acc=%.3f after %d epochs — forcing advance",
                stage.k, stage.n_hops, accuracy, stage.epochs_at_stage,
            )
            self.current_stage_idx += 1
            return True

        return False

    def summary(self) -> str:
        """Return a summary of curriculum progress."""
        lines = []
        for i, s in enumerate(self.stages):
            marker = ">>>" if i == self.current_stage_idx else "   "
            status = "DONE" if s.completed else f"acc={s.accuracy:.3f}" if s.epochs_at_stage > 0 else "---"
            lines.append(f"{marker} k={s.k:3d} hops={s.n_hops} | {status} ({s.epochs_at_stage} epochs)")
        return "\n".join(lines)
