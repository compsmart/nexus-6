"""Clean adapter wrapping the Nexus-6 agent for benchmarking.

No shortcuts — all queries go through the real agent pipeline.
"""

import sys
from pathlib import Path

# Ensure nexus-6 root is importable
_NEXUS6_DIR = Path(__file__).resolve().parent.parent
if str(_NEXUS6_DIR) not in sys.path:
    sys.path.insert(0, str(_NEXUS6_DIR))


class Nexus6Adapter:
    """Wraps the actual Nexus6Agent for benchmark evaluation."""

    agent_name = "nexus-6"

    def __init__(self, device="cpu", **kwargs):
        self.device = device
        self._agent = None
        self.model_name = "Qwen/Qwen2.5-7B-Instruct"

    def _ensure_loaded(self):
        if self._agent is not None:
            return
        from nexus6.config import Nexus6Config
        from nexus6.agent import Nexus6Agent
        cfg = Nexus6Config()
        self._agent = Nexus6Agent(config=cfg, device=self.device)

    def reset(self):
        self._ensure_loaded()
        self._agent.reset()

    def teach(self, text: str):
        self._ensure_loaded()
        self._agent.memory.store(text, slot_type="fact")

    def query(self, text: str) -> str:
        self._ensure_loaded()
        return self._agent.interact(text)
