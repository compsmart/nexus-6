"""Mamba Pre-Processor — core Nexus-6 innovation.

Trained SSM+AMM evidence compressor between retrieval and LLM.
"""

from .context_distiller import MambaContextDistiller, DistilledContext
from .fallback import PassthroughDistiller

__all__ = ["MambaContextDistiller", "PassthroughDistiller", "DistilledContext"]
