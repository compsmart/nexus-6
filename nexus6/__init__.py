"""Nexus-6: Mamba Pre-Processor Architecture.

Trained Mamba+AMM evidence compressor between retrieval and LLM.
Core innovation: SSM state absorption compresses noisy evidence into
structured context, with per-hop intermediate supervision.

Based on lab findings:
- D-405/D-406/D-407: Mamba's value is state absorption/compression
- D-511/L-376: Multi-hop requires explicit per-hop circuits
- Context Structure > Content principle (11+ confirmations)
"""

__version__ = "0.1.0"
