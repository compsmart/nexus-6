"""Nexus-6 configuration dataclass with all hyperparameters.

Fork of Nexus-5 config with Mamba pre-processor additions.
Anti-pattern guards documented inline. Violating any WILL break the system.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Nexus6Config:
    """Central configuration for all Nexus-6 components."""

    # --- LLM ---
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    use_4bit: bool = True
    device: str = "auto"  # "auto", "cuda", "cpu"
    max_new_tokens: int = 128
    temperature: float = 0.1  # < 0.15 threshold -> greedy decoding
    repetition_penalty: float = 1.15
    max_context_length: int = 4096

    # --- Encoder ---
    # ANTI-PATTERN: NEVER use BiLSTM (L-025).
    # ANTI-PATTERN: NEVER use d_key < 256 (D-199).
    encoder_model: str = "all-MiniLM-L6-v2"
    d_embed: int = 384  # output dim of all-MiniLM-L6-v2
    d_key: int = 512  # D-199: must be >= 256

    # --- Commitment Store (L-362, D-422) ---
    max_slots: int = 10000
    write_gate_threshold: float = 0.7
    dedup_threshold: float = 0.98  # Nexus-3 D-377
    slot_types: List[str] = field(default_factory=lambda: [
        "identity", "fact", "relation", "rule", "correction",
    ])

    # --- Contextual Pyramid ---
    pyramid_tier_sizes: List[int] = field(default_factory=lambda: [100, 500, 2000])
    pyramid_recency_weight: float = 0.1

    # --- Meta Router ---
    max_hops: int = 7  # breaks K=3 ceiling (D-329)
    stop_threshold: float = 0.85
    default_k: int = 3  # D-261
    max_k: int = 10

    # --- Entropy Gate (D-108, D-109) ---
    entropy_low: float = 0.3
    entropy_high: float = 1.5

    # --- Reasoning ---
    intermediate_supervision_weight: float = 1.0  # must be >= 0.5
    narrative_format: bool = True  # D-316: +33pp EM

    # --- Bridge Extraction (D-422, L-339) ---
    bridge_max_tokens: int = 30

    # --- Bridge Recovery (Nexus-5 additions) ---
    bm25_title_threshold: float = 0.5
    pair_rerank_enabled: bool = True
    full_context_max_paragraphs: int = 15

    # --- Generation ---
    greedy_temp_threshold: float = 0.15
    top_p: float = 0.9

    # --- Retrieval ---
    hybrid_retrieval: bool = True
    keyword_weight: float = 0.15
    starts_with_bonus: float = 0.10
    cosine_weight: float = 0.75
    recency_weight: float = 0.10

    # --- Benchmarks ---
    max_tool_calls: int = 3
    tool_call_pattern: str = r'\[\s*(?:TOOL_?CALL|TOOLCall\w*|Tool_?Call)\s*:\s*(\w+)\s*\|\s*(.+?)\s*\]'

    # --- Mamba Pre-Processor (NEW) ---
    preprocessor_enabled: bool = True
    preprocessor_d_model: int = 384  # matches MiniLM output — no projection needed
    preprocessor_d_state: int = 16
    preprocessor_d_conv: int = 4
    preprocessor_expand: int = 2
    preprocessor_n_layers: int = 2
    amm_slots: int = 64
    amm_n_reads: int = 2
    amm_write_temp: float = 0.1
    amm_read_temp: float = 0.1
    preprocessor_max_hops: int = 5
    preprocessor_intermediate_supervision_weight: float = 1.0
    preprocessor_checkpoint: str = "checkpoints/preprocessor.pt"

    # --- Phase 2 Hooks (future) ---
    controller_mode: bool = False
    amm_write_enabled: bool = False
