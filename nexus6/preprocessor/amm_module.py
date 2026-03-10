"""Batched AMM Memory — content-addressable compression module.

Extracted from mamba-ssm-memory track (mamba-amm-baseline-fr50).
Enhanced with reset_memory() and exposed mem_keys/mem_vals for Phase 2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedAMMMemory(nn.Module):
    """Batched Adaptive Modular Memory with write gate and iterative reads.

    Phase 2 hooks:
    - reset_memory(): clear accumulated state between scenarios
    - mem_keys/mem_vals: exposed for external_write() in controller mode
    """

    def __init__(
        self,
        d_model: int = 384,
        memory_slots: int = 64,
        n_reads: int = 2,
        write_temp: float = 0.1,
        read_temp: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.memory_slots = memory_slots
        self.n_reads = n_reads
        self.write_temp = write_temp
        self.read_temp = read_temp

        self.memory_keys = nn.Parameter(torch.randn(memory_slots, d_model) * 0.02)
        self.memory_values = nn.Parameter(torch.randn(memory_slots, d_model) * 0.02)

        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.write_gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())

        self.query_proj = nn.Linear(d_model, d_model)
        self.read_integrate = nn.Linear(d_model * 2, d_model)
        self.output_gate = nn.Sequential(nn.Linear(d_model * 2, 1), nn.Sigmoid())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Process evidence sequence and return compressed output.

        Args:
            hidden_states: [B, S, d_model] — evidence embeddings.

        Returns:
            [B, d_model] — compressed evidence vector.
        """
        batch, seq_len, d_model = hidden_states.shape

        mem_keys = self.memory_keys.unsqueeze(0).expand(batch, -1, -1)
        mem_vals = self.memory_values.unsqueeze(0).expand(batch, -1, -1)

        # BATCHED WRITE
        write_keys = self.key_proj(hidden_states)
        write_vals = self.value_proj(hidden_states)
        gates = self.write_gate(hidden_states)

        write_keys_norm = F.normalize(write_keys, dim=-1)
        mem_keys_norm = F.normalize(mem_keys, dim=-1)

        all_write_sims = torch.bmm(write_keys_norm, mem_keys_norm.transpose(1, 2))
        all_write_weights = F.softmax(all_write_sims / self.write_temp, dim=-1)

        gated_vals = gates * write_vals
        mem_val_update = torch.bmm(all_write_weights.transpose(1, 2), gated_vals)
        mem_vals = mem_vals + mem_val_update

        key_update = torch.bmm(all_write_weights.transpose(1, 2), write_keys)
        write_count = all_write_weights.sum(dim=1).unsqueeze(-1).clamp(min=1e-6)
        avg_key_dir = key_update / write_count
        mem_keys = mem_keys + 0.01 * (avg_key_dir - mem_keys)

        # READ (last position only, iterative reads)
        h_last = hidden_states[:, -1, :]
        read_output = h_last

        for _ in range(self.n_reads):
            query = self.query_proj(read_output)
            query_norm = F.normalize(query, dim=-1)
            mem_keys_norm = F.normalize(mem_keys, dim=-1)
            read_sims = torch.bmm(mem_keys_norm, query_norm.unsqueeze(-1)).squeeze(-1)
            read_weights = F.softmax(read_sims / self.read_temp, dim=-1)
            retrieved = torch.bmm(read_weights.unsqueeze(1), mem_vals).squeeze(1)
            read_output = self.read_integrate(torch.cat([read_output, retrieved], dim=-1))

        gate_input = torch.cat([h_last, read_output], dim=-1)
        alpha = self.output_gate(gate_input)
        output = alpha * read_output + (1 - alpha) * h_last

        return output

    def reset_memory(self):
        """Reset memory keys/values to initial random state (Phase 2 hook)."""
        with torch.no_grad():
            self.memory_keys.normal_(0, 0.02)
            self.memory_values.normal_(0, 0.02)

    def external_write(self, keys: torch.Tensor, values: torch.Tensor):
        """Write externally provided keys/values to memory (Phase 2 hook).

        Args:
            keys: [n_items, d_model]
            values: [n_items, d_model]
        """
        with torch.no_grad():
            n = min(keys.shape[0], self.memory_slots)
            self.memory_keys.data[:n] = keys[:n]
            self.memory_values.data[:n] = values[:n]
