"""Mamba Block — pure PyTorch selective state-space model.

Extracted from mamba-ssm-memory track (mamba-amm-baseline-fr50).
No dependency on the mamba-ssm package.

Key finding (D-406): 72% of signal lives in SSM state — Mamba's core value
is state absorption/compression, not generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MambaBlock(nn.Module):
    """Single Mamba block with selective scan, residual connection, and LayerNorm."""

    def __init__(self, d_model: int = 384, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, d_conv,
            padding=d_conv - 1, groups=self.d_inner, bias=True,
        )

        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)

        with torch.no_grad():
            self.dt_proj.bias.uniform_(0.001, 0.1)

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: [B, S, d_model] -> [B, S, d_model]."""
        residual = x
        x = self.norm(x)
        batch, seq_len, _ = x.shape

        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)

        x_branch = x_branch.transpose(1, 2)
        x_branch = self.conv1d(x_branch)[:, :, :seq_len]
        x_branch = x_branch.transpose(1, 2)
        x_branch = F.silu(x_branch)

        x_proj_out = self.x_proj(x_branch)
        B_input = x_proj_out[:, :, :self.d_state]
        C_input = x_proj_out[:, :, self.d_state:2 * self.d_state]
        delta = x_proj_out[:, :, -1:]

        delta = self.dt_proj(delta)
        delta = F.softplus(delta)

        A = -torch.exp(self.A_log)

        y = self._selective_scan(x_branch, delta, A, B_input, C_input)
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x_branch
        y = y * F.silu(z)
        out = self.out_proj(y)

        return out + residual

    def _selective_scan(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """Selective scan (sequential — pure PyTorch, no CUDA kernel)."""
        batch, seq_len, d_inner = x.shape
        d_state = A.shape[1]
        h = torch.zeros(batch, d_inner, d_state, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seq_len):
            dt = delta[:, t, :]
            A_bar = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))
            B_t = B[:, t, :]
            B_bar = dt.unsqueeze(-1) * B_t.unsqueeze(1)
            x_t = x[:, t, :]
            h = A_bar * h + B_bar * x_t.unsqueeze(-1)
            C_t = C[:, t, :]
            y_t = (h * C_t.unsqueeze(1)).sum(dim=-1)
            outputs.append(y_t)
        return torch.stack(outputs, dim=1)
