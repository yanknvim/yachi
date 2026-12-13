"""Stage 2 Method C Residual Hidden Projector (Gemma 4 12B -> Qwen3-TTS Talker).

Fuses Gemma 4 12B's continuous hidden state `h_t` (3840-dim) into Qwen3-TTS's Dual-Track
Talker input space (1024-dim) via a zero-initialized residual gate:

    input_t = text_proj(e_text,t) + sum_q(e_codec,t-1^q) + tanh(gate) * MLP(h_gemma,t)

Because `gate` is initialized to 0.0, Step 0 output is identically zero — preserving 100%
of Qwen3-TTS's pretrained Japanese pronunciation and CustomVoice speaker quality while
allowing Stage 2 training to smoothly inject prosody, emotion, and barge-in cues.
"""

from __future__ import annotations

import json
import pathlib

from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn


class ResidualHiddenProjector(nn.Module):
    """Zero-initialized residual MLP projecting Gemma 4 hidden states into Qwen3-TTS space."""

    def __init__(
        self,
        thinker_dim: int = 3840,
        talker_dim: int = 1024,
        bottleneck_dim: int = 1024,
        init_gate: float = 0.0,
    ) -> None:
        super().__init__()
        self.thinker_dim = thinker_dim
        self.talker_dim = talker_dim
        self.bottleneck_dim = bottleneck_dim

        self.norm = nn.LayerNorm(thinker_dim)
        self.fc1 = nn.Linear(thinker_dim, bottleneck_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(bottleneck_dim, talker_dim)
        self.gate = nn.Parameter(torch.tensor(float(init_gate)))
        # Note: keep `fc2` normally initialized (NOT zero-init) so `tanh(gate) * fc2(...)`
        # outputs exact 0 at init (`gate=0.0`) while `dL/d(gate)` is non-zero on step 1!

    def forward(self, thinker_hidden: torch.Tensor) -> torch.Tensor:
        """Project `(..., thinker_dim)` -> `(..., talker_dim)` scaled by `tanh(gate)`."""
        # Fast path when gate is exact zero (Stage 1 inference with no Stage 2 training yet)
        if not self.training and float(self.gate.detach().item()) == 0.0:
            return torch.zeros(
                (*thinker_hidden.shape[:-1], self.talker_dim),
                dtype=thinker_hidden.dtype,
                device=thinker_hidden.device,
            )
        h = self.fc2(self.act(self.fc1(self.norm(thinker_hidden))))
        return torch.tanh(self.gate).to(h.dtype) * h

    def save_pretrained(self, out_dir: str | pathlib.Path) -> None:
        out_path = pathlib.Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cfg = {
            "thinker_dim": self.thinker_dim,
            "talker_dim": self.talker_dim,
            "bottleneck_dim": self.bottleneck_dim,
        }
        (out_path / "projector_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        save_file({k: v.detach().cpu() for k, v in self.state_dict().items()}, out_path / "projector.safetensors")

    @classmethod
    def from_pretrained(
        cls,
        in_dir: str | pathlib.Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "ResidualHiddenProjector":
        in_path = pathlib.Path(in_dir)
        cfg = json.loads((in_path / "projector_config.json").read_text(encoding="utf-8"))
        mod = cls(**cfg)
        sd = load_file(in_path / "projector.safetensors")
        mod.load_state_dict(sd)
        return mod.to(device=device, dtype=dtype)
