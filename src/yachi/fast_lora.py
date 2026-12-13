"""Fast zero-overhead inference wrapper for NF4 QLoRA + PEFT TrainableTokens on ROCm.

Why not merge QLoRA into BF16 and re-quantize to 4-bit NF4?
  On a 12B model, Stage 1 QLoRA deltas have RMS ~3e-4 vs base weight RMS ~1.7e-2 (50x smaller
  than a single 4-bit NF4 quantization bin). Re-quantizing `W + dW` back to NF4 loses ~88% of
  the LoRA direction (measured cos=0.1165 on Gemma 4 12B).

Instead, `optimize_peft_for_inference()` keeps the base NF4 weights untouched and:
  1. Merges BF16 `TrainableTokensWrapper` (`embed_tokens` + tied `lm_head`) via in-place
     `index_copy` — eliminates PEFT's 1.88 GiB per-tick embedding table copy with zero loss.
  2. Replaces all 328 PEFT `LoraLayer` Python wrappers with `FastNF4LoRALinear` (pre-transposed,
     pre-scaled BF16 buffers + `torch.addmm`), and fuses shared-input `A` projections across
     `(q_proj, k_proj, v_proj)` and `(gate_proj, up_proj)` to eliminate ~140 matmul launches/tick
     without monkey-patching HF Attention/MLP forward methods.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _SharedInputLoRAGroup:
    """Shares a single fused `x @ A_cat` matmul across sibling projections with the same input `x`.

    The leader (e.g. `q_proj` or `gate_proj`) always recomputes `x @ A_cat` on every forward pass
    and caches the result for the trailing siblings (`k_proj`, `v_proj` / `up_proj`) within the
    same forward call (verified by Python object identity `x is self._last_x`), then releases the
    reference on the final sibling so no activation tensor is retained between steps.
    """

    __slots__ = ("a_cat", "_last_x", "_last_h")

    def __init__(self, a_t_list: list[torch.Tensor]) -> None:
        self.a_cat = torch.cat(a_t_list, dim=1).contiguous()
        self._last_x: torch.Tensor | None = None
        self._last_h: torch.Tensor | None = None

    def project(
        self,
        x: torch.Tensor,
        col_start: int,
        col_end: int,
        *,
        is_leader: bool,
        is_last: bool,
    ) -> torch.Tensor:
        if is_leader or x is not self._last_x or self._last_h is None:
            h_all = torch.matmul(x.reshape(-1, x.shape[-1]), self.a_cat)
            if not is_last:
                self._last_x = x
                self._last_h = h_all
            else:
                self._last_x = None
                self._last_h = None
        else:
            h_all = self._last_h
            if is_last:
                self._last_x = None
                self._last_h = None
        return h_all[:, col_start:col_end]


class FastNF4LoRALinear(nn.Module):
    """Minimal-dispatch NF4 Linear + pre-scaled BF16 rank-r LoRA residual."""

    def __init__(
        self,
        base_layer: nn.Module,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        *,
        shared_group: _SharedInputLoRAGroup | None = None,
        col_start: int = 0,
        col_end: int = 0,
        is_leader: bool = False,
        is_last: bool = False,
        enabled_flag: list[bool] | None = None,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._shared_group = shared_group
        self._col_start = col_start
        self._col_end = col_end
        self._is_leader = is_leader
        self._is_last = is_last
        self._enabled_flag = enabled_flag if enabled_flag is not None else [True]
        if shared_group is None:
            self.register_buffer("a_t", lora_a.detach().to(torch.bfloat16).t().contiguous())
        else:
            self.register_buffer("a_t", None)
        self.register_buffer("b_t", (lora_b.detach().float() * scaling).to(torch.bfloat16).t().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self._enabled_flag[0]:
            return out
        if self._shared_group is not None:
            h = self._shared_group.project(
                x, self._col_start, self._col_end, is_leader=self._is_leader, is_last=self._is_last
            )
        else:
            h = torch.matmul(x.reshape(-1, x.shape[-1]), self.a_t)
        merged = torch.addmm(out.reshape(-1, out.shape[-1]), h, self.b_t)
        return merged.reshape(out.shape)


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Zero-overhead O(1) toggle for all FastNF4LoRALinear adapters on an optimized model."""
    flag = getattr(model, "_fast_lora_enabled_flag", None)
    if flag is not None:
        flag[0] = bool(enabled)
        return
    for mod in model.modules():
        if isinstance(mod, FastNF4LoRALinear):
            mod._enabled_flag[0] = bool(enabled)


def _fuse_sibling_group(
    parent: nn.Module,
    attr_names: tuple[str, ...],
    adapter_name: str,
    enabled_flag: list[bool],
) -> set[int]:
    """Replace a tuple of sibling PEFT LoraLayers sharing one input with fused FastNF4LoRALinear."""
    mods: list[tuple[str, nn.Module]] = []
    for attr in attr_names:
        m = getattr(parent, attr, None)
        if m is not None and hasattr(m, "lora_A") and adapter_name in m.lora_A:
            mods.append((attr, m))
    if len(mods) < 2:
        return set()

    a_t_list = [m.lora_A[adapter_name].weight.detach().to(torch.bfloat16).t().contiguous() for _, m in mods]
    group = _SharedInputLoRAGroup(a_t_list)
    col = 0
    done_ids: set[int] = set()
    n = len(mods)
    for idx, ((attr, m), a_t) in enumerate(zip(mods, a_t_list)):
        r = a_t.shape[1]
        fast = FastNF4LoRALinear(
            m.base_layer,
            m.lora_A[adapter_name].weight,
            m.lora_B[adapter_name].weight,
            float(m.scaling[adapter_name]),
            shared_group=group,
            col_start=col,
            col_end=col + r,
            is_leader=(idx == 0),
            is_last=(idx == n - 1),
            enabled_flag=enabled_flag,
        )
        setattr(parent, attr, fast)
        done_ids.add(id(m))
        col += r
    return done_ids


def optimize_peft_for_inference(peft_model: nn.Module, adapter_name: str = "default") -> nn.Module:
    """Unwrap a PEFT QLoRA + TrainableTokens model into a fast inference nn.Module in-place."""
    base = peft_model.base_model.model

    # 1) Merge BF16 TrainableTokensWrapper cleanly into embed_tokens & unwrap tied lm_head
    emb = base.get_input_embeddings()
    if hasattr(emb, "token_adapter"):
        ta = emb.token_adapter
        if adapter_name in ta.trainable_tokens_delta:
            idx = torch.tensor(ta.token_indices[adapter_name], dtype=torch.long, device=ta.base_layer.weight.device)
            delta = ta.trainable_tokens_delta[adapter_name].detach().to(ta.base_layer.weight.dtype)
            with torch.no_grad():
                ta.base_layer.weight.data[idx] = delta
        if hasattr(base, "model") and hasattr(base.model, "language_model"):
            base.model.language_model.embed_tokens = ta.base_layer
        else:
            base.set_input_embeddings(ta.base_layer)

    lm_head = base.get_output_embeddings()
    if hasattr(lm_head, "token_adapter"):
        base.lm_head = lm_head.token_adapter.base_layer

    # 2) Fuse sibling shared-input projections: (q_proj, k_proj, v_proj) and (gate_proj, up_proj)
    enabled_flag = [True]
    base._fast_lora_enabled_flag = enabled_flag  # type: ignore[attr-defined]
    handled: set[int] = set()
    for _name, mod in list(base.named_modules()):
        if hasattr(mod, "q_proj") and hasattr(mod, "k_proj"):
            # Skip fusing k/v on KV-shared layers where k_proj/v_proj are not invoked
            if not getattr(mod, "is_kv_shared_layer", False):
                handled |= _fuse_sibling_group(mod, ("q_proj", "k_proj", "v_proj"), adapter_name, enabled_flag)
        if hasattr(mod, "gate_proj") and hasattr(mod, "up_proj"):
            handled |= _fuse_sibling_group(mod, ("gate_proj", "up_proj"), adapter_name, enabled_flag)

    # 3) Replace all remaining PEFT LoraLayers (o_proj, down_proj, kv-shared q_proj, etc.)
    for name, mod in list(base.named_modules()):
        if id(mod) in handled:
            continue
        if hasattr(mod, "lora_A") and adapter_name in mod.lora_A:
            parent_path, attr = name.rsplit(".", 1)
            parent = base.get_submodule(parent_path)
            fast = FastNF4LoRALinear(
                mod.base_layer,
                mod.lora_A[adapter_name].weight,
                mod.lora_B[adapter_name].weight,
                float(mod.scaling[adapter_name]),
                enabled_flag=enabled_flag,
            )
            setattr(parent, attr, fast)

    return base
