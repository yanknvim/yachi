"""Runtime compatibility helpers for running Qwen3-TTS alongside Transformers 5.x."""

from __future__ import annotations

_PATCHED = False


def patch_qwen_tts_for_transformers5() -> None:
    """Apply runtime compatibility shims so `qwen-tts-hf` works with `transformers>=5.20`.

    1. Strip internal `_from_auto` kwarg forwarded into `Qwen3TTSTokenizer.from_pretrained`.
    2. Handle read-only `MimiModel.upsample` property when `Qwen3TTSTokenizerV2Encoder.__init__`
       clears unused decoder submodules (`self.upsample = None`).
    """
    global _PATCHED
    if _PATCHED:
        return

    from qwen_tts.core.models.modeling_qwen3_tts import (
        Qwen3TTSTalkerCodePredictorModelForConditionalGeneration,
        Qwen3TTSTalkerForConditionalGeneration,
    )
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Encoder,
    )
    from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    # Bridge transformers>=5.20 `cache` kwarg -> legacy `past_key_values` arg in Qwen3-TTS Talker/CodePredictor
    import functools

    def _bridge_cache_kwarg(orig_forward):
        @functools.wraps(orig_forward)
        def _wrapped_forward(self, *args, past_key_values=None, **kwargs):
            if past_key_values is None and "cache" in kwargs:
                past_key_values = kwargs.pop("cache")
            else:
                kwargs.pop("cache", None)
            return orig_forward(self, *args, past_key_values=past_key_values, **kwargs)
        return _wrapped_forward

    Qwen3TTSTalkerForConditionalGeneration.forward = _bridge_cache_kwarg(
        Qwen3TTSTalkerForConditionalGeneration.forward
    )
    Qwen3TTSTalkerCodePredictorModelForConditionalGeneration.forward = _bridge_cache_kwarg(
        Qwen3TTSTalkerCodePredictorModelForConditionalGeneration.forward
    )

    # Fix `_default_rope_parameters` registered by qwen-tts-hf when config stores `rope_theta`
    # inside `config.rope_parameters` (e.g., MimiEncoderConfig in transformers>=5.20).
    def _safe_default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
        del seq_len, layer_type
        rope_params = getattr(config, "rope_parameters", None) or {}
        base = getattr(config, "rope_theta", None) or rope_params.get("rope_theta", 10000.0)
        partial_rotary_factor = getattr(
            config, "partial_rotary_factor", rope_params.get("partial_rotary_factor", 1.0)
        )
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
                / dim
            )
        )
        return inv_freq, 1.0

    ROPE_INIT_FUNCTIONS["default"] = _safe_default_rope_parameters

    orig_from_pretrained = Qwen3TTSTokenizer.from_pretrained.__func__

    @classmethod
    def _wrapped_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        kwargs.pop("_from_auto", None)
        return orig_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)

    Qwen3TTSTokenizer.from_pretrained = _wrapped_from_pretrained

    # Allow clearing unused Mimi decoder properties when transformers exposes them as read-only
    for attr in ("upsample", "decoder_transformer", "decoder"):
        base_prop = getattr(Qwen3TTSTokenizerV2Encoder, attr, None)
        if isinstance(base_prop, property) and base_prop.fset is None:
            def _make_setter(name: str):
                def _setter(self, value):
                    if value is None:
                        self._modules.pop(name, None)
                    else:
                        self._modules[name] = value
                return _setter

            setattr(Qwen3TTSTokenizerV2Encoder, attr, property(base_prop.fget, _make_setter(attr)))

    _PATCHED = True


_BNB_PATCHED = False


def enable_low_vram_bnb_loading(max_cached_slack_gib: float = 1.5) -> None:
    """Prevent PyTorch ROCm caching allocator from hoarding freed BF16 buffers during NF4 load.

    During on-the-fly 4-bit quantization of 12B models, `Params4bit.cuda()` temporarily allocates
    BF16 weight buffers on GPU before packing them to NF4, which can push `memory_reserved` to
    ~14.6 GiB on a 16 GiB RX 9070 XT and spill into AMDGPU GTT/swap. Periodically releasing
    unused allocator cache keeps peak reserved VRAM near ~8.5 GiB with negligible overhead.
    """
    global _BNB_PATCHED
    if _BNB_PATCHED:
        return

    import functools
    import bitsandbytes as bnb
    import torch

    orig_cuda = bnb.nn.Params4bit.cuda
    slack_bytes = int(max_cached_slack_gib * (1024**3))

    @functools.wraps(orig_cuda)
    def _wrapped_cuda(self, device):
        res = orig_cuda(self, device)
        if torch.cuda.is_available():
            dev_idx = device.index if isinstance(device, torch.device) and device.index is not None else 0
            if torch.cuda.memory_reserved(dev_idx) - torch.cuda.memory_allocated(dev_idx) > slack_bytes:
                torch.cuda.empty_cache()
        return res

    bnb.nn.Params4bit.cuda = _wrapped_cuda
    _BNB_PATCHED = True

