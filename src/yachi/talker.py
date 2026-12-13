"""High-speed 1-step (80 ms / 12.5 Hz) Dual-Track engine for Qwen3-TTS-12Hz-0.6B-CustomVoice.

Replaces Hugging Face's high-overhead nested `code_predictor.generate()` loop (~420 ms/frame)
with a direct PyTorch step loop (single-token KV cache + pre-masked SDPA + causal rolling
12 Hz vocoder), targeting ~20-35 ms per 80 ms audio frame on RX 9070 XT.

Also includes the native Stage 2 Method C hook (`ResidualHiddenProjector`) for adding
Gemma 4 12B hidden states onto the Dual-Track input embedding.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from yachi.compat import patch_qwen_tts_for_transformers5
from yachi.projector import ResidualHiddenProjector

TTS_SAMPLE_RATE = 24_000
SAMPLES_PER_FRAME_24K = 1920  # 24000 Hz / 12.5 Hz = 80 ms


@dataclass
class TalkerStepOutput:
    """Output of a single 80 ms (12.5 Hz) Talker step."""

    codes: torch.Tensor | None  # (16,) long on GPU, or None on EOS / waiting
    audio_chunk: np.ndarray  # (1920,) float32 @ 24 kHz (zeros if waiting/finished)
    finished: bool  # True when Talker emitted codec_eos


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> torch.Tensor:
    """Fast GPU token sampling (shape `(1, V)` -> `(1, 1)` long) with zero HF wrapper overhead."""
    if not do_sample or temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        top_vals, top_idx = torch.topk(scaled, top_k, dim=-1, sorted=True)
        if 0.0 < top_p < 1.0:
            probs = F.softmax(top_vals, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[:, 1:] = remove_mask[:, :-1].clone()
            remove_mask[:, 0] = False
            top_vals = top_vals.masked_fill(remove_mask, float("-inf"))
        probs = F.softmax(top_vals, dim=-1)
        next_in_top = torch.multinomial(probs, num_samples=1)
        return top_idx.gather(-1, next_in_top)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        next_in_sorted = torch.multinomial(probs, num_samples=1)
        return sorted_idx.gather(-1, next_in_sorted)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class FastQwen3Talker:
    """Direct 12.5 Hz step-by-step Dual-Track Qwen3-TTS Talker + Causal 12 Hz Vocoder."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        *,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        speaker: str = "ono_anna",
        language: str = "japanese",
        left_context_frames: int = 12,
        compile_code_predictor: bool = True,
        compile_vocoder: bool | None = None,
        compile_talker_backbone: bool | None = None,
        max_turn_frames: int = 512,
        projector: ResidualHiddenProjector | None = None,
        projector_path: str | pathlib.Path | None = None,
    ) -> None:
        patch_qwen_tts_for_transformers5()
        from qwen_tts import Qwen3TTSModel

        self.device = torch.device(device)
        self.dtype = dtype
        self.left_context_frames = left_context_frames
        self._compile_vocoder = compile_code_predictor if compile_vocoder is None else compile_vocoder
        self._compile_talker_backbone = (
            compile_code_predictor if compile_talker_backbone is None else compile_talker_backbone
        )
        self._max_talker_len = int(max_turn_frames)

        tts = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        self.tts_wrapper = tts
        self.model = tts.model
        self.talker = tts.model.talker
        self.code_predictor = tts.model.talker.code_predictor
        self.vocoder = tts.model.speech_tokenizer.model.decoder
        self.tokenizer = tts.processor.tokenizer
        self.config = tts.model.config
        self.talker_config = tts.model.config.talker_config

        self.talker.eval()
        self.vocoder.eval()

        # Optional Stage 2 Method C Residual Hidden Projector (default: zero-init no-op)
        if projector is not None:
            self.projector = projector.to(device=self.device, dtype=self.dtype).eval()
        elif projector_path is not None:
            self.projector = ResidualHiddenProjector.from_pretrained(
                projector_path, device=self.device, dtype=self.dtype
            ).eval()
        else:
            self.projector = ResidualHiddenProjector(
                thinker_dim=3840,
                talker_dim=int(self.talker_config.hidden_size),
                init_gate=0.0,
            ).to(device=self.device, dtype=self.dtype).eval()

        # Precompute special text & codec embeddings + suppress mask + CodePredictor RoPE once
        self._num_code_groups = int(self.talker_config.num_code_groups)
        self._codec_eos_id = int(self.talker_config.codec_eos_token_id)
        self._vocab_size = int(self.talker_config.vocab_size)
        self._precompute_static_embeddings()
        self._init_fast_talker_backbone(compile_graph=self._compile_talker_backbone)
        self._init_fast_code_predictor(compile_graph=compile_code_predictor)
        self._init_fast_vocoder(compile_graph=self._compile_vocoder)

        # Runtime turn state
        self._speaker = speaker
        self._language = language
        self._prefix_embeds: torch.Tensor | None = None
        self._talker_cache: DynamicCache | None = None
        self._talker_pos: int = 0
        self._past_hidden: torch.Tensor | None = None
        self._pending_code0: torch.Tensor | None = None
        self._started: bool = False
        self._eos_sent_to_text_track: bool = False
        self._finished: bool = False
        self._recent_code0: list[int] = []
        self._code_history: list[torch.Tensor] = []  # list of (16,) tensors for causal vocoder

        self.reset_turn(speaker=speaker, language=language)

    @torch.no_grad()
    def _precompute_static_embeddings(self) -> None:
        special_ids = torch.tensor(
            [[self.config.tts_bos_token_id, self.config.tts_eos_token_id, self.config.tts_pad_token_id]],
            device=self.device,
            dtype=torch.long,
        )
        tts_bos, tts_eos, tts_pad = self.talker.text_projection(
            self.talker.get_text_embeddings()(special_ids)
        ).chunk(3, dim=1)
        self._tts_bos_embed = tts_bos  # (1, 1, D)
        self._tts_eos_embed = tts_eos
        self._tts_pad_embed = tts_pad

        # Role header: "<|im_start|>assistant\n" (first 3 tokens)
        role_ids = self.tokenizer("<|im_start|>assistant\n", return_tensors="pt").input_ids[:, :3].to(self.device)
        self._role_embed = self.talker.text_projection(self.talker.get_text_embeddings()(role_ids))

        codec_bos_id = torch.tensor([[self.talker_config.codec_bos_id]], device=self.device, dtype=torch.long)
        self._codec_bos_embed = self.talker.get_input_embeddings()(codec_bos_id)

        # Mask out control codec tokens [vocab_size-1024 .. vocab_size) except codec_eos_token_id
        suppress = torch.zeros(self._vocab_size, device=self.device, dtype=torch.bool)
        suppress[self._vocab_size - 1024 :] = True
        suppress[self._codec_eos_id] = False
        self._suppress_mask = suppress

        # Single-token unmasked SDPA dict (skips HF create_causal_mask overhead on decode steps)
        self._no_mask_dict = {"full_attention": None, "sliding_attention": None}

    @torch.no_grad()
    def _build_turn_prefix(self, speaker: str, language: str) -> torch.Tensor:
        """Build the 9-token speaker+language prefix preceding the first text token."""
        spk_key = speaker.lower()
        if spk_key not in self.talker_config.spk_id:
            raise ValueError(f"Unknown speaker {speaker!r}; available: {sorted(self.talker_config.spk_id)}")
        spk_id = self.talker_config.spk_id[spk_key]
        speaker_embed = self.talker.get_input_embeddings()(
            torch.tensor([[spk_id]], device=self.device, dtype=torch.long)
        )

        lang_key = language.lower()
        if lang_key == "auto":
            codec_ids = [
                self.talker_config.codec_nothink_id,
                self.talker_config.codec_think_bos_id,
                self.talker_config.codec_think_eos_id,
            ]
        else:
            if lang_key not in self.talker_config.codec_language_id:
                raise ValueError(f"Unknown language {language!r}")
            lang_id = self.talker_config.codec_language_id[lang_key]
            codec_ids = [
                self.talker_config.codec_think_id,
                self.talker_config.codec_think_bos_id,
                lang_id,
                self.talker_config.codec_think_eos_id,
            ]

        c0 = self.talker.get_input_embeddings()(torch.tensor([codec_ids], device=self.device, dtype=torch.long))
        c_pad = self.talker.get_input_embeddings()(
            torch.tensor([[self.talker_config.codec_pad_id]], device=self.device, dtype=torch.long)
        )
        codec_prefix = torch.cat([c0, speaker_embed, c_pad], dim=1)  # length = len(codec_ids) + 2

        n_pad = codec_prefix.shape[1] - 1
        text_prefix = torch.cat([self._tts_pad_embed.expand(-1, n_pad, -1), self._tts_bos_embed], dim=1)
        return torch.cat([self._role_embed, text_prefix + codec_prefix], dim=1)

    def reset_turn(self, *, speaker: str | None = None, language: str | None = None) -> None:
        """Reset Talker KV cache and vocoder history for a fresh speaking turn or barge-in stop."""
        if speaker is not None:
            self._speaker = speaker
        if language is not None:
            self._language = language
        self._prefix_embeds = self._build_turn_prefix(self._speaker, self._language)
        if self._compile_talker_backbone:
            self._talker_k_cache.zero_()
            self._talker_v_cache.zero_()
            self._talker_cache = None
        else:
            self._talker_cache = DynamicCache()
        self._talker_pos = 0
        self._past_hidden = None
        self._pending_code0 = None
        self._started = False
        self._eos_sent_to_text_track = False
        self._finished = False
        self._recent_code0.clear()
        self._code_history.clear()

    def _embed_text_token(self, token_id: int) -> torch.Tensor:
        tid = torch.tensor([[int(token_id)]], device=self.device, dtype=torch.long)
        return self.talker.text_projection(self.talker.get_text_embeddings()(tid))

    def _apply_codec0_constraints(
        self,
        logits: torch.Tensor,
        *,
        repetition_penalty: float = 1.05,
        forbid_eos: bool = False,
    ) -> torch.Tensor:
        logits = logits.clone()
        logits[:, self._suppress_mask] = float("-inf")
        if forbid_eos:
            logits[:, self._codec_eos_id] = float("-inf")
        if repetition_penalty != 1.0 and self._recent_code0:
            uniq = torch.tensor(list(set(self._recent_code0[-64:])), device=self.device, dtype=torch.long)
            vals = logits[0, uniq]
            logits[0, uniq] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        return logits

    @staticmethod
    def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return (x * cos) + (torch.cat((-x2, x1), dim=-1) * sin)

    @torch.no_grad()
    def _init_fast_talker_backbone(self, *, compile_graph: bool) -> None:
        """Build a fused-weight Static-KV + manual HIP-Graph decode path for the 28-layer Talker."""
        if not compile_graph:
            self._talker_graph = None
            return

        tm = self.talker.model
        cfg = self.talker_config
        num_layers = len(tm.layers)
        num_heads = int(cfg.num_attention_heads)
        num_kv = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // num_heads)
        gqa_rep = num_heads // num_kv
        q_dim = num_heads * head_dim
        kv_dim = num_kv * head_dim
        inter_dim = int(cfg.intermediate_size)
        scale = 1.0 / math.sqrt(head_dim)
        max_len = self._max_talker_len

        self._talker_qkv_ws = [
            torch.cat(
                [layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight], dim=0
            )
            .detach()
            .contiguous()
            for layer in tm.layers
        ]
        self._talker_gu_ws = [
            torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0).detach().contiguous()
            for layer in tm.layers
        ]

        dummy_h = torch.zeros(1, max_len, cfg.hidden_size, device=self.device, dtype=self.dtype)
        pos_3d = torch.arange(max_len, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        cos_3d, sin_3d = tm.rotary_emb(dummy_h, pos_3d)
        self._talker_cos_all = cos_3d[0].detach().contiguous()  # (1, max_len, head_dim)
        self._talker_sin_all = sin_3d[0].detach().contiguous()
        self._talker_arange = torch.arange(max_len, device=self.device, dtype=torch.long)

        self._talker_k_cache = torch.zeros(
            (num_layers, num_kv, max_len, head_dim), device=self.device, dtype=self.dtype
        )
        self._talker_v_cache = torch.zeros(
            (num_layers, num_kv, max_len, head_dim), device=self.device, dtype=self.dtype
        )

        # Store dimensions for prefill
        self._talker_dims = (num_heads, num_kv, head_dim, gqa_rep, q_dim, kv_dim, inter_dim)

        def _decode_step(embed_1: torch.Tensor, pos_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            cos_h = self._talker_cos_all[:, pos_idx].unsqueeze(1)  # (1, 1, 1, head_dim)
            sin_h = self._talker_sin_all[:, pos_idx].unsqueeze(1)
            mask_bias = torch.where(self._talker_arange <= pos_idx, 0.0, float("-inf")).to(embed_1.dtype).view(
                1, 1, max_len
            )
            h = embed_1
            for li, layer in enumerate(tm.layers):
                res = h
                h_n = layer.input_layernorm(h)
                attn = layer.self_attn
                qkv = F.linear(h_n, self._talker_qkv_ws[li])
                q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
                q = attn.q_norm(q.view(1, 1, num_heads, head_dim)).transpose(1, 2)
                k = attn.k_norm(k.view(1, 1, num_kv, head_dim)).transpose(1, 2)
                v = v.view(num_kv, 1, head_dim)
                q = FastQwen3Talker._apply_rotary(q, cos_h, sin_h).view(num_kv, gqa_rep, head_dim)
                k = FastQwen3Talker._apply_rotary(k, cos_h, sin_h).view(num_kv, 1, head_dim)
                self._talker_k_cache[li].index_copy_(1, pos_idx, k)
                self._talker_v_cache[li].index_copy_(1, pos_idx, v)
                scores = torch.bmm(q, self._talker_k_cache[li].transpose(1, 2)) * scale + mask_bias
                probs = F.softmax(scores.float(), dim=-1).to(embed_1.dtype)
                a_out = torch.bmm(probs, self._talker_v_cache[li]).reshape(1, 1, q_dim)
                h = res + attn.o_proj(a_out)
                gu = F.linear(layer.post_attention_layernorm(h), self._talker_gu_ws[li])
                g, u = gu.split([inter_dim, inter_dim], dim=-1)
                h = h + layer.mlp.down_proj(F.silu(g) * u)
            h = tm.norm(h)
            logits = self.talker.codec_head(h[:, -1])
            return h, logits

        self._talker_static_embed = torch.zeros((1, 1, cfg.hidden_size), device=self.device, dtype=self.dtype)
        self._talker_static_pos = torch.zeros((1,), device=self.device, dtype=torch.long)

        # Warmup and capture static HIP-Graph (~50 ms, zero torch.compile wait)
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                _decode_step(self._talker_static_embed, self._talker_static_pos)
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)

        self._talker_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._talker_graph):
            self._talker_static_h, self._talker_static_logits = _decode_step(
                self._talker_static_embed, self._talker_static_pos
            )
        self._talker_k_cache.zero_()
        self._talker_v_cache.zero_()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _talker_prefill_static(self, embeds: torch.Tensor) -> torch.Tensor:
        """Prefill Talker turn prefix directly into the static KV cache."""
        tm = self.talker.model
        num_heads, num_kv, head_dim, gqa_rep, q_dim, kv_dim, inter_dim = self._talker_dims
        seq_len = embeds.shape[1]
        cos = self._talker_cos_all[:, :seq_len].unsqueeze(1)
        sin = self._talker_sin_all[:, :seq_len].unsqueeze(1)
        h = embeds
        for li, layer in enumerate(tm.layers):
            res = h
            h_n = layer.input_layernorm(h)
            attn = layer.self_attn
            qkv = F.linear(h_n, self._talker_qkv_ws[li])
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            q = attn.q_norm(q.view(1, seq_len, num_heads, head_dim)).transpose(1, 2)
            k = attn.k_norm(k.view(1, seq_len, num_kv, head_dim)).transpose(1, 2)
            v = v.view(1, seq_len, num_kv, head_dim).transpose(1, 2)
            q = FastQwen3Talker._apply_rotary(q, cos, sin)
            k = FastQwen3Talker._apply_rotary(k, cos, sin)
            self._talker_k_cache[li, :, :seq_len, :] = k.squeeze(0)
            self._talker_v_cache[li, :, :seq_len, :] = v.squeeze(0)
            k_ctx = k.repeat_interleave(gqa_rep, dim=1)
            v_ctx = v.repeat_interleave(gqa_rep, dim=1)
            a_out = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=True)
            h = res + attn.o_proj(a_out.transpose(1, 2).reshape(1, seq_len, -1))
            gu = F.linear(layer.post_attention_layernorm(h), self._talker_gu_ws[li])
            g, u = gu.split([inter_dim, inter_dim], dim=-1)
            h = h + layer.mlp.down_proj(F.silu(g) * u)
        return tm.norm(h)

    @torch.no_grad()
    def _init_fast_vocoder(self, *, compile_graph: bool) -> None:
        """Optionally HIP-Graph compile fixed-window W=(left_context+1) 12 Hz Vocoder."""
        voc = self.vocoder

        def _voc_last_frame(codes_w: torch.Tensor) -> torch.Tensor:
            return voc(codes_w)[0, 0, -SAMPLES_PER_FRAME_24K:]

        self._voc_decode_fn = (
            torch.compile(_voc_last_frame, mode="reduce-overhead") if compile_graph else _voc_last_frame
        )

    @torch.no_grad()
    def _init_fast_code_predictor(self, *, compile_graph: bool) -> None:
        """Build a pure-tensor 15-step CodePredictor (and optionally HIP-Graph compile it)."""
        cp = self.code_predictor
        cp_model = cp.model
        cp_embeds = cp_model.get_input_embeddings()
        proj = cp.small_to_mtp_projection
        talker_embed = self.talker.get_input_embeddings()

        num_layers = len(cp_model.layers)
        num_heads = int(cp_model.config.num_attention_heads)
        num_kv = int(cp_model.config.num_key_value_heads)
        head_dim = int(getattr(cp_model.config, "head_dim", None) or cp_model.config.hidden_size // num_heads)
        gqa_rep = num_heads // num_kv
        n_groups = self._num_code_groups

        dummy_h = torch.zeros(1, n_groups + 1, cp_model.config.hidden_size, device=self.device, dtype=self.dtype)
        pos_all = torch.arange(n_groups + 1, device=self.device, dtype=torch.long).unsqueeze(0)
        cos_all, sin_all = cp_model.rotary_emb(dummy_h, pos_all)
        cos_all = cos_all.detach()
        sin_all = sin_all.detach()

        def _cp_rollout(
            past_hidden: torch.Tensor,
            code0: torch.Tensor,
            inv_temp: float,
            top_k: int,
            do_sample: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            k_cache = torch.empty((num_layers, 1, num_kv, n_groups + 1, head_dim), device=code0.device, dtype=past_hidden.dtype)
            v_cache = torch.empty((num_layers, 1, num_kv, n_groups + 1, head_dim), device=code0.device, dtype=past_hidden.dtype)

            def _cp_step(h: torch.Tensor, pos_start: int, seq_len: int) -> torch.Tensor:
                cos = cos_all[:, pos_start : pos_start + seq_len].unsqueeze(1)
                sin = sin_all[:, pos_start : pos_start + seq_len].unsqueeze(1)
                for li, layer in enumerate(cp_model.layers):
                    res = h
                    h_n = layer.input_layernorm(h)
                    attn = layer.self_attn
                    q = attn.q_norm(attn.q_proj(h_n).view(1, seq_len, num_heads, head_dim)).transpose(1, 2)
                    k = attn.k_norm(attn.k_proj(h_n).view(1, seq_len, num_kv, head_dim)).transpose(1, 2)
                    v = attn.v_proj(h_n).view(1, seq_len, num_kv, head_dim).transpose(1, 2)
                    q = FastQwen3Talker._apply_rotary(q, cos, sin)
                    k = FastQwen3Talker._apply_rotary(k, cos, sin)
                    k_cache[li, :, :, pos_start : pos_start + seq_len] = k
                    v_cache[li, :, :, pos_start : pos_start + seq_len] = v
                    k_ctx = k_cache[li, :, :, : pos_start + seq_len].repeat_interleave(gqa_rep, dim=1)
                    v_ctx = v_cache[li, :, :, : pos_start + seq_len].repeat_interleave(gqa_rep, dim=1)
                    a_out = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=(seq_len > 1))
                    h = res + attn.o_proj(a_out.transpose(1, 2).reshape(1, seq_len, -1))
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                return cp_model.norm(h)

            def _pick(logits: torch.Tensor) -> torch.Tensor:
                if not do_sample or inv_temp <= 0.0:
                    return logits.argmax(dim=-1, keepdim=True)
                scaled = logits.float() * inv_temp
                if top_k > 0:
                    top_vals, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < top_vals[:, -1:], float("-inf"))
                # Static-graph Gumbel-Max sampling (zero CPU sync, HIP-Graph friendly)
                gumbel = -torch.empty_like(scaled).exponential_().log()
                return (scaled + gumbel).argmax(dim=-1, keepdim=True)

            code0_emb = talker_embed(code0)
            codec_sum = code0_emb
            h0 = _cp_step(proj(torch.cat([past_hidden, code0_emb], dim=1)), 0, 2)
            sub_tok = _pick(cp.lm_head[0](h0[:, -1]))
            codes = [code0, sub_tok]

            for q in range(1, n_groups - 1):
                sub_emb = cp_embeds[q - 1](sub_tok)
                codec_sum = codec_sum + sub_emb
                hq = _cp_step(proj(sub_emb), q + 1, 1)
                sub_tok = _pick(cp.lm_head[q](hq[:, -1]))
                codes.append(sub_tok)

            codec_sum = codec_sum + cp_embeds[n_groups - 2](sub_tok)
            return torch.cat(codes, dim=-1).squeeze(0), codec_sum

        self._cp_rollout = (
            torch.compile(_cp_rollout, mode="reduce-overhead") if compile_graph else _cp_rollout
        )

    @torch.inference_mode()
    def _predict_subcodes(
        self,
        past_hidden: torch.Tensor,
        code0: torch.Tensor,
        *,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast 15-step CodePredictor rollout (HIP-Graph compiled pure-tensor path, ~13 ms/frame)."""
        del top_p  # Gumbel top-k keeps the HIP graph 100% static without dynamic sort/cumsum
        inv_temp = (1.0 / temperature) if (do_sample and temperature > 0.0) else 0.0
        codes_16, codec_sum = self._cp_rollout(past_hidden, code0, inv_temp, top_k, do_sample)
        return codes_16.clone(), codec_sum.clone()

    @torch.inference_mode()
    def _decode_latest_frame(self, codes_16: torch.Tensor) -> np.ndarray:
        """Causal sliding-window decode of the newest 12.5 Hz frame -> 80 ms (1920 samples) @ 24 kHz."""
        self._code_history.append(codes_16)
        max_win = self.left_context_frames + 1
        window = self._code_history[-max_win:]
        if self._compile_vocoder and len(window) < max_win:
            # Left-replicate frame 0 to keep fixed W=13 for HIP-Graph (SNR ~35 dB vs eager)
            window = [window[0]] * (max_win - len(window)) + window
        codes_tensor = torch.stack(window, dim=-1).unsqueeze(0).contiguous()  # (1, 16, W)
        # Disable MIOpen/cuDNN on ROCm for 1D causal ConvNet: avoids slow GemmFwdRest fallback;
        # combined with fixed W=13 HIP-Graph, cuts decode from ~18.6 ms down to ~3.8 ms.
        with torch.backends.cudnn.flags(enabled=False):
            chunk = self._voc_decode_fn(codes_tensor).float().cpu().numpy()
        return chunk

    @torch.inference_mode()
    def step(
        self,
        text_token_id: int | None = None,
        *,
        is_eos: bool = False,
        gemma_hidden: torch.Tensor | None = None,
        decode_audio: bool = True,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
        repetition_penalty: float = 1.05,
    ) -> TalkerStepOutput:
        """Advance Talker by exactly 1 tick (80 ms / 12.5 Hz).

        Call sequence for a speaking turn:
          1. Call `reset_turn()`.
          2. Feed incoming Qwen3 text tokens one per 80 ms tick (`text_token_id=<id>`).
             If Thinker hasn't emitted a new token on this tick, pass `text_token_id=None`
             (Talker receives `tts_pad_embed`).
          3. Once Thinker emits `<STOP>` (normal end of utterance), pass `is_eos=True` once
             (Talker receives `tts_eos_embed`), then keep stepping with `text_token_id=None`
             until `out.finished == True` (natural speech finish).
          4. On barge-in interruption, stop calling `step()` and call `stop_with_fade()` + `reset_turn()`.
        """
        zero_chunk = np.zeros(SAMPLES_PER_FRAME_24K, dtype=np.float32)
        if self._finished:
            return TalkerStepOutput(codes=None, audio_chunk=zero_chunk, finished=True)

        # Residual hidden-state injection (Method C; exact 0 in Stage 1)
        res_embed = None
        if gemma_hidden is not None:
            h = gemma_hidden.to(device=self.device, dtype=self.dtype)
            if h.ndim == 1:
                h = h.view(1, 1, -1)
            elif h.ndim == 2:
                h = h.unsqueeze(1)
            res_embed = self.projector(h)

        # Step 0 of turn: wait for the first text token, then prefill Talker (10 tokens)
        if not self._started:
            if text_token_id is None:
                return TalkerStepOutput(codes=None, audio_chunk=zero_chunk, finished=False)

            first_text_embed = self._embed_text_token(text_token_id)
            first_step = first_text_embed + self._codec_bos_embed
            if res_embed is not None:
                first_step = first_step + res_embed

            prefill_embeds = torch.cat([self._prefix_embeds, first_step], dim=1)
            seq_len = prefill_embeds.shape[1]

            if self._compile_talker_backbone:
                hidden_all = self._talker_prefill_static(prefill_embeds)
                self._talker_pos = seq_len
                self._past_hidden = hidden_all[:, -1:, :]
            else:
                pos_3d = torch.arange(seq_len, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
                out = self.talker.model(
                    inputs_embeds=prefill_embeds,
                    position_ids=pos_3d,
                    past_key_values=self._talker_cache,
                    use_cache=True,
                )
                self._talker_cache = out.past_key_values
                self._talker_pos = seq_len
                self._past_hidden = out.last_hidden_state[:, -1:, :]

            logits0 = self._apply_codec0_constraints(
                self.talker.codec_head(self._past_hidden[:, -1]),
                repetition_penalty=repetition_penalty,
                forbid_eos=True,
            )
            self._pending_code0 = _sample_next_token(
                logits0, temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample
            )
            self._recent_code0.append(int(self._pending_code0.item()))
            self._started = True

            # Predict all 16 codebooks for frame 0 immediately (first audio packet!)
            codes_16, codec_sum = self._predict_subcodes(
                self._past_hidden,
                self._pending_code0,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
            )
            # Cache the first frame's summed embedding for step 1
            self._last_codes_16 = codes_16
            self._last_codec_sum = codec_sum
            chunk = self._decode_latest_frame(codes_16) if decode_audio else zero_chunk
            return TalkerStepOutput(codes=codes_16, audio_chunk=chunk, finished=False)

        # Subsequent ticks (t >= 1): combine previous frame's 16-codebook sum + current text track
        if text_token_id is not None:
            text_track = self._embed_text_token(text_token_id)
        elif is_eos and not self._eos_sent_to_text_track:
            text_track = self._tts_eos_embed
            self._eos_sent_to_text_track = True
        else:
            text_track = self._tts_pad_embed

        step_embed = self._last_codec_sum + text_track
        if res_embed is not None:
            step_embed = step_embed + res_embed

        if self._compile_talker_backbone:
            if self._talker_pos >= self._max_talker_len:
                self._finished = True
                return TalkerStepOutput(codes=None, audio_chunk=zero_chunk, finished=True)
            self._talker_static_embed.copy_(step_embed)
            self._talker_static_pos.fill_(self._talker_pos)
            self._talker_graph.replay()
            self._talker_pos += 1
            self._past_hidden = self._talker_static_h.clone()
            raw_logits = self._talker_static_logits
        else:
            pos_3d = torch.full((3, 1, 1), self._talker_pos, device=self.device, dtype=torch.long)
            out = self.talker.model(
                inputs_embeds=step_embed,
                attention_mask=None,
                position_ids=pos_3d,
                past_key_values=self._talker_cache,
                use_cache=True,
            )
            self._talker_cache = out.past_key_values
            self._talker_pos += 1
            self._past_hidden = out.last_hidden_state[:, -1:, :]
            raw_logits = self.talker.codec_head(self._past_hidden[:, -1])

        logits = self._apply_codec0_constraints(
            raw_logits,
            repetition_penalty=repetition_penalty,
            forbid_eos=(not self._eos_sent_to_text_track),
        )
        next_code0 = _sample_next_token(
            logits, temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample
        )
        c0_int = int(next_code0.item())
        if c0_int == self._codec_eos_id:
            self._finished = True
            return TalkerStepOutput(codes=None, audio_chunk=zero_chunk, finished=True)

        self._recent_code0.append(c0_int)
        codes_16, codec_sum = self._predict_subcodes(
            self._past_hidden,
            next_code0,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
        )
        self._last_codes_16 = codes_16
        self._last_codec_sum = codec_sum
        chunk = self._decode_latest_frame(codes_16) if decode_audio else zero_chunk
        return TalkerStepOutput(codes=codes_16, audio_chunk=chunk, finished=False)

    def _sum_codes_embed(self, codes_16: torch.Tensor) -> torch.Tensor:
        cp_embeds = self.code_predictor.model.get_input_embeddings()
        total = self.talker.get_input_embeddings()(codes_16[0:1].view(1, 1))
        for q in range(self._num_code_groups - 1):
            total = total + cp_embeds[q](codes_16[q + 1 : q + 2].view(1, 1))
        return total

    @staticmethod
    def apply_barge_in_fade(audio_chunk: np.ndarray, fade_ms: float = 20.0) -> np.ndarray:
        """Apply a short linear fade-out to avoid audible clicks on immediate barge-in stop."""
        n_fade = min(len(audio_chunk), max(1, int(round(fade_ms * TTS_SAMPLE_RATE / 1000.0))))
        out = np.zeros_like(audio_chunk)
        ramp = np.linspace(1.0, 0.0, n_fade, dtype=np.float32)
        out[:n_fade] = audio_chunk[:n_fade] * ramp
        return out

    @torch.inference_mode()
    def synthesize_utterance(
        self,
        text: str,
        *,
        speaker: str | None = None,
        language: str | None = None,
        max_frames: int = 250,
        temperature: float = 0.7,
        top_k: int = 50,
        do_sample: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Fast offline utterance synthesis (runs Talker+CodePredictor, single batch Vocoder decode)."""
        self.reset_turn(speaker=speaker, language=language)
        text_ids = self.tokenizer.encode(text, add_special_tokens=False)
        frames: list[torch.Tensor] = []
        for i in range(max_frames):
            tid = text_ids[i] if i < len(text_ids) else None
            out = self.step(
                tid,
                is_eos=(i >= len(text_ids)),
                decode_audio=False,
                temperature=temperature,
                top_k=top_k,
                do_sample=do_sample,
            )
            if out.finished:
                break
            if out.codes is not None:
                frames.append(out.codes)
        if not frames:
            return np.zeros(SAMPLES_PER_FRAME_24K, dtype=np.float32), TTS_SAMPLE_RATE
        codes_tensor = torch.stack(frames, dim=-1).unsqueeze(0)  # (1, 16, T)
        with torch.backends.cudnn.flags(enabled=False):
            wav = self.vocoder.chunked_decode(codes_tensor, chunk_size=120, left_context_size=12)
        return wav[0, 0].float().cpu().numpy(), TTS_SAMPLE_RATE
