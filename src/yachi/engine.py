"""Co-resident Yachi-12B Full-Duplex inference engine (Gemma 4 12B + FastQwen3Talker).

Runs both models simultaneously on a single 16 GB VRAM GPU (RX 9070 XT):
  - Thinker : google/gemma-4-12B-it (NF4 4-bit, ~7.3 GiB) + optional Stage 1 LoRA
  - Talker  : Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice (BF16, ~2.2 GiB) + Stage 2 ResidualHiddenProjector

Every 80 ms tick:
  1. Gemma 4 ingests `[prev_tok, A_{t,0}, A_{t,1}]` in 1 causal forward pass -> `(Y_t, h_t)`
  2. StreamingTextBridge maps emitted Gemma text tokens -> Qwen3 text token queue
  3. FastQwen3Talker advances 1 Dual-Track step (+ `alpha * Proj(h_t)`) -> 80 ms PCM @ 24 kHz
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
import pathlib
import time

import numpy as np
from peft import PeftModel
import torch
from transformers import (
    AutoConfig,
    AutoModelForMultimodalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DynamicCache,
)

from yachi.bridge import StreamingTextBridge
from yachi.compat import enable_low_vram_bnb_loading
from yachi.duplex import (
    DEFAULT_SYSTEM_PROMPT,
    SAMPLES_PER_FRAME,
    SAMPLES_PER_TICK,
    DuplexTokens,
    attach_merged_control_logit_hook,
    waveform_to_frames,
)
from yachi.fast_lora import optimize_peft_for_inference, set_lora_enabled
from yachi.talker import SAMPLES_PER_FRAME_24K, FastQwen3Talker, _sample_next_token

DEFAULT_CHAT_SYSTEM_PROMPT = (
    "あなたは日本語の音声対話AIのヤチだよ。"
    "敬語は使わず、仲の良い友達のような自然なタメ口で、短い1文でテンポよく返答してね。"
    "記号や括弧や箇条書きや絵文字は使わないでね。"
)


class DuplexState(str, Enum):
    LISTENING = "listening"
    SPEAKING = "speaking"
    BACKCHANNEL = "backchannel"
    DRAINING = "draining"  # <STOP> received normally; letting Talker finish final phonemes


@dataclass
class TickResult:
    """Output of a single 80 ms Full-Duplex engine tick."""

    tick_index: int
    state: DuplexState
    emitted_token_id: int
    emitted_label: str
    audio_out_24k: np.ndarray  # (1920,) float32 @ 24 kHz
    thinker_ms: float
    talker_ms: float
    tick_ms: float = 0.0  # Wall-clock tick latency (overlapped when pipeline=True)


class YachiDuplexEngine:
    """End-to-end 80 ms synchronous Full-Duplex speech-to-speech engine."""

    def __init__(
        self,
        *,
        thinker_model_id: str = "google/gemma-4-12B-it",
        talker_model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        lora_checkpoint: str | pathlib.Path | None = None,
        merge_lora: bool = False,
        projector_path: str | pathlib.Path | None = None,
        speaker: str = "ono_anna",
        language: str = "japanese",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        chat_system_prompt: str = DEFAULT_CHAT_SYSTEM_PROMPT,
        device: str = "cuda:0",
        warmup_talker: bool = True,
        pipeline: bool = True,
        constrain_decoding: bool = True,
        dual_mode_chat: bool = True,
        max_turn_tokens: int = 40,
        max_context_ticks: int = 160,
        keep_context_ticks: int = 36,
        vad_threshold: float = 0.012,
        barge_in_threshold: float = 0.018,
        barge_in_ticks: int = 2,
        post_speech_silence_ticks: int = 5,
        fast_forward_lead_silence: bool = True,
        lead_silence_rms_threshold: float = 0.004,
    ) -> None:
        enable_low_vram_bnb_loading()
        torch.cuda.set_device(0)
        self.device = torch.device(device)
        self.system_prompt = system_prompt
        self.chat_system_prompt = chat_system_prompt
        self.pipeline = pipeline
        self.constrain_decoding = constrain_decoding
        self.dual_mode_chat = dual_mode_chat and (lora_checkpoint is not None)
        self.max_turn_tokens = int(max_turn_tokens)
        self.max_context_ticks = int(max_context_ticks)
        self.keep_context_ticks = int(keep_context_ticks)
        self.vad_threshold = float(vad_threshold)
        self.barge_in_threshold = float(barge_in_threshold)
        self.barge_in_ticks = max(1, int(barge_in_ticks))
        self.post_speech_silence_ticks = max(2, int(post_speech_silence_ticks))
        self.fast_forward_lead_silence = bool(fast_forward_lead_silence)
        self.lead_silence_rms_threshold = float(lead_silence_rms_threshold)

        # 1) Load Gemma 4 12B Thinker in NF4 4-bit (auto-detects pre-quantized NF4 cache)
        thinker_cfg = AutoConfig.from_pretrained(thinker_model_id)
        is_pre_quantized = hasattr(thinker_cfg, "quantization_config") and thinker_cfg.quantization_config is not None
        load_kwargs = {
            "device_map": {"": 0},
            "low_cpu_mem_usage": True,
            "attn_implementation": "sdpa",
            "dtype": torch.bfloat16,
        }
        if not is_pre_quantized:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        self.gemma_tokenizer = AutoTokenizer.from_pretrained(
            lora_checkpoint if lora_checkpoint is not None else thinker_model_id
        )
        self.tokens = DuplexTokens.from_tokenizer(self.gemma_tokenizer)

        base_thinker = AutoModelForMultimodalLM.from_pretrained(thinker_model_id, **load_kwargs)
        torch.cuda.empty_cache()

        if lora_checkpoint is not None:
            thinker = PeftModel.from_pretrained(base_thinker, lora_checkpoint)
            if merge_lora:
                # Note: merging on 4-bit bnb is approximate; fast_lora preserves exact QLoRA fidelity
                thinker = thinker.merge_and_unload()
            else:
                thinker = optimize_peft_for_inference(thinker)
            self.thinker = thinker
        else:
            attach_merged_control_logit_hook(base_thinker, thinker_model_id)
            self.thinker = base_thinker
        self.thinker.eval()
        torch.cuda.empty_cache()

        # 2) Load Qwen3-TTS 0.6B Talker in BF16 alongside Gemma 4 12B
        self.talker = FastQwen3Talker(
            model_id=talker_model_id,
            device=device,
            dtype=torch.bfloat16,
            speaker=speaker,
            language=language,
            projector_path=projector_path,
        )
        torch.cuda.empty_cache()

        self.bridge = StreamingTextBridge(self.gemma_tokenizer, self.talker.tokenizer)
        self.use_hidden_residual = projector_path is not None

        # Session state
        self.state = DuplexState.LISTENING
        self._tick_idx = 0
        self._context_ticks = 0
        self._turn_tokens_emitted = 0
        self._thinker_cache: DynamicCache | None = None
        self._prompt_ids: list[int] = []
        self._context_history: deque[tuple[np.ndarray, int]] = deque(maxlen=max(1, self.keep_context_ticks))
        self._prev_tok: int | None = None
        self._recent_text_ids: list[int] = []
        self._last_audio_chunk = np.zeros(SAMPLES_PER_FRAME_24K, dtype=np.float32)

        # Dual-mode native chat state (same 12B weights with LoRA OFF during SPEAKING)
        self._chat_cache: DynamicCache | None = None
        self._chat_seq_len: int = 0
        self._chat_prev_tok: int | None = None
        self._recent_chat_ids: list[int] = []
        self._pre_roll_pcm: deque[np.ndarray] = deque(maxlen=4)
        self._user_utterance_pcm: list[np.ndarray] = []
        self._speech_active_ticks: int = 0
        self._heard_user_speech: bool = False
        self._post_speech_sil_ticks: int = 0
        self._barge_in_ticks: int = 0
        self._barge_in_buf: list[np.ndarray] = []
        self._talker_voice_started: bool = False
        self._duplex_cache_dirty: bool = False
        self._init_chat_token_templates()

        # Dual-stream 1-tick pipelining state (Thinker_t || Talker_{t-1})
        self._thinker_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self.pipeline else None
        )
        self._talker_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self.pipeline else None
        )
        self._talker_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="yachi-talker") if self.pipeline else None
        )
        # Job tuple: (q_tokens, is_eos, gemma_hidden, decode_audio, max_lead_skip_steps)
        self._pending_talker_job: tuple[list[int], bool, torch.Tensor | None, bool, int] | None = None

        if warmup_talker:
            self._warmup_talker_graphs()
        self.reset_session()

    def close(self) -> None:
        """Shut down background Talker worker thread if pipelining is enabled."""
        if self._talker_pool is not None:
            self._talker_pool.shutdown(wait=True)
            self._talker_pool = None

    def _run_talker_steps(
        self,
        q_tokens: list[int],
        is_eos: bool,
        hidden: torch.Tensor | None,
        decode_audio: bool,
        max_lead_skip_steps: int,
    ) -> tuple[object, list[int], bool]:
        """Run 1 Talker step, or fast-forward up to `max_lead_skip_steps` leading silent frames."""
        t0 = time.perf_counter()
        idx = 0
        voice_started = self._talker_voice_started
        n_steps = max(1, int(max_lead_skip_steps)) if (not voice_started and self.fast_forward_lead_silence) else 1
        t_out = None

        for step_i in range(n_steps):
            if idx < len(q_tokens):
                q_tok: int | None = q_tokens[idx]
                idx += 1
                step_eos = False
            elif is_eos:
                q_tok = None
                step_eos = True
            elif step_i == 0:
                q_tok = None
                step_eos = False
            else:
                # Never inject synthetic tts_pad mid-utterance during lead-silence fast-forward
                break

            t_out = self.talker.step(
                q_tok,
                is_eos=step_eos,
                gemma_hidden=(hidden if step_i == 0 else None),
                decode_audio=decode_audio,
            )
            if t_out.finished:
                break
            if decode_audio:
                rms = float(np.sqrt(np.mean(t_out.audio_chunk**2)))
                if rms >= self.lead_silence_rms_threshold:
                    voice_started = True
                    break
            else:
                break
            # Keep wall-clock budget safely inside the 80 ms tick
            if (time.perf_counter() - t0) * 1000.0 >= 48.0:
                break

        assert t_out is not None
        unused = q_tokens[idx:]
        return t_out, unused, voice_started

    def _run_talker_job(
        self, job: tuple[list[int], bool, torch.Tensor | None, bool, int]
    ) -> tuple[object, float, list[int], bool]:
        q_tokens, is_eos, hidden, decode_audio, max_lead_skip_steps = job
        t0 = time.perf_counter()
        assert self._talker_stream is not None
        with torch.inference_mode(), torch.cuda.stream(self._talker_stream):
            t_out, unused, voice_started = self._run_talker_steps(
                q_tokens, is_eos, hidden, decode_audio, max_lead_skip_steps
            )
            self._talker_stream.synchronize()
        return t_out, (time.perf_counter() - t0) * 1000.0, unused, voice_started

    def _reset_talker_turn(self) -> None:
        self._talker_voice_started = False
        if self.pipeline and self._talker_pool is not None and self._talker_stream is not None:
            def _do_reset() -> None:
                with torch.inference_mode(), torch.cuda.stream(self._talker_stream):
                    self.talker.reset_turn()
                self._talker_stream.synchronize()

            self._talker_pool.submit(_do_reset).result()
        else:
            self.talker.reset_turn()

    @torch.inference_mode()
    def _warmup_talker_graphs(self) -> None:
        """Warm up Talker + HIP-Graph CodePredictor + Vocoder on the exact thread/stream that runs them."""
        def _do_warmup() -> None:
            if self._talker_stream is not None:
                with torch.inference_mode(), torch.cuda.stream(self._talker_stream):
                    self.talker.reset_turn()
                    warm_ids = self.talker.tokenizer.encode("はい、了解しました", add_special_tokens=False)
                    for wid in warm_ids[:4]:
                        self.talker.step(wid, decode_audio=True)
                    self.talker.step(None, is_eos=True, decode_audio=True)
                    self.talker.reset_turn()
                self._talker_stream.synchronize()
            else:
                self.talker.reset_turn()
                warm_ids = self.talker.tokenizer.encode("はい、了解しました", add_special_tokens=False)
                for wid in warm_ids[:4]:
                    self.talker.step(wid, decode_audio=True)
                self.talker.step(None, is_eos=True, decode_audio=True)
                self.talker.reset_turn()
                torch.cuda.synchronize(self.device)

        if self.pipeline and self._talker_pool is not None:
            self._talker_pool.submit(_do_warmup).result()
        else:
            _do_warmup()

    def _init_chat_token_templates(self) -> None:
        """Precompute Gemma 4 native chat token IDs for zero-overhead dual-mode replies."""
        tok = self.gemma_tokenizer
        bos = int(tok.bos_token_id if tok.bos_token_id is not None else 2)
        eos = int(tok.eos_token_id if tok.eos_token_id is not None else 1)
        turn_start = int(tok.convert_tokens_to_ids("<|turn>"))
        turn_end = int(tok.convert_tokens_to_ids("<turn|>"))
        nl_ids = tok.encode("\n", add_special_tokens=False)
        nl = int(nl_ids[0]) if nl_ids else 107
        audio_start = int(tok.convert_tokens_to_ids("<|audio>"))
        audio_end = int(tok.convert_tokens_to_ids("<audio|>"))
        ch_start = int(tok.convert_tokens_to_ids("<|channel>"))
        ch_end = int(tok.convert_tokens_to_ids("<channel|>"))

        self._tok_eos = eos
        self._tok_turn_end = turn_end
        self._chat_sys_ids = (
            [bos, turn_start]
            + tok.encode("system", add_special_tokens=False)
            + [nl]
            + tok.encode(self.chat_system_prompt, add_special_tokens=False)
            + [turn_end, nl]
        )
        self._chat_user_open = [turn_start] + tok.encode("user", add_special_tokens=False) + [nl, audio_start]
        self._chat_model_open = (
            [audio_end, turn_end, nl, turn_start]
            + tok.encode("model", add_special_tokens=False)
            + [nl, ch_start]
            + tok.encode("thought", add_special_tokens=False)
            + [nl, ch_end]
        )
        self._chat_turn_close = [turn_end, nl]
        think_tok = int(tok.convert_tokens_to_ids("<|think|>"))
        nl_multi = [int(i) for i in range(nl, nl + 8) if tok.decode([i], skip_special_tokens=False).strip() == ""]
        self._chat_forbid_ids = sorted(
            {
                *self.tokens.control_ids,
                self.tokens.audio_id,
                audio_start,
                audio_end,
                ch_start,
                ch_end,
                turn_start,
                think_tok,
                *nl_multi,
            }
        )
        self._sentence_end_chars = ("。", "！", "？", ".", "!", "?")
        self._stray_post_punct_tokens = {"on", "thought", "model", "user"}

    def _run_thinker_stream(self, **kwargs):
        if self._thinker_stream is not None:
            with torch.cuda.stream(self._thinker_stream):
                out = self.thinker(**kwargs)
            self._thinker_stream.synchronize()
            return out
        return self.thinker(**kwargs)

    @torch.inference_mode()
    def _reset_duplex_cache(self) -> None:
        set_lora_enabled(self.thinker, True)
        self._duplex_cache_dirty = False
        self._context_ticks = 0
        self._prev_tok = None
        self._context_history.clear()
        cache = DynamicCache()
        out = self._run_thinker_stream(
            input_ids=torch.tensor([self._prompt_ids], device=self.device, dtype=torch.long),
            cache=cache,
            use_cache=True,
        )
        self._thinker_cache = out.past_key_values

    @torch.inference_mode()
    def _reset_chat_cache(self) -> None:
        set_lora_enabled(self.thinker, False)
        cache = DynamicCache()
        out = self._run_thinker_stream(
            input_ids=torch.tensor([self._chat_sys_ids], device=self.device, dtype=torch.long),
            cache=cache,
            use_cache=True,
        )
        self._chat_cache = out.past_key_values
        self._chat_seq_len = len(self._chat_sys_ids)
        self._chat_prev_tok = None
        set_lora_enabled(self.thinker, True)

    @torch.inference_mode()
    def _close_chat_turn(self) -> None:
        if self._chat_cache is None:
            return
        set_lora_enabled(self.thinker, False)
        out = self._run_thinker_stream(
            input_ids=torch.tensor([self._chat_turn_close], device=self.device, dtype=torch.long),
            cache=self._chat_cache,
            use_cache=True,
        )
        self._chat_cache = out.past_key_values
        self._chat_seq_len += len(self._chat_turn_close)
        self._chat_prev_tok = None
        set_lora_enabled(self.thinker, True)

    @torch.inference_mode()
    def _start_chat_reply(
        self,
        user_wav_16k: np.ndarray,
        *,
        temperature: float,
        top_k: int,
        top_p: int | float,
        repetition_penalty: float,
        do_sample: bool,
    ) -> int:
        """Prefill user's spoken audio into native Base Gemma 4 chat cache (LoRA OFF) and sample token 0."""
        # Reset chat KV cache if multi-turn history grows past ~1,400 tokens
        if self._chat_cache is None or self._chat_seq_len > 1400:
            self._reset_chat_cache()

        frames = waveform_to_frames(user_wav_16k)  # (N_frames, 640)
        n_frames = int(frames.shape[0])
        ids = self._chat_user_open + [self.tokens.audio_id] * n_frames + self._chat_model_open

        set_lora_enabled(self.thinker, False)
        if self._thinker_stream is not None:
            with torch.cuda.stream(self._thinker_stream):
                feats = torch.from_numpy(frames).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
                mask = torch.ones(1, n_frames, device=self.device, dtype=torch.bool)
                out = self.thinker(
                    input_ids=torch.tensor([ids], device=self.device, dtype=torch.long),
                    input_features=feats,
                    input_features_mask=mask,
                    cache=self._chat_cache,
                    use_cache=True,
                )
                self._chat_cache = out.past_key_values
                self._chat_seq_len += len(ids)
                lg = out.logits[:, -1].clone()
                forbid = [i for i in self._chat_forbid_ids if 0 <= i < lg.shape[-1]]
                lg[:, forbid] = float("-inf")
                lg[:, [self._tok_turn_end, self._tok_eos]] = float("-inf")
                nid = int(
                    _sample_next_token(
                        lg, temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample
                    ).item()
                )
            self._thinker_stream.synchronize()
        else:
            feats = torch.from_numpy(frames).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
            mask = torch.ones(1, n_frames, device=self.device, dtype=torch.bool)
            out = self.thinker(
                input_ids=torch.tensor([ids], device=self.device, dtype=torch.long),
                input_features=feats,
                input_features_mask=mask,
                cache=self._chat_cache,
                use_cache=True,
            )
            self._chat_cache = out.past_key_values
            self._chat_seq_len += len(ids)
            lg = out.logits[:, -1].clone()
            forbid = [i for i in self._chat_forbid_ids if 0 <= i < lg.shape[-1]]
            lg[:, forbid] = float("-inf")
            lg[:, [self._tok_turn_end, self._tok_eos]] = float("-inf")
            nid = int(
                _sample_next_token(
                    lg, temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample
                ).item()
            )
        return nid

    @torch.inference_mode()
    def reset_session(self) -> None:
        """Initialize a fresh conversation by prefilling the system prompt into Gemma 4 KV cache."""
        self.state = DuplexState.LISTENING
        self._tick_idx = 0
        self._context_ticks = 0
        self._turn_tokens_emitted = 0
        self._prev_tok = None
        self._recent_text_ids.clear()
        self._recent_chat_ids.clear()
        self._context_history.clear()
        self._pre_roll_pcm.clear()
        self._user_utterance_pcm.clear()
        self._speech_active_ticks = 0
        self._heard_user_speech = False
        self._post_speech_sil_ticks = 0
        self._barge_in_ticks = 0
        self._barge_in_buf.clear()
        self._last_audio_chunk = np.zeros(SAMPLES_PER_FRAME_24K, dtype=np.float32)
        self._pending_talker_job = None
        self.bridge.reset()
        self._reset_talker_turn()

        prompt_ids: list[int] = []
        if self.gemma_tokenizer.bos_token_id is not None:
            prompt_ids.append(int(self.gemma_tokenizer.bos_token_id))
        if self.system_prompt:
            prompt_ids.extend(self.gemma_tokenizer.encode(self.system_prompt + "\n", add_special_tokens=False))
        self._prompt_ids = prompt_ids

        self._reset_duplex_cache()
        if self.dual_mode_chat:
            self._reset_chat_cache()

    @torch.inference_mode()
    def _roll_thinker_kv_cache(self) -> None:
        """Safely roll Gemma 4 KV cache to `[system_prompt + recent ticks]` to prevent long-session drift."""
        hist = list(self._context_history)
        if not hist:
            cache = DynamicCache()
            ids = list(self._prompt_ids)
            feats = None
            mask = None
            self._prev_tok = None
            new_ticks = 0
        else:
            ids = list(self._prompt_ids)
            frame_list: list[np.ndarray] = []
            for idx, (frames_2x640, tok_id) in enumerate(hist):
                ids.extend([self.tokens.audio_id, self.tokens.audio_id])
                frame_list.append(frames_2x640)
                if idx < len(hist) - 1:
                    ids.append(tok_id)
                else:
                    self._prev_tok = tok_id
            feats_np = np.concatenate(frame_list, axis=0)  # (2*k, 640)
            feats = torch.from_numpy(feats_np).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
            mask = torch.ones(1, feats_np.shape[0], device=self.device, dtype=torch.bool)
            cache = DynamicCache()
            new_ticks = len(hist)

        kwargs: dict = {
            "input_ids": torch.tensor([ids], device=self.device, dtype=torch.long),
            "cache": cache,
            "use_cache": True,
        }
        if feats is not None:
            kwargs["input_features"] = feats
            kwargs["input_features_mask"] = mask

        if self._thinker_stream is not None:
            with torch.cuda.stream(self._thinker_stream):
                out = self.thinker(**kwargs)
            self._thinker_stream.synchronize()
        else:
            out = self.thinker(**kwargs)
        self._thinker_cache = out.past_key_values
        self._context_ticks = new_ticks

    @staticmethod
    def apply_state_constraints(
        logits: torch.Tensor,
        state: DuplexState,
        tokens: DuplexTokens,
        *,
        turn_tokens_emitted: int = 0,
        max_turn_tokens: int = 64,
    ) -> torch.Tensor:
        """Constrain Thinker logits to the valid Full-Duplex state transitions (dense 12.5 Hz text)."""
        out = logits.clone()
        if state in (DuplexState.LISTENING, DuplexState.DRAINING):
            # Only control decisions (<SIL>, <SPEAK>, <BC>) are valid while not actively generating text
            allowed = torch.tensor(
                [tokens.sil_id, tokens.speak_id, tokens.bc_id], device=out.device, dtype=torch.long
            )
            masked = torch.full_like(out, float("-inf"))
            masked[:, allowed] = out[:, allowed]
            return masked

        # SPEAKING or BACKCHANNEL: emit dense text tokens every 80 ms until <STOP>
        if turn_tokens_emitted >= max_turn_tokens:
            masked = torch.full_like(out, float("-inf"))
            masked[:, tokens.stop_id] = out[:, tokens.stop_id]
            return masked

        forbid = [tokens.sil_id, tokens.speak_id, tokens.bc_id, tokens.audio_id]
        if turn_tokens_emitted == 0:
            forbid.append(tokens.stop_id)
        forbid = [i for i in forbid if 0 <= i < out.shape[-1]]
        out[:, forbid] = float("-inf")
        return out

    @torch.inference_mode()
    def flush_pending_audio(self) -> np.ndarray | None:
        """Execute any final queued pipelined Talker frame (useful at EOF in offline WAV mode)."""
        if self._pending_talker_job is None:
            return None
        job = self._pending_talker_job
        self._pending_talker_job = None
        if self.pipeline and self._talker_stream is not None:
            t_out, _, unused, voice_started = self._run_talker_job(job)
            self._talker_voice_started = voice_started
            if unused:
                self.bridge.push_front_qwen_tokens(unused)
            if t_out.finished:
                self.state = DuplexState.LISTENING
            self._last_audio_chunk = t_out.audio_chunk
            return t_out.audio_chunk
        return None

    @staticmethod
    def apply_text_repetition_penalty(
        logits: torch.Tensor,
        recent_text_ids: list[int],
        control_ids: list[int],
        penalty: float = 1.2,
    ) -> torch.Tensor:
        """Apply repetition penalty ONLY to recently emitted text tokens (never control tokens)."""
        if penalty == 1.0 or not recent_text_ids:
            return logits
        ctrl = set(control_ids)
        penalize = sorted({tid for tid in recent_text_ids[-32:] if tid not in ctrl})
        if not penalize:
            return logits
        out = logits.clone()
        idx = torch.tensor(penalize, device=out.device, dtype=torch.long)
        vals = out[0, idx]
        out[0, idx] = torch.where(vals < 0, vals * penalty, vals / penalty)
        return out

    def _decode_one_chat_token(
        self,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        do_sample: bool,
    ) -> int:
        """Decode exactly 1 next token from Base Gemma 4 chat cache (caller ensures LoRA OFF)."""
        if self._chat_prev_tok is None:
            return self._tok_turn_end
        step_in = torch.tensor([[self._chat_prev_tok]], device=self.device, dtype=torch.long)
        if self._thinker_stream is not None:
            with torch.cuda.stream(self._thinker_stream):
                out = self.thinker(input_ids=step_in, cache=self._chat_cache, use_cache=True)
                self._chat_cache = out.past_key_values
                self._chat_seq_len += 1
                lg = self.apply_text_repetition_penalty(
                    out.logits[:, -1],
                    self._recent_chat_ids,
                    [self._tok_turn_end, self._tok_eos],
                    penalty=repetition_penalty,
                )
                forbid = [i for i in self._chat_forbid_ids if 0 <= i < lg.shape[-1]]
                lg[:, forbid] = float("-inf")
                nid = int(
                    _sample_next_token(
                        lg, temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample
                    ).item()
                )
            self._thinker_stream.synchronize()
            return nid

        out = self.thinker(input_ids=step_in, cache=self._chat_cache, use_cache=True)
        self._chat_cache = out.past_key_values
        self._chat_seq_len += 1
        lg = self.apply_text_repetition_penalty(
            out.logits[:, -1],
            self._recent_chat_ids,
            [self._tok_turn_end, self._tok_eos],
            penalty=repetition_penalty,
        )
        forbid = [i for i in self._chat_forbid_ids if 0 <= i < lg.shape[-1]]
        lg[:, forbid] = float("-inf")
        nid = int(
            _sample_next_token(
                lg, temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample
            ).item()
        )
        torch.cuda.synchronize(self.device)
        return nid

    @torch.inference_mode()
    def _step_tick_dual_mode(
        self,
        wav: np.ndarray,
        *,
        hard_barge_in_on_stop: bool,
        decode_audio: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        do_sample: bool,
    ) -> TickResult:
        """Dual-mode single-model 80 ms tick: Stage 1 LoRA (LISTENING) + Base Gemma 4 (SPEAKING)."""
        t_tick0 = time.perf_counter()

        # Launch previous tick's Talker job concurrently when pipelining is enabled
        talker_fut: Future | None = None
        if self.pipeline and self._pending_talker_job is not None:
            assert self._talker_pool is not None
            job = self._pending_talker_job
            self._pending_talker_job = None
            talker_fut = self._talker_pool.submit(self._run_talker_job, job)

        user_rms = float(np.sqrt(np.mean(wav**2)))
        audio_chunk = np.zeros(SAMPLES_PER_FRAME_24K, dtype=np.float32)
        talker_ms = 0.0

        # ------------------------------------------------------------------
        # MODE A: SPEAKING -> Base Gemma 4 chat decode (LoRA OFF, ~34 ms/tok)
        # ------------------------------------------------------------------
        if self.state == DuplexState.SPEAKING:
            # Track barge-in from user microphone (default 2 consecutive active ticks = 160 ms)
            if user_rms >= self.barge_in_threshold:
                self._barge_in_ticks += 1
                self._barge_in_buf.append(wav.copy())
            else:
                self._barge_in_ticks = 0
                self._barge_in_buf.clear()

            if hard_barge_in_on_stop and self._barge_in_ticks >= self.barge_in_ticks:
                t_th0 = time.perf_counter()
                self._close_chat_turn()
                self._reset_duplex_cache()
                thinker_ms = (time.perf_counter() - t_th0) * 1000.0
                if talker_fut is not None:
                    t_out, talker_ms, _, _ = talker_fut.result()
                    audio_chunk = t_out.audio_chunk
                fade_src = audio_chunk if np.any(audio_chunk) else self._last_audio_chunk
                audio_chunk = FastQwen3Talker.apply_barge_in_fade(fade_src)
                self.bridge.reset()
                self._reset_talker_turn()
                self._pending_talker_job = None
                self.state = DuplexState.LISTENING
                self._turn_tokens_emitted = 0
                self._user_utterance_pcm = list(self._barge_in_buf)
                self._heard_user_speech = True
                self._speech_active_ticks = len(self._barge_in_buf)
                self._post_speech_sil_ticks = 0
                self._barge_in_ticks = 0
                self._barge_in_buf.clear()
                self._last_audio_chunk = audio_chunk
                res = TickResult(
                    tick_index=self._tick_idx,
                    state=self.state,
                    emitted_token_id=self.tokens.stop_id,
                    emitted_label="<STOP>",
                    audio_out_24k=audio_chunk,
                    thinker_ms=thinker_ms,
                    talker_ms=talker_ms,
                    tick_ms=(time.perf_counter() - t_tick0) * 1000.0,
                )
                self._tick_idx += 1
                return res

            # Decode 1 token (or 2 pre-onset tokens while fast-forwarding Talker leading silence)
            set_lora_enabled(self.thinker, False)
            t0 = time.perf_counter()
            decoded_nids: list[int] = []
            hit_turn_end = False
            max_gen = 2 if (self.fast_forward_lead_silence and not self._talker_voice_started) else 1
            for _ in range(max_gen):
                if self._turn_tokens_emitted + len(decoded_nids) >= self.max_turn_tokens or self._chat_prev_tok is None:
                    hit_turn_end = True
                    break
                nid = self._decode_one_chat_token(
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    do_sample=do_sample,
                )
                if nid in (self._tok_turn_end, self._tok_eos):
                    hit_turn_end = True
                    break
                # Catch stray Gemma 4 channel-leak tokens (e.g. 'on'/'thought') right after sentence punctuation
                prev_txt = (
                    self.gemma_tokenizer.decode([self._chat_prev_tok], skip_special_tokens=False)
                    if self._chat_prev_tok is not None
                    else ""
                )
                cur_txt = self.gemma_tokenizer.decode([nid], skip_special_tokens=False)
                if prev_txt.rstrip().endswith(self._sentence_end_chars) and (
                    cur_txt.strip().lower() in self._stray_post_punct_tokens
                ):
                    hit_turn_end = True
                    break
                decoded_nids.append(nid)
                self._chat_prev_tok = nid
                self._recent_chat_ids.append(nid)
                # Guard wall-clock budget before taking an extra pre-onset decode step
                if (time.perf_counter() - t0) * 1000.0 >= 46.0:
                    break
            thinker_ms = (time.perf_counter() - t0) * 1000.0

            # Join previous tick's Talker output & restore any unconsumed tokens to front of bridge
            if talker_fut is not None:
                t_out, talker_ms, unused, voice_started = talker_fut.result()
                self._talker_voice_started = voice_started
                if unused:
                    self.bridge.push_front_qwen_tokens(unused)
                audio_chunk = t_out.audio_chunk
                if t_out.finished:
                    self.state = DuplexState.LISTENING
                    if self._duplex_cache_dirty:
                        self._reset_duplex_cache()

            for nid in decoded_nids:
                self._turn_tokens_emitted += 1
                self.bridge.push_gemma_token(nid)

            if hit_turn_end or self._turn_tokens_emitted >= self.max_turn_tokens:
                self._close_chat_turn()
                self._duplex_cache_dirty = True
                self.state = DuplexState.DRAINING
                self._turn_tokens_emitted = 0
                self._heard_user_speech = False
                self._user_utterance_pcm.clear()
                self._speech_active_ticks = 0
                self._post_speech_sil_ticks = 0
                self._barge_in_ticks = 0
                self._barge_in_buf.clear()
                max_skip = 3 if (self.fast_forward_lead_silence and not self._talker_voice_started) else 1
                q_rem = self.bridge.pop_qwen_tokens(max_skip)
                eos_now = self.bridge.pending_count == 0
                if self.pipeline:
                    self._pending_talker_job = (q_rem, eos_now, None, decode_audio, max_skip)
                else:
                    t1 = time.perf_counter()
                    t_out, unused, voice_started = self._run_talker_steps(
                        q_rem, eos_now, None, decode_audio, max_skip
                    )
                    self._talker_voice_started = voice_started
                    if unused:
                        self.bridge.push_front_qwen_tokens(unused)
                    audio_chunk = t_out.audio_chunk
                    if t_out.finished:
                        self.state = DuplexState.LISTENING
                        if self._duplex_cache_dirty:
                            self._reset_duplex_cache()
                    talker_ms = (time.perf_counter() - t1) * 1000.0
                emitted_id = self.tokens.stop_id
                emitted_label = (
                    (self.gemma_tokenizer.decode(decoded_nids, skip_special_tokens=False) + " <STOP>")
                    if decoded_nids
                    else "<STOP>"
                )
            else:
                max_skip = 2 if (self.fast_forward_lead_silence and not self._talker_voice_started) else 1
                q_toks = self.bridge.pop_qwen_tokens(max_skip)
                if self.pipeline:
                    self._pending_talker_job = (q_toks, False, None, decode_audio, max_skip)
                else:
                    t1 = time.perf_counter()
                    t_out, unused, voice_started = self._run_talker_steps(
                        q_toks, False, None, decode_audio, max_skip
                    )
                    self._talker_voice_started = voice_started
                    if unused:
                        self.bridge.push_front_qwen_tokens(unused)
                    audio_chunk = t_out.audio_chunk
                    if t_out.finished:
                        self.state = DuplexState.LISTENING
                    talker_ms = (time.perf_counter() - t1) * 1000.0
                emitted_id = decoded_nids[-1]
                emitted_label = self.gemma_tokenizer.decode(decoded_nids, skip_special_tokens=False)

            self._last_audio_chunk = audio_chunk
            res = TickResult(
                tick_index=self._tick_idx,
                state=self.state,
                emitted_token_id=emitted_id,
                emitted_label=emitted_label,
                audio_out_24k=audio_chunk,
                thinker_ms=thinker_ms,
                talker_ms=talker_ms,
                tick_ms=(time.perf_counter() - t_tick0) * 1000.0,
            )
            self._tick_idx += 1
            return res

        # ------------------------------------------------------------------
        # MODE B1: DRAINING -> Talker finish + fast barge-in monitor (no redundant 12B LoRA step)
        # ------------------------------------------------------------------
        if self.state == DuplexState.DRAINING:
            self._pre_roll_pcm.append(wav.copy())
            if user_rms >= self.barge_in_threshold:
                self._barge_in_ticks += 1
                self._barge_in_buf.append(wav.copy())
            else:
                self._barge_in_ticks = 0
                self._barge_in_buf.clear()

            if hard_barge_in_on_stop and self._barge_in_ticks >= self.barge_in_ticks:
                if talker_fut is not None:
                    t_out, talker_ms, _, _ = talker_fut.result()
                    audio_chunk = t_out.audio_chunk
                fade_src = audio_chunk if np.any(audio_chunk) else self._last_audio_chunk
                audio_chunk = FastQwen3Talker.apply_barge_in_fade(fade_src)
                self.bridge.reset()
                self._reset_talker_turn()
                self._pending_talker_job = None
                if self._duplex_cache_dirty:
                    self._reset_duplex_cache()
                self.state = DuplexState.LISTENING
                self._user_utterance_pcm = list(self._barge_in_buf)
                self._heard_user_speech = True
                self._speech_active_ticks = len(self._barge_in_buf)
                self._post_speech_sil_ticks = 0
                self._barge_in_ticks = 0
                self._barge_in_buf.clear()
                self._last_audio_chunk = audio_chunk
                res = TickResult(
                    tick_index=self._tick_idx,
                    state=self.state,
                    emitted_token_id=self.tokens.stop_id,
                    emitted_label="<STOP>",
                    audio_out_24k=audio_chunk,
                    thinker_ms=0.0,
                    talker_ms=talker_ms,
                    tick_ms=(time.perf_counter() - t_tick0) * 1000.0,
                )
                self._tick_idx += 1
                return res

            if talker_fut is not None:
                t_out, talker_ms, unused, voice_started = talker_fut.result()
                self._talker_voice_started = voice_started
                if unused:
                    self.bridge.push_front_qwen_tokens(unused)
                audio_chunk = t_out.audio_chunk
                if t_out.finished:
                    self.state = DuplexState.LISTENING
                    if self._duplex_cache_dirty:
                        self._reset_duplex_cache()

            if self.state == DuplexState.DRAINING:
                max_skip = 3 if (self.fast_forward_lead_silence and not self._talker_voice_started) else 1
                q_rem = self.bridge.pop_qwen_tokens(max_skip)
                eos_now = self.bridge.pending_count == 0
                if self.pipeline:
                    self._pending_talker_job = (q_rem, eos_now, None, decode_audio, max_skip)
                else:
                    t1 = time.perf_counter()
                    t_out, unused, voice_started = self._run_talker_steps(
                        q_rem, eos_now, None, decode_audio, max_skip
                    )
                    self._talker_voice_started = voice_started
                    if unused:
                        self.bridge.push_front_qwen_tokens(unused)
                    audio_chunk = t_out.audio_chunk
                    if t_out.finished:
                        self.state = DuplexState.LISTENING
                        if self._duplex_cache_dirty:
                            self._reset_duplex_cache()
                    talker_ms = (time.perf_counter() - t1) * 1000.0

            self._last_audio_chunk = audio_chunk
            res = TickResult(
                tick_index=self._tick_idx,
                state=self.state,
                emitted_token_id=self.tokens.sil_id,
                emitted_label="<SIL>",
                audio_out_24k=audio_chunk,
                thinker_ms=0.0,
                talker_ms=talker_ms,
                tick_ms=(time.perf_counter() - t_tick0) * 1000.0,
            )
            self._tick_idx += 1
            return res

        # ------------------------------------------------------------------
        # MODE B2: LISTENING -> Stage 1 v2 LoRA turn-taking (LoRA ON)
        # ------------------------------------------------------------------
        if self._duplex_cache_dirty:
            self._reset_duplex_cache()
        if user_rms >= self.vad_threshold:
            if not self._heard_user_speech and self._speech_active_ticks == 0:
                self._user_utterance_pcm = list(self._pre_roll_pcm)
            self._speech_active_ticks += 1
            self._post_speech_sil_ticks = 0
            if self._speech_active_ticks >= 2:
                self._heard_user_speech = True
            if len(self._user_utterance_pcm) < 150:
                self._user_utterance_pcm.append(wav.copy())
        else:
            self._speech_active_ticks = 0
            if self._heard_user_speech:
                self._post_speech_sil_ticks += 1
                if len(self._user_utterance_pcm) < 150:
                    self._user_utterance_pcm.append(wav.copy())
        self._pre_roll_pcm.append(wav.copy())

        frames = wav.reshape(1, 2, SAMPLES_PER_FRAME)
        set_lora_enabled(self.thinker, True)
        t0 = time.perf_counter()
        if self._thinker_stream is not None:
            with torch.cuda.stream(self._thinker_stream):
                f_pair = torch.from_numpy(frames).to(self.device, dtype=torch.bfloat16)
                f_mask = torch.ones(1, 2, device=self.device, dtype=torch.bool)
                step_ids = (
                    torch.tensor([[self.tokens.audio_id, self.tokens.audio_id]], device=self.device)
                    if self._prev_tok is None
                    else torch.tensor([[self._prev_tok, self.tokens.audio_id, self.tokens.audio_id]], device=self.device)
                )
                out = self.thinker(
                    input_ids=step_ids,
                    input_features=f_pair,
                    input_features_mask=f_mask,
                    cache=self._thinker_cache,
                    use_cache=True,
                )
                self._thinker_cache = out.past_key_values
                lg = self.apply_state_constraints(out.logits[:, -1], self.state, self.tokens)
                # Suppress unprompted <SPEAK>/<BC> in quiet room or mid-word; allow after >=160ms pause
                if not self._heard_user_speech or self._post_speech_sil_ticks < 2:
                    lg[:, [self.tokens.speak_id, self.tokens.bc_id]] = float("-inf")
                else:
                    lg[:, self.tokens.bc_id] = float("-inf")
                emitted_id = int(lg.argmax(dim=-1).item())
            self._thinker_stream.synchronize()
        else:
            f_pair = torch.from_numpy(frames).to(self.device, dtype=torch.bfloat16)
            f_mask = torch.ones(1, 2, device=self.device, dtype=torch.bool)
            step_ids = (
                torch.tensor([[self.tokens.audio_id, self.tokens.audio_id]], device=self.device)
                if self._prev_tok is None
                else torch.tensor([[self._prev_tok, self.tokens.audio_id, self.tokens.audio_id]], device=self.device)
            )
            out = self.thinker(
                input_ids=step_ids,
                input_features=f_pair,
                input_features_mask=f_mask,
                cache=self._thinker_cache,
                use_cache=True,
            )
            self._thinker_cache = out.past_key_values
            lg = self.apply_state_constraints(out.logits[:, -1], self.state, self.tokens)
            if not self._heard_user_speech or self._post_speech_sil_ticks < 2:
                lg[:, [self.tokens.speak_id, self.tokens.bc_id]] = float("-inf")
            else:
                lg[:, self.tokens.bc_id] = float("-inf")
            emitted_id = int(lg.argmax(dim=-1).item())
            torch.cuda.synchronize(self.device)
        thinker_ms = (time.perf_counter() - t0) * 1000.0

        # Silence-tail fallback: guarantee 100% response after post_speech_silence_ticks (default 400 ms)
        if self._heard_user_speech and self._post_speech_sil_ticks >= self.post_speech_silence_ticks:
            emitted_id = self.tokens.speak_id

        self._prev_tok = emitted_id

        # Join any trailing Talker output left over from the previous tick
        if talker_fut is not None:
            t_out, talker_ms, unused, voice_started = talker_fut.result()
            self._talker_voice_started = voice_started
            if unused:
                self.bridge.push_front_qwen_tokens(unused)
            audio_chunk = t_out.audio_chunk

        if emitted_id == self.tokens.speak_id and self._user_utterance_pcm:
            # Transition LISTENING -> SPEAKING via Base Gemma 4 native audio chat prefill!
            t_pre = time.perf_counter()
            u_wav = np.concatenate(self._user_utterance_pcm)
            self._user_utterance_pcm.clear()
            self._heard_user_speech = False
            self._speech_active_ticks = 0
            self._post_speech_sil_ticks = 0
            self._barge_in_ticks = 0
            self._barge_in_buf.clear()
            self._recent_chat_ids.clear()
            self.bridge.reset()
            self._reset_talker_turn()

            first_tok = self._start_chat_reply(
                u_wav,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
            )
            thinker_ms += (time.perf_counter() - t_pre) * 1000.0
            self.state = DuplexState.SPEAKING
            self._chat_prev_tok = first_tok
            self._recent_chat_ids.append(first_tok)
            self._turn_tokens_emitted = 1
            self.bridge.push_gemma_token(first_tok)
            max_skip = 2 if self.fast_forward_lead_silence else 1
            q_toks = self.bridge.pop_qwen_tokens(max_skip)
            if self.pipeline:
                self._pending_talker_job = (q_toks, False, None, decode_audio, max_skip)
            else:
                t1 = time.perf_counter()
                t_out, unused, voice_started = self._run_talker_steps(
                    q_toks, False, None, decode_audio, max_skip
                )
                self._talker_voice_started = voice_started
                if unused:
                    self.bridge.push_front_qwen_tokens(unused)
                audio_chunk = t_out.audio_chunk
                talker_ms = (time.perf_counter() - t1) * 1000.0
            emitted_label = "<SPEAK> " + self.gemma_tokenizer.decode([first_tok], skip_special_tokens=False)
        else:
            emitted_label = "<SIL>"
            # Keep duplex listener KV cache bounded during long idle periods
            self._context_history.append((frames[0].copy(), emitted_id))
            self._context_ticks += 1
            if self.max_context_ticks > 0 and self._context_ticks >= self.max_context_ticks:
                if not self._heard_user_speech:
                    self._reset_duplex_cache()

        self._last_audio_chunk = audio_chunk
        res = TickResult(
            tick_index=self._tick_idx,
            state=self.state,
            emitted_token_id=emitted_id,
            emitted_label=emitted_label,
            audio_out_24k=audio_chunk,
            thinker_ms=thinker_ms,
            talker_ms=talker_ms,
            tick_ms=(time.perf_counter() - t_tick0) * 1000.0,
        )
        self._tick_idx += 1
        return res

    @torch.inference_mode()
    def step_tick(
        self,
        user_pcm_80ms: np.ndarray,
        *,
        hard_barge_in_on_stop: bool = True,
        decode_audio: bool = True,
        temperature: float = 0.75,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        do_sample: bool = True,
    ) -> TickResult:
        """Process one 80 ms user audio chunk (1280 samples @ 16 kHz) and emit 80 ms audio @ 24 kHz."""
        wav = np.asarray(user_pcm_80ms, dtype=np.float32).reshape(-1)
        if len(wav) < SAMPLES_PER_TICK:
            wav = np.pad(wav, (0, SAMPLES_PER_TICK - len(wav)))
        else:
            wav = wav[:SAMPLES_PER_TICK]

        if self.dual_mode_chat:
            return self._step_tick_dual_mode(
                wav,
                hard_barge_in_on_stop=hard_barge_in_on_stop,
                decode_audio=decode_audio,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
            )

        t_tick0 = time.perf_counter()

        # When pipelining is enabled, launch previous tick's Talker job on talker_stream concurrently
        talker_fut: Future | None = None
        if self.pipeline and self._pending_talker_job is not None:
            assert self._talker_pool is not None
            job = self._pending_talker_job
            self._pending_talker_job = None
            talker_fut = self._talker_pool.submit(self._run_talker_job, job)

        frames = wav.reshape(1, 2, SAMPLES_PER_FRAME)

        # 1) Thinker 1-pass causal step (on thinker_stream if pipelined)
        if self.pipeline and self._thinker_stream is not None:
            t0 = time.perf_counter()
            with torch.cuda.stream(self._thinker_stream):
                f_pair = torch.from_numpy(frames).to(self.device, dtype=torch.bfloat16)
                f_mask = torch.ones(1, 2, device=self.device, dtype=torch.bool)
                if self._prev_tok is None:
                    step_ids = torch.tensor([[self.tokens.audio_id, self.tokens.audio_id]], device=self.device)
                else:
                    step_ids = torch.tensor(
                        [[self._prev_tok, self.tokens.audio_id, self.tokens.audio_id]], device=self.device
                    )
                out = self.thinker(
                    input_ids=step_ids,
                    input_features=f_pair,
                    input_features_mask=f_mask,
                    cache=self._thinker_cache,
                    use_cache=True,
                    output_hidden_states=self.use_hidden_residual,
                )
                self._thinker_cache = out.past_key_values
                step_logits = self.apply_text_repetition_penalty(
                    out.logits[:, -1],
                    self._recent_text_ids,
                    self.tokens.control_ids,
                    penalty=repetition_penalty,
                )
                if self.constrain_decoding:
                    step_logits = self.apply_state_constraints(
                        step_logits,
                        self.state,
                        self.tokens,
                        turn_tokens_emitted=self._turn_tokens_emitted,
                        max_turn_tokens=self.max_turn_tokens,
                    )
                emitted_id = int(
                    _sample_next_token(
                        step_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        do_sample=do_sample,
                    ).item()
                )
                gemma_hidden = out.hidden_states[-1][:, -1:, :].clone() if self.use_hidden_residual else None
            self._thinker_stream.synchronize()
            thinker_ms = (time.perf_counter() - t0) * 1000.0
        else:
            f_pair = torch.from_numpy(frames).to(self.device, dtype=torch.bfloat16)
            f_mask = torch.ones(1, 2, device=self.device, dtype=torch.bool)
            if self._prev_tok is None:
                step_ids = torch.tensor([[self.tokens.audio_id, self.tokens.audio_id]], device=self.device)
            else:
                step_ids = torch.tensor(
                    [[self._prev_tok, self.tokens.audio_id, self.tokens.audio_id]], device=self.device
                )
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            out = self.thinker(
                input_ids=step_ids,
                input_features=f_pair,
                input_features_mask=f_mask,
                cache=self._thinker_cache,
                use_cache=True,
                output_hidden_states=self.use_hidden_residual,
            )
            self._thinker_cache = out.past_key_values
            step_logits = self.apply_text_repetition_penalty(
                out.logits[:, -1],
                self._recent_text_ids,
                self.tokens.control_ids,
                penalty=repetition_penalty,
            )
            if self.constrain_decoding:
                step_logits = self.apply_state_constraints(
                    step_logits,
                    self.state,
                    self.tokens,
                    turn_tokens_emitted=self._turn_tokens_emitted,
                    max_turn_tokens=self.max_turn_tokens,
                )
            emitted_id = int(
                _sample_next_token(
                    step_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                ).item()
            )
            gemma_hidden = out.hidden_states[-1][:, -1:, :] if self.use_hidden_residual else None
            torch.cuda.synchronize(self.device)
            thinker_ms = (time.perf_counter() - t0) * 1000.0

        if emitted_id not in self.tokens.control_ids:
            self._recent_text_ids.append(emitted_id)
        self._prev_tok = emitted_id
        ctrl_label = self.tokens.id_to_label(emitted_id)
        emitted_label = (
            ctrl_label
            if ctrl_label is not None
            else self.gemma_tokenizer.decode([emitted_id], skip_special_tokens=False)
        )

        # 2) Full-Duplex state transitions & Talker step
        audio_chunk = np.zeros(SAMPLES_PER_FRAME_24K, dtype=np.float32)
        talker_ms = 0.0

        if self.pipeline:
            # Join tick t-1's concurrent Talker output first
            if talker_fut is not None:
                t_out, talker_ms, unused, voice_started = talker_fut.result()
                self._talker_voice_started = voice_started
                if unused:
                    self.bridge.push_front_qwen_tokens(unused)
                audio_chunk = t_out.audio_chunk
                if t_out.finished and self.state in (
                    DuplexState.SPEAKING,
                    DuplexState.BACKCHANNEL,
                    DuplexState.DRAINING,
                ):
                    self.state = DuplexState.LISTENING

            # Apply tick t state transitions and queue tick t's Talker job for tick t+1
            if emitted_id in (self.tokens.speak_id, self.tokens.bc_id):
                self.state = DuplexState.SPEAKING if emitted_id == self.tokens.speak_id else DuplexState.BACKCHANNEL
                self._turn_tokens_emitted = 0
                self.bridge.reset()
                self._reset_talker_turn()
                self._pending_talker_job = None

            elif emitted_id == self.tokens.stop_id:
                if self.state in (DuplexState.SPEAKING, DuplexState.BACKCHANNEL):
                    if hard_barge_in_on_stop and self.bridge.pending_count > 0:
                        fade_src = audio_chunk if np.any(audio_chunk) else self._last_audio_chunk
                        audio_chunk = FastQwen3Talker.apply_barge_in_fade(fade_src)
                        self.bridge.reset()
                        self._reset_talker_turn()
                        self._pending_talker_job = None
                        self.state = DuplexState.LISTENING
                    else:
                        self.state = DuplexState.DRAINING
                        self._pending_talker_job = ([], True, gemma_hidden, decode_audio, 1)
                self._turn_tokens_emitted = 0

            elif emitted_id == self.tokens.sil_id:
                if self.state in (DuplexState.SPEAKING, DuplexState.BACKCHANNEL):
                    q_toks = self.bridge.pop_qwen_tokens(1)
                    self._pending_talker_job = (q_toks, False, gemma_hidden, decode_audio, 1)
                elif self.state == DuplexState.DRAINING:
                    self._pending_talker_job = ([], True, gemma_hidden, decode_audio, 1)

            else:
                if self.state in (DuplexState.SPEAKING, DuplexState.BACKCHANNEL):
                    self._turn_tokens_emitted += 1
                    self.bridge.push_gemma_token(emitted_id)
                    q_toks = self.bridge.pop_qwen_tokens(1)
                    self._pending_talker_job = (q_toks, False, gemma_hidden, decode_audio, 1)
        else:
            torch.cuda.synchronize(self.device)
            t1 = time.perf_counter()

            if emitted_id in (self.tokens.speak_id, self.tokens.bc_id):
                self.state = DuplexState.SPEAKING if emitted_id == self.tokens.speak_id else DuplexState.BACKCHANNEL
                self._turn_tokens_emitted = 0
                self.bridge.reset()
                self.talker.reset_turn()

            elif emitted_id == self.tokens.stop_id:
                if self.state in (DuplexState.SPEAKING, DuplexState.BACKCHANNEL):
                    if hard_barge_in_on_stop and self.bridge.pending_count > 0:
                        # Barge-in cutoff: fade out immediately and yield floor
                        audio_chunk = FastQwen3Talker.apply_barge_in_fade(self._last_audio_chunk)
                        self.bridge.reset()
                        self.talker.reset_turn()
                        self.state = DuplexState.LISTENING
                    else:
                        # Natural utterance completion: send tts_eos and drain remaining frames
                        self.state = DuplexState.DRAINING
                        t_out = self.talker.step(
                            None, is_eos=True, gemma_hidden=gemma_hidden, decode_audio=decode_audio
                        )
                        audio_chunk = t_out.audio_chunk
                        if t_out.finished:
                            self.state = DuplexState.LISTENING
                self._turn_tokens_emitted = 0

            elif emitted_id == self.tokens.sil_id:
                if self.state in (DuplexState.SPEAKING, DuplexState.BACKCHANNEL):
                    q_tok = self.bridge.pop_qwen_token()
                    t_out = self.talker.step(
                        q_tok, is_eos=False, gemma_hidden=gemma_hidden, decode_audio=decode_audio
                    )
                    audio_chunk = t_out.audio_chunk
                    if t_out.finished:
                        self.state = DuplexState.LISTENING
                elif self.state == DuplexState.DRAINING:
                    t_out = self.talker.step(
                        None, is_eos=True, gemma_hidden=gemma_hidden, decode_audio=decode_audio
                    )
                    audio_chunk = t_out.audio_chunk
                    if t_out.finished:
                        self.state = DuplexState.LISTENING

            else:
                # Emitted a text token
                if self.state in (DuplexState.SPEAKING, DuplexState.BACKCHANNEL):
                    self._turn_tokens_emitted += 1
                    self.bridge.push_gemma_token(emitted_id)
                    q_tok = self.bridge.pop_qwen_token()
                    t_out = self.talker.step(
                        q_tok, is_eos=False, gemma_hidden=gemma_hidden, decode_audio=decode_audio
                    )
                    audio_chunk = t_out.audio_chunk
                    if t_out.finished:
                        self.state = DuplexState.LISTENING

            torch.cuda.synchronize(self.device)
            talker_ms = (time.perf_counter() - t1) * 1000.0

        # Track context history and roll KV cache safely during idle LISTENING
        self._context_history.append((frames[0].copy(), emitted_id))
        self._context_ticks += 1
        if self.max_context_ticks > 0 and self._context_ticks >= self.max_context_ticks:
            user_rms = float(np.sqrt(np.mean(wav**2)))
            if self.state == DuplexState.LISTENING and (
                user_rms < 0.015 or self._context_ticks >= self.max_context_ticks + 40
            ):
                self._roll_thinker_kv_cache()

        tick_ms = (time.perf_counter() - t_tick0) * 1000.0
        self._last_audio_chunk = audio_chunk

        res = TickResult(
            tick_index=self._tick_idx,
            state=self.state,
            emitted_token_id=emitted_id,
            emitted_label=emitted_label,
            audio_out_24k=audio_chunk,
            thinker_ms=thinker_ms,
            talker_ms=talker_ms,
            tick_ms=tick_ms,
        )
        self._tick_idx += 1
        return res
