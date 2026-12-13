"""Yachi-12B 80 ms (12.5 Hz) synchronous Full-Duplex protocol & sequence builder.

Every Full-Duplex tick is 80 ms (12.5 Hz):
  - Input  : 2 raw 16 kHz audio frames (40 ms x 2 = 640 samples x 2 = 1280 samples)
  - Output : 1 control or text token Y_t predicted from the second audio frame A_{t,1}

Sequence layout in Gemma 4 12B (strictly causal, mm_token_type_ids=None):
  [System Prompt Tokens]
  [A_{0,0}] [A_{0,1}] [Y_0]
  [A_{1,0}] [A_{1,1}] [Y_1]
  ...
  [A_{T-1,0}] [A_{T-1,1}] [Y_{T-1}]

Control tokens reuse Gemma 4's built-in reserved vocabulary slots (<unused0>..3) so no
vocabulary resizing is needed; only those 4 rows are trained via PEFT `trainable_token_indices`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

SAMPLE_RATE = 16_000
AUDIO_FRAME_MS = 40
SAMPLES_PER_FRAME = SAMPLE_RATE * AUDIO_FRAME_MS // 1000  # 640
FRAMES_PER_TICK = 2
TICK_MS = AUDIO_FRAME_MS * FRAMES_PER_TICK  # 80 ms
SAMPLES_PER_TICK = SAMPLES_PER_FRAME * FRAMES_PER_TICK  # 1280
TICK_HZ = 1000.0 / TICK_MS  # 12.5 Hz

DEFAULT_SYSTEM_PROMPT = (
    "あなたは日本語のフルデュプレックス音声対話アシスタントYachiです。"
    "80msごとのユーザー音声に対して、聴取継続(<unused0>)、発話開始(<unused1>)、"
    "相槌(<unused2>)、発話停止・割り込み応答(<unused3>)と発話テキストをリアルタイムに制御します。"
)


@dataclass(frozen=True)
class DuplexTokens:
    """Token IDs for the 80 ms Full-Duplex protocol on Gemma 4 12B."""

    sil_id: int  # <unused0>: silence / listen / intra-speech pad
    speak_id: int  # <unused1>: start assistant speaking turn
    bc_id: int  # <unused2>: start short backchannel without stealing floor
    stop_id: int  # <unused3>: end utterance or stop immediately on barge-in
    audio_id: int  # <|audio|>: raw 40 ms audio soft-token placeholder

    @classmethod
    def from_tokenizer(cls, tokenizer: Any, audio_token_id: int = 258881) -> "DuplexTokens":
        def _req(tok_str: str) -> int:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if tid is None or tid == tokenizer.unk_token_id:
                raise ValueError(f"Required reserved token {tok_str!r} not found in tokenizer")
            return int(tid)

        return cls(
            sil_id=_req("<unused0>"),
            speak_id=_req("<unused1>"),
            bc_id=_req("<unused2>"),
            stop_id=_req("<unused3>"),
            audio_id=int(getattr(tokenizer, "audio_token_id", None) or audio_token_id),
        )

    @property
    def control_ids(self) -> list[int]:
        return [self.sil_id, self.speak_id, self.bc_id, self.stop_id]

    def id_to_label(self, token_id: int) -> str | None:
        return {
            self.sil_id: "<SIL>",
            self.speak_id: "<SPEAK>",
            self.bc_id: "<BC>",
            self.stop_id: "<STOP>",
        }.get(token_id)


def ms_to_tick(ms: float) -> int:
    return max(0, int(round(ms / TICK_MS)))


def waveform_to_frames(wav_16k: np.ndarray, num_ticks: int | None = None) -> np.ndarray:
    """Slice 16 kHz mono waveform into `(2 * num_ticks, 640)` float32 frames."""
    wav = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if num_ticks is None:
        num_ticks = max(1, math.ceil(len(wav) / SAMPLES_PER_TICK))
    target_samples = num_ticks * SAMPLES_PER_TICK
    if len(wav) < target_samples:
        wav = np.pad(wav, (0, target_samples - len(wav)))
    else:
        wav = wav[:target_samples]
    return wav.reshape(num_ticks * FRAMES_PER_TICK, SAMPLES_PER_FRAME)


def events_to_tick_tokens(
    events: list[dict[str, Any]],
    num_ticks: int,
    tokenizer: Any,
    tokens: DuplexTokens,
    *,
    dense_text: bool = True,
) -> list[int]:
    """Convert timestamped assistant events into a length-`num_ticks` target token ID list.

    Supported event schema:
      - {"type": "speak" | "bc", "start_ms": float, "text": str,
         "end_ms": float (optional), "stop_ms": float (optional, e.g. barge-in cutoff),
         "ms_per_token": float (optional; ignored when `dense_text=True`)}

    When `dense_text=True` (default), text tokens inside a `speak`/`bc` span are placed
    consecutively at 1 token per 80 ms tick (12.5 Hz) with no `<SIL>` gaps, matching
    Qwen3-TTS's native Dual-Track cadence and keeping LLM autoregressive generation contiguous.
    """
    timeline = [tokens.sil_id] * num_ticks

    for ev in sorted(events, key=lambda e: float(e["start_ms"])):
        ev_type = ev["type"]
        start_tick = ms_to_tick(float(ev["start_ms"]))
        if start_tick >= num_ticks:
            continue

        if ev_type == "stop":
            timeline[start_tick] = tokens.stop_id
            continue

        if ev_type not in ("speak", "bc"):
            raise ValueError(f"Unsupported event type: {ev_type!r}")

        start_ctrl = tokens.speak_id if ev_type == "speak" else tokens.bc_id
        text = ev.get("text", "")
        text_ids = tokenizer.encode(text, add_special_tokens=False) if text else []

        # Optional barge-in cutoff (`stop_ms`) truncates text early and emits <STOP>
        stop_ms = ev.get("stop_ms")
        stop_tick = ms_to_tick(float(stop_ms)) if stop_ms is not None else None

        # Place start control token at start_tick
        timeline[start_tick] = start_ctrl

        # Compute pacing of text tokens across ticks starting at start_tick + 1
        if dense_text:
            stride_ticks = 1.0
        else:
            ms_per_tok = float(ev.get("ms_per_token", 160.0 if ev_type == "bc" else 200.0))
            if ev.get("end_ms") is not None and text_ids:
                avail_ms = max(TICK_MS * len(text_ids), float(ev["end_ms"]) - float(ev["start_ms"]) - TICK_MS)
                ms_per_tok = max(float(TICK_MS), avail_ms / len(text_ids))
            stride_ticks = max(1.0, ms_per_tok / TICK_MS)

        last_placed = start_tick
        for idx, tid in enumerate(text_ids):
            t_pos = start_tick + 1 + int(round(idx * stride_ticks))
            if t_pos <= last_placed:
                t_pos = last_placed + 1
            if stop_tick is not None and t_pos >= stop_tick:
                break
            if t_pos >= num_ticks:
                break
            timeline[t_pos] = int(tid)
            last_placed = t_pos

        # Place <STOP> token either at explicit barge-in stop_tick (if before natural end) or right after final text token
        natural_end = last_placed + 1
        end_pos = min(stop_tick, natural_end) if stop_tick is not None else natural_end
        if 0 <= end_pos < num_ticks:
            timeline[end_pos] = tokens.stop_id

    return timeline


def build_training_example(
    wav_16k: np.ndarray,
    events: list[dict[str, Any]],
    tokenizer: Any,
    tokens: DuplexTokens,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_ticks: int | None = None,
    non_sil_loss_weight: float = 4.0,
    ctrl_loss_weight: float = 12.0,
    dense_text: bool = True,
) -> dict[str, torch.Tensor]:
    """Build one strictly causal 80 ms interleaved training sample for Gemma 4 12B."""
    total_ticks = max(1, math.ceil(len(wav_16k) / SAMPLES_PER_TICK))
    if max_ticks is not None:
        total_ticks = min(total_ticks, max_ticks)

    frames = waveform_to_frames(wav_16k, num_ticks=total_ticks)  # (2*T, 640)
    tick_targets = events_to_tick_tokens(events, total_ticks, tokenizer, tokens, dense_text=dense_text)

    # Prefix: <bos> + system prompt text
    prompt_ids: list[int] = []
    if tokenizer.bos_token_id is not None:
        prompt_ids.append(int(tokenizer.bos_token_id))
    if system_prompt:
        prompt_ids.extend(tokenizer.encode(system_prompt + "\n", add_special_tokens=False))

    input_ids: list[int] = list(prompt_ids)
    labels: list[int] = [-100] * len(prompt_ids)
    loss_weights: list[float] = [0.0] * len(prompt_ids)
    ctrl_set = {tokens.speak_id, tokens.bc_id, tokens.stop_id}

    for y_t in tick_targets:
        # [A_{t,0}, A_{t,1}, Y_t] -> model predicts Y_t from position A_{t,1}
        input_ids.extend([tokens.audio_id, tokens.audio_id, y_t])
        labels.extend([-100, -100, y_t])
        if y_t == tokens.sil_id:
            w = 1.0
        elif y_t in ctrl_set:
            w = ctrl_loss_weight
        else:
            w = non_sil_loss_weight
        loss_weights.extend([0.0, 0.0, w])

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "loss_weights": torch.tensor(loss_weights, dtype=torch.float32),
        "input_features": torch.from_numpy(frames),  # (2*T, 640) float32
        "input_features_mask": torch.ones(frames.shape[0], dtype=torch.bool),
    }


def decode_tick_timeline(
    tick_ids: list[int],
    tokenizer: Any,
    tokens: DuplexTokens,
) -> str:
    """Pretty-print a tick sequence with timestamps for debugging & inspection."""
    parts: list[str] = []
    sil_run = 0
    sil_start = 0

    def _flush_sil() -> None:
        nonlocal sil_run
        if sil_run > 0:
            parts.append(f"[{sil_start * TICK_MS}ms:<SIL>x{sil_run}]")
            sil_run = 0

    for t, tid in enumerate(tick_ids):
        if tid == tokens.sil_id:
            if sil_run == 0:
                sil_start = t
            sil_run += 1
        else:
            _flush_sil()
            ctrl = tokens.id_to_label(tid)
            txt = ctrl if ctrl is not None else tokenizer.decode([tid], skip_special_tokens=False)
            parts.append(f"[{t * TICK_MS}ms:{txt}]")
    _flush_sil()
    return " ".join(parts)


def attach_tied_control_logit_hook(peft_model: Any, tokens: DuplexTokens):
    """Tie PEFT `trainable_tokens_delta` on `embed_tokens` into `lm_head` output logits.

    Gemma 4 12B ties `embed_tokens` and `lm_head`. PEFT's `trainable_token_indices` wraps
    `embed_tokens` with a `[K, hidden]` delta tensor (`token_adapter.trainable_tokens_delta`),
    but does not automatically apply that delta to `lm_head`. This hook adds `hidden @ delta.T`
    exclusively to the 4 control token logit columns — mathematically identical to weight tying
    with ~15 KB of memory and no extra checkpoint files.
    """
    delta_param = None
    for name, param in peft_model.named_parameters():
        if name.endswith("token_adapter.trainable_tokens_delta"):
            delta_param = param
            break
    if delta_param is None:
        return None

    lm_head = peft_model.get_output_embeddings()
    if lm_head is None:
        return None

    ctrl_ids = tokens.control_ids

    def _lm_head_hook(_module, inputs, output):
        hidden = inputs[0]  # (B, L, hidden_size)
        delta_logits = torch.matmul(hidden, delta_param.to(dtype=hidden.dtype, device=hidden.device).t())
        out = output.clone()
        out[..., ctrl_ids] = out[..., ctrl_ids] + delta_logits
        return out

    return lm_head.register_forward_hook(_lm_head_hook)


def attach_merged_control_logit_hook(model: Any, model_dir: str | Any):
    """Attach the 30 KB `ctrl_lm_head_offset.pt` hook to a merged Stage 1 NF4 model if present.

    During Stage 1 PEFT training, `TrainableTokensLayer` replaces `embed_tokens[6:10]` with
    `trainable_tokens_delta` while `attach_tied_control_logit_hook` adds `hidden @ delta.T` to
    `lm_head` (so effective `lm_head[6:10] = W_orig[6:10] + delta`). When merged with tied
    embeddings (`emb[6:10] = delta`), adding `hidden @ W_orig[6:10].T` reproduces the trained
    Stage 1 logits with zero extra VRAM (30 KB).
    """
    import pathlib

    offset_path = pathlib.Path(str(model_dir)) / "ctrl_lm_head_offset.pt"
    if not offset_path.exists():
        return None
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        return None

    payload = torch.load(offset_path, map_location="cpu", weights_only=True)
    ctrl_ids = [int(i) for i in payload["token_indices"]]
    w_offset = payload["weight_offset"].to(device=lm_head.weight.device, dtype=lm_head.weight.dtype)

    def _merged_lm_head_hook(_module, inputs, output):
        hidden = inputs[0]
        extra = torch.matmul(hidden, w_offset.to(dtype=hidden.dtype, device=hidden.device).t())
        out = output.clone()
        out[..., ctrl_ids] = out[..., ctrl_ids] + extra
        return out

    return lm_head.register_forward_hook(_merged_lm_head_hook)


