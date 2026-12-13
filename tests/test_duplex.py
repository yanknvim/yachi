"""Unit tests for Yachi-12B 80 ms Full-Duplex protocol & loss calculation."""

from __future__ import annotations

import numpy as np
import torch

from yachi.duplex import (
    FRAMES_PER_TICK,
    SAMPLES_PER_FRAME,
    SAMPLES_PER_TICK,
    DuplexTokens,
    build_training_example,
    events_to_tick_tokens,
)
from yachi.train_stage1 import compute_duplex_loss_and_metrics


class _FakeTokenizer:
    bos_token_id = 2
    pad_token_id = 0
    unk_token_id = 3
    audio_token_id = 258881

    _special = {
        "<unused0>": 6,
        "<unused1>": 7,
        "<unused2>": 8,
        "<unused3>": 9,
    }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [100 + (ord(ch) % 50) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(f"t{i}" for i in ids)


def test_barge_in_truncation_and_alignment() -> None:
    tok = _FakeTokenizer()
    tokens = DuplexTokens.from_tokenizer(tok)
    events = [
        {"type": "speak", "start_ms": 800, "text": "あいうえおかきくけこ", "stop_ms": 1120, "ms_per_token": 80},
        {"type": "bc", "start_ms": 240, "text": "はい", "ms_per_token": 80},
    ]
    tl = events_to_tick_tokens(events, num_ticks=20, tokenizer=tok, tokens=tokens)
    # Backchannel at 240ms = tick 3: <BC>, tok0, tok1, <STOP>
    assert tl[3] == tokens.bc_id
    assert tl[6] == tokens.stop_id
    # Speak at 800ms = tick 10, truncated by barge-in at 1120ms = tick 14
    assert tl[10] == tokens.speak_id
    assert tl[14] == tokens.stop_id
    assert tl[15] == tokens.sil_id


def test_build_training_example_and_loss() -> None:
    tok = _FakeTokenizer()
    tokens = DuplexTokens.from_tokenizer(tok)
    num_ticks = 12
    wav = np.zeros(num_ticks * SAMPLES_PER_TICK, dtype=np.float32)
    events = [{"type": "speak", "start_ms": 320, "text": "こんにちは", "ms_per_token": 80}]
    ex = build_training_example(wav, events, tok, tokens, system_prompt="SYS", non_sil_loss_weight=3.0)

    assert ex["input_features"].shape == (num_ticks * FRAMES_PER_TICK, SAMPLES_PER_FRAME)
    assert int((ex["input_ids"] == tokens.audio_id).sum()) == num_ticks * FRAMES_PER_TICK
    assert int((ex["labels"] != -100).sum()) == num_ticks

    # Verify shift-by-1 loss & metrics run cleanly
    seq_len = ex["input_ids"].shape[0]
    logits = torch.zeros(1, seq_len, 200)
    # Set perfect logits on shifted positions
    for pos in range(1, seq_len):
        lbl = int(ex["labels"][pos].item())
        if lbl != -100:
            logits[0, pos - 1, lbl] = 10.0
    loss, metrics = compute_duplex_loss_and_metrics(
        logits, ex["labels"].unsqueeze(0), ex["loss_weights"].unsqueeze(0), tokens
    )
    assert loss.item() < 0.01
    assert metrics["sil_acc"] == 1.0
    assert metrics["ctrl_acc"] == 1.0
    assert metrics["text_acc"] == 1.0


def test_residual_projector_zero_init_and_roundtrip(tmp_path) -> None:
    from yachi.projector import ResidualHiddenProjector

    proj = ResidualHiddenProjector(thinker_dim=64, talker_dim=32, bottleneck_dim=16, init_gate=0.0)
    proj.eval()
    x = torch.randn(2, 3, 64)
    y = proj(x)
    assert y.shape == (2, 3, 32)
    assert torch.all(y == 0.0)

    # Verify non-zero gradient on gate at step 0 (no zero*zero saddle point!)
    proj.train()
    y_train = proj(x)
    assert torch.all(y_train == 0.0)
    (y_train * torch.randn_like(y_train)).sum().backward()
    assert proj.gate.grad is not None and proj.gate.grad.abs().item() > 0.0

    # Non-zero gate should produce non-zero residual and round-trip cleanly
    proj.eval()
    with torch.no_grad():
        proj.gate.fill_(0.5)
    y_active = proj(x)
    assert y_active.abs().sum().item() > 0.0

    save_dir = tmp_path / "proj"
    proj.save_pretrained(save_dir)
    loaded = ResidualHiddenProjector.from_pretrained(save_dir, dtype=torch.float32)
    loaded.eval()
    assert torch.allclose(loaded(x), y_active, atol=1e-6)


def test_streaming_text_bridge_utf8_safety() -> None:
    from yachi.bridge import StreamingTextBridge

    class _ByteTok:
        def __init__(self) -> None:
            self.vocab = {1: "こん", 2: "にち\ufffd", 3: "は"}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            if ids == [1]:
                return "こん"
            if ids == [1, 2]:
                return "こんにち\ufffd"
            if ids == [1, 2, 3]:
                return "こんにちは"
            return ""

    class _QwenTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

    bridge = StreamingTextBridge(_ByteTok(), _QwenTok())
    assert bridge.push_gemma_token(1) == [ord("こ"), ord("ん")]
    assert bridge.push_gemma_token(2) == [ord("に"), ord("ち")]  # holds back \ufffd
    assert bridge.push_gemma_token(3) == [ord("は")]
    emitted = [bridge.pop_qwen_token() for _ in range(6)]
    assert emitted == [ord("こ"), ord("ん"), ord("に"), ord("ち"), ord("は"), None]

    # Verify batch pop and push_front_qwen_tokens preserve strict FIFO order
    bridge.reset()
    bridge.push_text("あいうえ")
    batch = bridge.pop_qwen_tokens(3)
    assert batch == [ord("あ"), ord("い"), ord("う")]
    bridge.push_front_qwen_tokens(batch[1:])
    assert bridge.pop_qwen_tokens(5) == [ord("い"), ord("う"), ord("え")]


def test_text_only_repetition_penalty() -> None:
    from yachi.engine import YachiDuplexEngine

    logits = torch.tensor([[0.0, 2.0, -2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 4.0]])
    # Control IDs [6, 7, 8, 9] must NEVER be penalized even if passed; text IDs 1, 2, 10 are penalized
    out = YachiDuplexEngine.apply_text_repetition_penalty(
        logits, recent_text_ids=[1, 2, 6, 7, 10], control_ids=[6, 7, 8, 9], penalty=2.0
    )
    assert out[0, 6].item() == 6.0
    assert out[0, 7].item() == 7.0
    assert out[0, 1].item() == 1.0  # positive divided by 2.0
    assert out[0, 2].item() == -4.0  # negative multiplied by 2.0
    assert out[0, 10].item() == 2.0


def test_fast_lora_fused_and_unfused_parity() -> None:
    from yachi.fast_lora import FastNF4LoRALinear, _SharedInputLoRAGroup

    torch.manual_seed(0)
    in_f, out_f, r = 64, 48, 8
    scaling = 2.0
    x = torch.randn(2, 3, in_f, dtype=torch.bfloat16)

    bases = [torch.nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16) for _ in range(3)]
    a_list = [torch.randn(r, in_f, dtype=torch.bfloat16) * 0.05 for _ in range(3)]
    b_list = [torch.randn(out_f, r, dtype=torch.bfloat16) * 0.05 for _ in range(3)]

    # Reference PEFT-style computation
    refs = [
        base(x) + ((x @ a.t()) @ b.t()) * scaling
        for base, a, b in zip(bases, a_list, b_list)
    ]

    # Unfused FastNF4LoRALinear
    unfused = [
        FastNF4LoRALinear(base, a, b, scaling)
        for base, a, b in zip(bases, a_list, b_list)
    ]
    unfused_outs = [m(x) for m in unfused]

    # Fused _SharedInputLoRAGroup
    group = _SharedInputLoRAGroup([a.t().contiguous() for a in a_list])
    fused = [
        FastNF4LoRALinear(
            base,
            a,
            b,
            scaling,
            shared_group=group,
            col_start=i * r,
            col_end=(i + 1) * r,
            is_leader=(i == 0),
            is_last=(i == 2),
        )
        for i, (base, a, b) in enumerate(zip(bases, a_list, b_list))
    ]
    fused_outs = [m(x) for m in fused]

    # After final sibling, cached activation references must be released
    assert group._last_x is None
    assert group._last_h is None

    for ref, u, f in zip(refs, unfused_outs, fused_outs):
        assert torch.allclose(u.float(), f.float(), atol=1e-2, rtol=1e-2)
        assert torch.nn.functional.cosine_similarity(ref.float().flatten(), f.float().flatten(), dim=0).item() > 0.999

    # Verify O(1) LoRA disable toggle returns exact base_layer output
    from yachi.fast_lora import set_lora_enabled

    flag = [True]
    tog = FastNF4LoRALinear(bases[0], a_list[0], b_list[0], scaling, enabled_flag=flag)
    tog._fast_lora_enabled_flag = flag  # type: ignore[attr-defined]
    set_lora_enabled(tog, False)
    assert torch.equal(tog(x), bases[0](x))
    set_lora_enabled(tog, True)
    assert torch.allclose(tog(x).float(), refs[0].float(), atol=1e-2, rtol=1e-2)


def test_dense_text_emission_and_state_constraints() -> None:
    from yachi.engine import DuplexState, YachiDuplexEngine

    tok = _FakeTokenizer()
    tokens = DuplexTokens.from_tokenizer(tok)
    # Even when end_ms spans 2 seconds, dense_text=True places tokens contiguously (80 ms/tok)
    events = [{"type": "speak", "start_ms": 400, "end_ms": 2400, "text": "こんにちは"}]
    tl = events_to_tick_tokens(events, num_ticks=25, tokenizer=tok, tokens=tokens, dense_text=True)
    assert tl[5] == tokens.speak_id
    # 5 characters -> ticks 6..10 must all be non-SIL text tokens, tick 11 must be <STOP>
    assert all(t not in tokens.control_ids for t in tl[6:11])
    assert tl[11] == tokens.stop_id
    assert tl[12] == tokens.sil_id

    # Verify state-constrained logits
    logits = torch.ones(1, 300)
    # While LISTENING: only <SIL>, <SPEAK>, <BC> allowed
    l_list = YachiDuplexEngine.apply_state_constraints(
        logits, DuplexState.LISTENING, tokens, turn_tokens_emitted=0
    )
    assert torch.isfinite(l_list[0, tokens.sil_id])
    assert torch.isfinite(l_list[0, tokens.speak_id])
    assert torch.isfinite(l_list[0, tokens.bc_id])
    assert not torch.isfinite(l_list[0, tokens.stop_id])
    assert not torch.isfinite(l_list[0, 120])

    # While SPEAKING token 0: <SIL>, <SPEAK>, <BC>, <STOP> forbidden; text allowed
    l_spk0 = YachiDuplexEngine.apply_state_constraints(
        logits, DuplexState.SPEAKING, tokens, turn_tokens_emitted=0
    )
    assert not torch.isfinite(l_spk0[0, tokens.sil_id])
    assert not torch.isfinite(l_spk0[0, tokens.stop_id])
    assert torch.isfinite(l_spk0[0, 120])

    # While SPEAKING token >= 1: text and <STOP> allowed; <SIL> forbidden
    l_spk1 = YachiDuplexEngine.apply_state_constraints(
        logits, DuplexState.SPEAKING, tokens, turn_tokens_emitted=1
    )
    assert not torch.isfinite(l_spk1[0, tokens.sil_id])
    assert torch.isfinite(l_spk1[0, tokens.stop_id])
    assert torch.isfinite(l_spk1[0, 120])

    # At max_turn_tokens: force <STOP>
    l_max = YachiDuplexEngine.apply_state_constraints(
        logits, DuplexState.SPEAKING, tokens, turn_tokens_emitted=64, max_turn_tokens=64
    )
    assert torch.isfinite(l_max[0, tokens.stop_id])
    assert not torch.isfinite(l_max[0, 120])




