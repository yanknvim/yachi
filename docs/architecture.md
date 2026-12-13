# Yachi-12B Architecture Design

**Yachi-12B** is a Japanese-first (+ English) native **Full-Duplex Speech-to-Speech model** combining:

- **Thinker**: `google/gemma-4-12B-it` (`gemma4_unified`, Encoder-Free, `hidden_size=3840`, 48 layers, native 16 kHz / 40 ms [25 Hz] audio frame projection)
- **Talker**: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (`hidden_size=1024`, 28-layer Talker + 5-layer Code Predictor + 12.5 Hz causal vocoder, Dual-Track streaming, 24 kHz waveform output)

---

## 1. Frame-Rate Alignment (2:1 Integer Ratio)

| Stream | Rate | Frame Duration | Representation |
|---|---|---|---|
| User Audio In (Gemma 4 12B) | **25 Hz** | **40 ms** (640 samples @ 16 kHz) | Raw waveform → `RMSNorm -> Linear` (3840-dim) |
| Assistant Audio Out (Qwen3-TTS) | **12.5 Hz** | **80 ms** (1920 samples @ 24 kHz) | 16 RVQ codebooks → causal neural decoder |

**1 Full-Duplex Tick = 80 ms (12.5 Hz)** = exactly **2 user audio frames** in Gemma 4 12B and **1 codec step** in Qwen3-TTS.

```text
Tick t (80 ms):
  User Mic (16kHz) ──► [A_{t,0} (40ms), A_{t,1} (40ms)]
                              │
                              ▼
  Gemma 4 12B (Thinker, LoRA, Causal Audio Mask)
    Input : ... [A_{t,0}][A_{t,1}]
    Output: control/text token(s) (<SIL> | <SPEAK> | <BC> | <STOP> | text)
            + final hidden state h_t (3840-dim)
                              │
             ┌────────────────┴──────────────────┐
             ▼ (text token -> Qwen3 tokenizer)   ▼ (h_t -> Zero-Init Gate MLP)
  Qwen3-TTS Talker (Dual-Track, 1024-dim):
    input_t = text_proj(text_embed_t) + sum(codec_embed_{t-1}) + alpha * Proj(h_t)
                              │
                              ▼
    Code Predictor (5 layers, 16 codebooks) ──► 12Hz Causal Vocoder ──► 80ms PCM (24kHz)
```

---

## 2. Thinker → Talker Connection: Hybrid (Method C)

We use a **Text Track + Zero-Initialized Residual Hidden Projector**:

$$\text{input}_t = \text{text\_proj}(e_{\text{text}, t}) + \sum_{q=1}^{16} e_{\text{codec}, t-1}^{(q)} + \alpha \cdot \text{MLP}(h_{\text{gemma}, t}), \quad \alpha_{\text{init}} = 0$$

- **Why Hybrid instead of Hidden-Only?**
  - Gemma 4 and Qwen3-TTS use different tokenizers, and Qwen3-TTS-0.6B's Talker has limited LM capacity (0.6B). Replacing its `text_embedding` destroys Japanese kanji reading accuracy unless retrained on massive speech-text data.
  - Keeping the original `text_embedding -> text_projection` preserves 100% of Qwen3-TTS's pretrained Japanese pronunciation and CustomVoice speaker timbres from Step 0.
  - The zero-initialized residual branch (`alpha * MLP(h_t)`, `3840 -> 1024`) gradually learns to inject prosody, emotion, soft backchanneling, and barge-in fade cues without destabilizing speech intelligibility.

---

## 3. Target Hardware & Local-First Strategy (RX 9070 XT, 16 GB VRAM)

Host profile: NixOS + AMD Radeon RX 9070 XT (`gfx1201`, 16 GB GDDR6, 640 GB/s) + 30 GiB system RAM.

### Inference Budget (16 GB VRAM)
- Gemma 4 12B (4-bit quantized): ~7.0 GB
- Qwen3-TTS-12Hz-0.6B + 12 Hz Vocoder (BF16): ~1.8 GB
- KV Caches + activations: ~2.5 GB
- **Total**: ~11.3 GB (fits comfortably inside 16 GB VRAM)
- Thinker and Talker are pipelined with a 1-tick (80 ms) offset to stay within the 80 ms real-time budget.

### Two-Stage Decoupled Training (Never Loads Both Models for Backprop Together)
1. **Stage 0 — Hardware & Streaming Verification**
   - Verify ROCm 7.2, `gfx1201` BF16/SDPA, 4-bit quantization (`bitsandbytes` / `torchao`).
   - Verify Gemma 4 12B audio causal attention masking (`use_bidirectional_attention` override) and measure ASR/comprehension impact.
   - Verify Qwen3-TTS step-by-step Dual-Track 12.5 Hz streaming generation.
2. **Stage 1 — Gemma 4 12B Full-Duplex LoRA (`alpha = 0`)**
   - Train Gemma 4 12B alone (4-bit QLoRA + gradient checkpointing) on 80 ms interleaved Japanese/English full-duplex dialogue sequences (`[A_{t,0}, A_{t,1}] -> <SIL>/<SPEAK>/<BC>/<STOP> + text`).
   - Enables turn-taking, silence holding, backchanneling, and instant barge-in interruption while Qwen3-TTS remains frozen.
3. **Stage 2 — Offline Hidden-State Cache + Residual Projector & Talker LoRA**
   - Run the frozen Stage 1 Gemma 4 12B once over the training set and cache `(h_t, text_t)` per 80 ms tick to disk.
   - Train only `ResidualProjector (3840 -> 1024)` + optional Talker LoRA locally on RX 9070 XT (~5–6 GB VRAM, fast iteration).
