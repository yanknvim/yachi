# Yachi-12B TODO

Gemma 4 12B (`gemma4_unified`, 40 ms / 25 Hz) + Qwen3-TTS-12Hz-0.6B-CustomVoice (80 ms / 12.5 Hz) による日本語 Full-Duplex 音声対話モデルの進捗管理・今後のタスク一覧。

---

## 完了済み

- [x] **開発環境構築** (`flake.nix`, `pyproject.toml`, ROCm 7.2 / RX 9070 XT `gfx1201`, `bitsandbytes 0.51.0`, `transformers 5.27.1`)
- [x] **Gemma 4 12B 事前量子化 NF4 キャッシュ作成** (`cache/gemma-4-12B-it-nf4`, 7.18 GiB / ロード約 2 秒 / スワップ負荷ゼロ)
- [x] **Stage 0 リアルタイム推論基盤** (`src/yachi/talker.py`, `src/yachi/engine.py`, `src/yachi/bridge.py`, `src/yachi/compat.py`)
  - HIP-Graph 化 CodePredictor + MIOpen 無効化 12 Hz Vocoder で Talker **44.0 ms/frame** (RTF 0.55x)
  - ベースモデル同時常駐で **79.0 ms/tick** (`< 80 ms` リアルタイム達成, VRAM 9.38 GiB)
- [x] **日本語 2ch Full-Duplex データ収集・変換** (`data/yachi_ja/`, 4,799 窓 / 18.96 時間 / train 4,327, val 472)
  - `IngCrowd/japanese-themed-dialogue`, `MagicHub/Japanese_Spontaneous_Conversation_Training_Dataset`, `Rakuto/DailyTalkContiguous-ja` (200 対話)
- [x] **Stage 1 学習 (計 1,100 steps = 300 + 800 steps)** (`checkpoints/yachi_stage1_qlora_ep1/final`)
  - Val loss: `2.4403 → 1.4507 → 1.3583` (`sil=0.96 / ctrl=0.40 / txt=0.38`, Peak VRAM 12.54 GiB)
- [x] **QLoRA 推論高速化 (`FastNF4LoRALinear`)** (`src/yachi/fast_lora.py`)
  - NF4 再量子化による LoRA 劣化 (`cos=0.1165`) を回避しつつ、PEFT ラッパー＋毎 tick の 1.88 GiB 埋め込みコピーを除去し Thinker **108 ms → ~60 ms/tick** に高速化
- [x] **Stage 2 学習 (方式C `ResidualHiddenProjector`)** (`checkpoints/yachi_stage2_projector/projector`)
  - 3 コーパス均等抽出キャッシュ (train 545 turns / val 101 turns) で 6 epochs 学習
  - Val loss: `0.6704 → 0.2391` (`c0_acc=0.9285`, `gate=-0.0029`, Peak VRAM 2.42 GiB)
- [x] **Stage 1 + Stage 2 全結合 E2E 検証・単体テスト通過** (`outputs/yachi_full_e2e_stereo.wav`, `pytest` 6/6 passed)
- [x] **発話中 tick の 80 ms 以内達成（常時リアルタイム達成）** (`src/yachi/fast_lora.py`, `src/yachi/talker.py`, `src/yachi/engine.py`)
  - `FastNF4LoRALinear` の共有入力融合＋ top-k 50 要素サンプリング、Talker 28 層 Manual HIP-Graph（**5.7 ms**）、Vocoder `W=13` HIP-Graph（**3.8 ms**）、1 tick デュアルストリーム並列化
  - デュアルモード同一モデル構成（待機時 Stage 1 v2 LoRA ON / 発話時ベース Gemma 4 チャット LoRA OFF）＋ 密 12.5 Hz テキスト供給 ＋ KV キャッシュロールにより、36.6 秒実録マイク音声リプレイで **全 458 tick 平均 53.6 ms（p95 59.2 ms）、発話中 268 tick 平均 52.1 ms（p95 59.2 ms）**、明瞭な日本語会話・240 ms バージイン停止を達成
- [x] **Stage 1 v2 学習（密トークン 80 ms/tok + バランス対話データ 3,200 窓, 1,000 steps）** (`checkpoints/yachi_stage1_v2/final`)
  - `data/yachi_ja_v2/`（`dailytalk_ja` 1,800 + `assistant_synth` 600 + `magichub` 450 + `ingcrowd` 350、`>=1 <SPEAK>` 97.0%）
  - Val: `loss=1.2440 | sil=0.99 | ctrl=0.73`（旧 v1 の `ctrl=0.40` から大幅改善、未見音声での発話開始誤差 32〜64 ms）

---

## P0: 対話品質・応答内容の引き上げ

- [ ] **Stage 1 の学習延長（2〜3 epoch / +1,500〜2,000 steps）**
  - 現状約 1 epoch 弱（1,100 steps）で `txt=0.38 / ctrl=0.40` のため、学習延長で応答の文脈一致度・相槌タイミングをさらに改善する
- [ ] **DailyTalkContiguous-ja の全量取り込み（200 → 2,515 対話）**
  - `uv run python scripts/collect_data.py --dailytalk-limit 0` で会話データを拡充し、雑談・質問応答のバリエーションを増やす
- [ ] **バージイン（割り込み停止）＆相槌（`<BC>`）の定量評価スクリプト作成**
  - `scripts/eval_stage1.py` を拡張し、未見 val 全体での `<SPEAK>` / `<BC>` / `<STOP>` の Precision・Recall・遅延（ms）を計測できるようにする
- [ ] **制御トークンサンプリング＆発話状態機械のチューニング**
  - 発話中の `<SIL>` 連続や短すぎる発話終了を抑える温度・`top_p`・最小発話長／無音タイムアウトの最適値を検証する

---

## P1: リアルタイム性能（常時 < 80 ms/tick）と操作性

- [x] **発話中 tick の 80 ms 以内達成（103 ms → 57.7 ms / p95 58.4 ms）**
  - 案 A（1 tick デュアルストリーム非同期パイプライン化）＋案 B（`FastNF4LoRALinear` の Q/K/V・Gate/Up 共有入力融合）＋ Talker 28 層 Manual HIP-Graph ＋ Vocoder 固定長 W=13 HIP-Graph を実装し完了
- [ ] **実機マイク・スピーカーでのライブ会話テスト＆エコー対策**
  - `scripts/live_duplex.py --live` の実機検証（リングバッファ枯渇・音飛び有無・VAD/AEC 要否の確認）
- [ ] **ブラウザ向けリアルタイム Web UI（WebSocket / WebRTC）**
  - ブラウザからマイク入力・音声再生・リアルタイム字幕・状態表示（`LISTENING / SPEAKING / BACKCHANNEL`）ができるフロントエンドを追加する
- [x] **ロング会話向け KV キャッシュ管理（Sliding Window / コンテキスト圧縮）**
  - `YachiDuplexEngine` に `max_context_ticks=160` での安全な KV ロール（`_roll_thinker_kv_cache` / `_reset_duplex_cache`）とマルチターンチャット履歴の自動リセット（>1,400 tokens）を実装し、36.6 秒（458 tick）リプレイで動作確認済み

---

## P2: Stage 2（方式C 韻律・声質制御）の高度化

- [ ] **Stage 2 キャッシュの増量（train 545 turns → 全データまたは 2,000+ turns）**
  - Stage 1 延長学習後のチェックポイントでキャッシュを再抽出し、より多様な発話・相槌の隠れ状態で `ResidualHiddenProjector` を再学習する
- [ ] **韻律・感情反映の強化（Talker LoRA 併用テスト）**
  - `configs/stage2_rx9070xt.yaml` の `use_talker_lora: true` を実装・検証し、笑い・驚き・相槌などの抑揚を Gemma 4 の隠れ状態からより強く反映できるようにする
- [ ] **Stage 2 あり vs なしの AB 試聴比較**
  - 同一入力・同一シードで `--projector-path` 有無の出力波形を比較し、自然な間合いや抑揚の改善度を確認する
  - **注記（2026-12-13 確認）**: 現行 `checkpoints/yachi_stage2_projector/projector` を実 E2E の疎テキスト発話に適用すると無音寄りになる現象を確認（`use_proj=False`: `rms=0.0089`, `use_proj=True`: `rms=0.00005`）。Stage 2 キャッシュ再抽出・学習時に原因調査＆再学習が必要。

---

## P3: クリーンアップ・保守性

- [ ] **不要コードの整理と `README.md` 更新**
  - `scripts/merge_stage1_nf4.py` に NF4 再量子化劣化の注記を追加（または非推奨化）し、`README.md` のコマンド例を最新の `ep1` チェックポイント・`FastNF4LoRA` 構成へ更新する
- [ ] **単体テスト拡充 (`tests/test_duplex.py`)**
  - `FastNF4LoRALinear` の数値一致テスト、`StreamingTextBridge` の日本語マルチバイト境界テスト、バージインフェードのテストを追加する
- [ ] **古いチェックポイント・一時ログの整理方針決定**
  - `checkpoints/yachi_stage1_qlora_ep1/step_{100..700}` の整理（必要分のみ残してディスク節約）

---

## 既知の制約・注意点（RX 9070 XT 16 GiB / RAM 30 GiB 環境）

- **GPU 同時実行禁止**: Stage 1 学習時 Peak VRAM `12.54 GiB` のため、学習・推論ジョブを同時に 2 本動かさないこと。
- **事前量子化キャッシュ必須**: 24 GB BF16 Gemma 4 のオンザフライ量子化はページキャッシュ＋スワップ逼迫を起こすため、常に `cache/gemma-4-12B-it-nf4` からロードすること。
- **QLoRA の NF4 再量子化は不可**: LoRA 差分（RMS `~3e-4`）が 4-bit 量子化幅より小さいため、推論時は再量子化マージではなく `FastNF4LoRALinear` を使用すること。
- **PEFT 0.22 `trainable_tokens` の仕様**: `embed_tokens` と tied `lm_head` の両方が自動で `TrainableTokensWrapper` にラップされ、パラメータ名は `.default` で終わる。
