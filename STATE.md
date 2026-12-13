# STATE.md: 作業再開用スナップショット

最終更新: 2026-12-13 23:08 JST
直近完了タスク: **録音詳細分析 (`outputs/live_session_v2.wav`) ＋ 会話の軽快化（応答遅延 1,540 ms → 760 ms / 発話長 5.83 s → 1.45 s / 全 tick 平均 48.2 ms）**
次の候補タスク: **ユーザーによる軽快化版の実機マイク再テスト** → [TODO.md](TODO.md) の P1 Web UI / P2 Stage 2 再学習

---

## 1. 環境と運用ルール

- ワークスペース: リポジトリルート（クローン先ディレクトリ）
- GPU: RX 9070 XT (`gfx1201`, 15.92 GiB)。`HIP_VISIBLE_DEVICES=0` は flake で設定済み。
- コマンドは `nix develop --command uv run python ...` で実行する。
- **GPU ジョブは 1 本ずつ実行する。**
- Gemma 4 は必ず `cache/gemma-4-12B-it-nf4` (事前量子化済み, 7.18 GiB) からロードする。
- 起動中のバックグラウンドタスクはない。
- 返信は日本語で簡潔に。ファイルは clickable な `file://` リンクで示す。

## 2. 完成している成果物

※ 以下の生成物（`cache/`, `data/`, `checkpoints/`, `outputs/`）は容量が大きいため `.gitignore` 対象です。別環境へクローンして再開する場合は [README.md](README.md) の手順で再生成するか、既存環境からコピーして配置してください。

| 項目 | パス | 備考 |
|---|---|---|
| NF4 ベース | `cache/gemma-4-12B-it-nf4` | 7.18 GiB |
| データ v2 | `data/yachi_ja_v2/{train,val}.jsonl` | train 3,200 窓（`dailytalk_ja` 1,800 + `assistant_synth` 600 + `magichub` 450 + `ingcrowd` 350、`>=1 <SPEAK>` 97.0%）, val 226 窓 |
| アシスタント合成データ | `data/assistant_synth_ja/` | 165 対話 / 296 ユーザー発話多話者音声 / 600 train + 26 val 窓 |
| Stage 1 v2 LoRA | `checkpoints/yachi_stage1_v2/final` | 1,000 steps（密トークン 80 ms/tok + 音量拡張）。Val: `loss=1.2440 sil=0.99 ctrl=0.73`（発話開始誤差 32〜64 ms） |
| 実録マイク音声リプレイ (軽快化 v3) | `outputs/yachi_v3_brisk_replay_stereo.wav` | `live_session_v2.wav` (63.36s) 再リプレイ：応答遅延 **平均 760 ms（600〜840 ms）**（旧 1,540 ms から半減）、AI 発話長 **平均 1.45 s**（旧 5.83 s）、全 792 tick 平均 **48.2 ms (p95 56.0 ms)**、発話中平均 **32.6 ms** |

ライブマイク実行コマンド（推奨）:
```bash
nix develop --command uv run python scripts/live_duplex.py --live \
  --thinker-model cache/gemma-4-12B-it-nf4 \
  --lora-checkpoint checkpoints/yachi_stage1_v2/final \
  --temperature 0.7 --top-p 0.9 --repetition-penalty 1.15 \
  --record-out outputs/live_session_v2.wav
```
`uv run pytest -q` は **7/7** 通過。

## 3. 設計上の重要な結論

1. **デュアルモード同一モデル構成（`YachiDuplexEngine(dual_mode_chat=True)`, 既定）**:
   - 同じ 12B NF4 重み上で `set_lora_enabled(model, True/False)` を O(1) 切替（追加 VRAM ゼロ）。
   - **待機中（`LISTENING`）**: Stage 1 v2 LoRA ON で 80 ms ごとのターンテイキング判定＋ VAD 発話有無ゲート＋ **400 ms (`post_speech_silence_ticks=5`) 無音フォールバック**（取りこぼしゼロ）。`DRAINING` 中は不要な 12B LoRA 推論をスキップし、Talker に GPU を専有させる（24〜32 ms/tick）。
   - **発話中（`SPEAKING`）**: LoRA OFF でベース Gemma 4 12B ネイティブ音声チャット（カジュアルなタメ口・簡潔 1 文プロンプト・改行＆文末リークトークン抑制、`max_turn_tokens=40`）。Talker 発声開始前（`rms < 0.004`）のみ先頭無音フレームを **2〜3 倍速で早送りスキップ**（`ono_anna` の 480〜1,280 ms 先頭無音を大幅短縮）し、**160 ms (`barge_in_threshold=0.018`, 2 ticks)** 連続発話検知で即バージインフェード停止。
   - さらにテンポ重視の別話者を試す場合は `--speaker vivian`（または `--speaker serena`）も指定可能。純粋な Stage 1 LoRA のみで動かしたい場合は `--pure-lora` を指定。
2. **密トークンプロトコル (`dense_text=True`)**:
   - Qwen3-TTS Dual-Track は 12.5 Hz（80 ms/token）の密テキスト入力が前提。`<SIL>` を挟むと話速が 2.5〜3 倍に間延びする。
3. **PyTorch Inductor `cudagraph_trees` の TLS 制約**:
   - `pipeline=True` では Talker のウォームアップ・`reset_turn`・`step` すべてを専任ワーカースレッド（`self._talker_pool`）＋ `self._talker_stream` に統一する。
4. **LoRA を NF4 に再量子化しない**: `optimize_peft_for_inference()` を使う。
5. **Stage 2 Projector 既知課題**: 旧 `checkpoints/yachi_stage2_projector/projector` は疎発話で無音寄りになるため、現時点のライブ推論では外している（P2 で再学習予定）。

## 4. 主要ファイル

- `src/yachi/engine.py`: `YachiDuplexEngine`（デュアルモード＋1 tick パイプライン＋VAD ゲート＋240 ms バージイン＋KV ロール）
- `src/yachi/fast_lora.py`: `FastNF4LoRALinear`（共有入力融合＋`set_lora_enabled` O(1) 切替）
- `src/yachi/talker.py`: `FastQwen3Talker`（Talker 28L Manual HIP-Graph + CodePredictor HIP-Graph + Vocoder W=13 HIP-Graph）
- `src/yachi/duplex.py`: 密 80 ms プロトコル
- `scripts/build_assistant_synth.py` / `scripts/build_dataset_v2.py`: 日本語対話データ v2 構築
- `configs/stage1_v2_rx9070xt.yaml`: Stage 1 v2 学習設定
- `scripts/live_duplex.py`: ライブマイク / WAV リプレイ CLI
- `tests/test_duplex.py`: 7/7 単体テスト
