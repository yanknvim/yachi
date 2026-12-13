# Yachi-12B

Gemma 4 12B (`gemma4_unified`, 40 ms / 25 Hz Encoder-Free Audio) + Qwen3-TTS-12Hz-0.6B-CustomVoice (80 ms / 12.5 Hz Dual-Track) による日本語向けネイティブ Full-Duplex 音声対話モデル（RX 9070 XT 16 GB VRAM ローカル学習・リアルタイム推論対応）。

- 設計詳細: [docs/architecture.md](docs/architecture.md)
- 現在の進捗・作業再開メモ: [STATE.md](STATE.md) / [TODO.md](TODO.md)

## クイックスタート（Nix Flake + uv / ROCm 7.2）

> [!NOTE]
> モデルキャッシュ・データセット・チェックポイント・出力音声（`cache/`, `data/`, `checkpoints/`, `outputs/`）は `.gitignore` 対象です。新規クローン後は以下の手順で環境構築・再生成（または別環境からコピー）して作業を再開してください。

```bash
nix develop
uv sync --all-extras
uv run pytest -q
uv run python scripts/check_env.py

# 初回のみ: Gemma 4 12B の事前量子化 NF4 キャッシュ作成 (7.18 GiB, 以降のロード約 2 秒)
uv run python scripts/prepare_nf4_cache.py
```

## パイプライン一覧

```bash
# 1. 日本語 2ch Full-Duplex データ収集＆v2 データセット構築
#    1a) 公開コーパス取得 (IngCrowd + MagicHub + DailyTalk-ja; 全 2,515 対話は --dailytalk-limit 0)
uv run python scripts/collect_data.py --dailytalk-limit 200
#    1b) アシスタント合成データ生成 (Gemma 4 + FastQwen3Talker)
uv run python scripts/build_assistant_synth.py
#    1c) バランス調整済み v2 マニフェスト生成 (data/yachi_ja_v2/{train,val}.jsonl)
uv run python scripts/build_dataset_v2.py

# 2. Stage 1 v2: Gemma 4 12B QLoRA 学習（密トークン 80 ms 同期 Full-Duplex 制御）
uv run python scripts/train_stage1.py --config configs/stage1_v2_rx9070xt.yaml
# (旧 v1 設定: configs/stage1_rx9070xt.yaml)

# 3. Stage 2 (方式 C): Gemma 4 Hidden State キャッシュ抽出 → ResidualHiddenProjector 学習
uv run python scripts/extract_stage2_cache.py \
  --manifest data/yachi_ja_v2/train.jsonl \
  --val-manifest data/yachi_ja_v2/val.jsonl \
  --out data/stage2_cache/train.pt \
  --val-out data/stage2_cache/val.pt \
  --lora-checkpoint checkpoints/yachi_stage1_v2/final
uv run python scripts/train_stage2.py --config configs/stage2_rx9070xt.yaml

# 4. リアルタイム 80 ms 同時常駐ベンチマーク（1 tick パイプライン有効 / 無効化は --no-pipeline）
uv run python scripts/bench_duplex.py

# 5. Full-Duplex 推論（WAV シミュレーション / マイク・スピーカー実時間）
uv run python scripts/live_duplex.py \
  --wav-in path/to/input_16k.wav \
  --wav-out outputs/yachi_dual_live_replay.wav \
  --lora-checkpoint checkpoints/yachi_stage1_v2/final \
  --temperature 0.7 --top-p 0.9 --repetition-penalty 1.15

# オーディオデバイス確認 & ライブマイク起動
uv run python scripts/live_duplex.py --list-devices
uv run python scripts/live_duplex.py --live \
  --lora-checkpoint checkpoints/yachi_stage1_v2/final \
  --temperature 0.7 --top-p 0.9 --repetition-penalty 1.15 \
  --record-out outputs/live_session.wav
```
