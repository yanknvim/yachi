"""JSONL + WAV dataset and collator for 80 ms Full-Duplex Gemma 4 12B training."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from yachi.duplex import (
    DEFAULT_SYSTEM_PROMPT,
    SAMPLE_RATE,
    DuplexTokens,
    build_training_example,
)


def _load_mono_16k(path: pathlib.Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return wav.astype(np.float32)


class DuplexJsonlDataset(Dataset):
    """Loads 2-channel Full-Duplex dialogues from a JSONL manifest.

    Each JSONL line:
      {
        "id": "sample_0001",
        "scenario": "barge_in",
        "user_audio_path": "wavs/sample_0001.wav",  # relative to manifest dir or absolute
        "events": [
          {"type": "speak", "start_ms": 2000, "text": "...", "stop_ms": 3120},
          ...
        ]
      }
    """

    def __init__(
        self,
        manifest_path: str | pathlib.Path,
        tokenizer: Any,
        tokens: DuplexTokens,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_ticks: int = 200,  # 200 ticks = 16.0 seconds (~650 tokens, safe for 16GB VRAM)
        non_sil_loss_weight: float = 4.0,
        ctrl_loss_weight: float = 12.0,
        dense_text: bool = True,
        audio_augment: bool = False,
    ) -> None:
        self.manifest_path = pathlib.Path(manifest_path)
        self.root_dir = self.manifest_path.parent
        self.tokenizer = tokenizer
        self.tokens = tokens
        self.system_prompt = system_prompt
        self.max_ticks = max_ticks
        self.non_sil_loss_weight = non_sil_loss_weight
        self.ctrl_loss_weight = ctrl_loss_weight
        self.dense_text = dense_text
        self.audio_augment = audio_augment

        self.records: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        audio_p = pathlib.Path(rec["user_audio_path"])
        if not audio_p.is_absolute():
            audio_p = self.root_dir / audio_p
        wav = _load_mono_16k(audio_p)

        if self.audio_augment:
            # Random mic gain (0.35x..1.8x) + subtle room floor noise for real-mic robustness
            gain = float(np.exp(np.random.uniform(np.log(0.35), np.log(1.8))))
            wav = wav * gain
            if np.random.random() < 0.7:
                noise_std = float(np.random.uniform(0.0002, 0.0025))
                wav = wav + np.random.normal(0.0, noise_std, size=wav.shape).astype(np.float32)
            wav = np.clip(wav, -0.99, 0.99)

        return build_training_example(
            wav_16k=wav,
            events=rec["events"],
            tokenizer=self.tokenizer,
            tokens=self.tokens,
            system_prompt=rec.get("system_prompt", self.system_prompt),
            max_ticks=self.max_ticks,
            non_sil_loss_weight=self.non_sil_loss_weight,
            ctrl_loss_weight=self.ctrl_loss_weight,
            dense_text=self.dense_text,
        )


class DuplexDataCollator:
    """Pads variable-length sequences and raw audio feature tensors into a batch."""

    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        max_seq = max(item["input_ids"].shape[0] for item in batch)
        max_frames = max(item["input_features"].shape[0] for item in batch)
        feat_dim = batch[0]["input_features"].shape[1]

        input_ids = torch.full((bsz, max_seq), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_seq), dtype=torch.long)
        labels = torch.full((bsz, max_seq), -100, dtype=torch.long)
        loss_weights = torch.zeros((bsz, max_seq), dtype=torch.float32)

        input_features = torch.zeros((bsz, max_frames, feat_dim), dtype=torch.float32)
        input_features_mask = torch.zeros((bsz, max_frames), dtype=torch.bool)

        for i, item in enumerate(batch):
            seq_len = item["input_ids"].shape[0]
            n_frames = item["input_features"].shape[0]

            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = item["labels"]
            loss_weights[i, :seq_len] = item["loss_weights"]

            input_features[i, :n_frames] = item["input_features"]
            input_features_mask[i, :n_frames] = item["input_features_mask"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_weights": loss_weights,
            "input_features": input_features,
            "input_features_mask": input_features_mask,
        }
