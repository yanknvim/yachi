"""Streaming token bridge from Gemma 4 tokenizer to Qwen3-TTS tokenizer.

Handles incremental UTF-8 decoding (preventing broken multi-byte Japanese characters when
Gemma 4 emits partial byte fallback tokens) and queues Qwen3-TTS text token IDs for
1-token-per-80ms-tick Dual-Track consumption.
"""

from __future__ import annotations

from collections import deque
from typing import Any


class StreamingTextBridge:
    """Converts a stream of Gemma 4 token IDs into a FIFO queue of Qwen3-TTS token IDs."""

    def __init__(self, gemma_tokenizer: Any, qwen_tokenizer: Any) -> None:
        self.gemma_tok = gemma_tokenizer
        self.qwen_tok = qwen_tokenizer
        self._gemma_ids: list[int] = []
        self._emitted_text_len: int = 0
        self._pending_qwen_ids: deque[int] = deque()

    def reset(self) -> None:
        self._gemma_ids.clear()
        self._emitted_text_len = 0
        self._pending_qwen_ids.clear()

    def push_gemma_token(self, token_id: int) -> list[int]:
        """Ingest one emitted Gemma 4 text token and enqueue any newly completed Qwen3 tokens."""
        self._gemma_ids.append(int(token_id))
        decoded = self.gemma_tok.decode(self._gemma_ids, skip_special_tokens=True)

        # Hold back trailing replacement character (U+FFFD) until multi-byte UTF-8 completes
        if decoded.endswith("\ufffd"):
            safe_text = decoded.rstrip("\ufffd")
        else:
            safe_text = decoded

        if len(safe_text) <= self._emitted_text_len:
            return []

        delta = safe_text[self._emitted_text_len :]
        self._emitted_text_len = len(safe_text)
        if not delta:
            return []

        qwen_ids = self.qwen_tok.encode(delta, add_special_tokens=False)
        self._pending_qwen_ids.extend(int(i) for i in qwen_ids)
        return qwen_ids

    def push_text(self, text: str) -> list[int]:
        """Directly enqueue plain text (useful for scripted / testing turns)."""
        if not text:
            return []
        qwen_ids = self.qwen_tok.encode(text, add_special_tokens=False)
        self._pending_qwen_ids.extend(int(i) for i in qwen_ids)
        return qwen_ids

    def pop_qwen_token(self) -> int | None:
        """Pop the next single Qwen3-TTS token ID for the current 80 ms tick, or None if empty."""
        if self._pending_qwen_ids:
            return self._pending_qwen_ids.popleft()
        return None

    def pop_qwen_tokens(self, max_count: int) -> list[int]:
        """Pop up to `max_count` Qwen3-TTS token IDs in FIFO order."""
        out: list[int] = []
        for _ in range(max(0, int(max_count))):
            if not self._pending_qwen_ids:
                break
            out.append(self._pending_qwen_ids.popleft())
        return out

    def push_front_qwen_tokens(self, token_ids: list[int]) -> None:
        """Return unconsumed Qwen3-TTS token IDs back to the front of the FIFO queue."""
        for tid in reversed(token_ids):
            self._pending_qwen_ids.appendleft(int(tid))

    @property
    def pending_count(self) -> int:
        return len(self._pending_qwen_ids)
