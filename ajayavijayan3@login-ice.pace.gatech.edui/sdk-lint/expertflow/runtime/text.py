"""Incremental detokenization with stop strings.

``TextTracker`` turns a growing list of generated token ids into text deltas that are safe to stream:

* text ending in an incomplete UTF-8 sequence (U+FFFD from a partial byte token) is held back;
* a suffix that could be the beginning of a stop string is held back until it is resolved;
* when a stop string appears, the final text is cut just before it (the stop string is not returned) and
  the request finishes with reason "stop".

The concatenation of all deltas equals the final text whenever the tokenizer decodes prefixes stably
(true for byte-level BPE tokenizers such as Qwen's). For tokenizers whose prefix decoding can change earlier
characters, deltas are computed against what was already emitted, so no text is duplicated.
"""
from __future__ import annotations

from typing import Optional, Sequence

REPLACEMENT = "\ufffd"


class TextTracker:
    def __init__(self, tokenizer, stop: Sequence[str] = ()):
        self.tok = tokenizer
        self.stop = [s for s in stop if s]
        self.max_stop = max((len(s) for s in self.stop), default=0)
        self.ids: list = []
        self.emitted = ""
        self.final: Optional[str] = None   # set once a stop string is found
        self._searched = 0                  # text length already scanned for stop strings

    def _decode(self) -> str:
        if self.tok is None:
            return ""
        return self.tok.decode(self.ids, skip_special_tokens=True)

    def _holdback(self, text: str) -> int:
        """Number of trailing characters that must not be emitted yet."""
        n = 0
        while n < len(text) and text[len(text) - 1 - n] == REPLACEMENT:
            n += 1
        if n:
            return n
        for s in self.stop:
            for m in range(min(len(s) - 1, len(text)), 0, -1):
                if text.endswith(s[:m]):
                    n = max(n, m)
                    break
        return n

    def add(self, token_id: int) -> tuple:
        """Append one token. Returns (delta_text, stopped)."""
        self.ids.append(int(token_id))
        text = self._decode()
        if self.stop:
            start = max(0, self._searched - self.max_stop)
            hit = None
            for s in self.stop:
                i = text.find(s, start)
                if i >= 0 and (hit is None or i < hit):
                    hit = i
            self._searched = len(text)
            if hit is not None:
                self.final = text[:hit]
                return self._delta(self.final), True
        safe = text[:len(text) - self._holdback(text)]
        return self._delta(safe), False

    def flush(self) -> str:
        """Release held-back text at the end of generation (not used after a stop string)."""
        if self.final is not None:
            return self._delta(self.final)
        text = self._decode()
        return self._delta(text)

    def _delta(self, target: str) -> str:
        if target.startswith(self.emitted):
            d = target[len(self.emitted):]
        else:  # prefix decoding changed earlier characters: emit only what is new by length
            d = target[len(self.emitted):] if len(target) > len(self.emitted) else ""
        self.emitted += d
        return d

    @property
    def text(self) -> str:
        return self.emitted
