"""Memoise an encoder by text, for scripts that score many configurations.

A configuration grid re-runs the detector over the same traces once per
configuration. The vectors do not depend on the configuration -- only on the
text -- so embedding them again is pure cost. This wrapper embeds each distinct
text once and hands back the identical vector afterwards.

``MiniLMEncoder`` is deterministic (rule 3), but a text embedded in a
different batch can differ in the last float bits through padding, so callers
do not assume equivalence: ``scripts/stall_rule_comparison.py`` re-runs the
default configuration with the raw encoder and publishes whether every trip
turn matched. It is **not** for
the live path or for any test of invariant I2 -- it hides real encode calls,
which is exactly what the zero-embedding-while-OPEN test counts.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class MemoEncoder:
    """Drop-in for the ``encode`` half of ``MiniLMEncoder``."""

    def __init__(self, encoder) -> None:
        self._encoder = encoder
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: str | Sequence[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for text, vec in zip(missing, self._encoder.encode(missing)):
                self._cache[text] = vec
        return np.stack([self._cache[t] for t in texts])

    def fingerprint(self) -> dict:
        return self._encoder.fingerprint()
