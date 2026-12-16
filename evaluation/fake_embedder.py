"""
Offline stand-in for SentenceTransformer, used only when the real model cannot
be downloaded (e.g. a sandbox with no internet). A hashed bag-of-words vector
is enough to check that the harness, tests and CI wiring work; real retrieval
quality numbers must come from the real embedding model.
"""

import re
import zlib

import numpy as np

_STOP = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "and", "or", "for", "it",
    "that", "this", "with", "as", "by", "at", "be", "do", "does", "how", "what",
    "which", "why", "when", "where", "so", "can", "its", "from", "into", "than",
}


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9_\-\.]+", text.lower()):
            tok = tok.strip(".-")
            if not tok or tok in _STOP:
                continue
            if tok.endswith("s") and len(tok) > 3:
                tok = tok[:-1]
            v[zlib.crc32(tok.encode()) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, show_progress_bar: bool = False):
        return np.vstack([self._vec(t) for t in texts])
