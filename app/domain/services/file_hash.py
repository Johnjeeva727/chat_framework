from __future__ import annotations

import hashlib


def compute_file_hash(content: bytes) -> str:
    """
    Compute a stable SHA-256 hash for document bytes.
    Used for delta indexing to detect whether a file changed.
    """
    return hashlib.sha256(content).hexdigest()