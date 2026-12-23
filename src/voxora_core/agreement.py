"""Display agreement between successive translations of growing audio."""

import re
from os.path import commonprefix

_NUMBER = re.compile(r"[0-9０-９]+(?:[.,，．][0-9０-９]+)*[.,，．]?$")


def stable_prefix(earlier: str, later: str) -> str:
    """Keep literal agreement without exposing a split word or decimal amount."""
    texts = (earlier.strip(), later.strip())
    shared = commonprefix(texts)
    tails = [s[len(shared) :] for s in texts]
    if _NUMBER.search(shared) and any(
        tail[:1].isalnum() or re.match(r"[.,，．][0-9０-９]", tail) for tail in tails
    ):
        shared = _NUMBER.sub("", shared)
    elif any(tail[:1].isalnum() for tail in tails):
        # Latin and Korean words generally have boundaries. Keep individual
        # Japanese and Chinese characters when the next character changes.
        shared = re.sub(r"[A-Za-z0-9가-힣]+$", "", shared)
    result = shared.rstrip()
    return result if sum(c.isalnum() for c in result) >= 2 else ""
