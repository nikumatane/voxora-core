"""Display agreement between successive translations of growing audio."""

import re
from os.path import commonprefix

_NUMBER = re.compile(r"[0-9０-９]+(?:[.,，．][0-9０-９]+)*[.,，．]?$")


_WORD = r"[A-Za-z가-힣]+(?:['’][A-Za-z]+)*"


def stable_prefix(earlier: str, later: str) -> str:
    """Keep literal agreement without exposing a split word or decimal amount."""
    texts = (earlier.strip(), later.strip())
    shared = commonprefix(texts)
    tails = [s[len(shared) :] for s in texts]
    if _NUMBER.search(shared) and any(
        tail[:1].isalnum() or re.match(r"[.,，．][0-9０-９]", tail) for tail in tails
    ):
        shared = _NUMBER.sub("", shared)
    elif any(tail[:1].isalnum() or re.match(r"['’][A-Za-z]", tail) for tail in tails):
        # Latin and Korean words generally have boundaries. Keep individual
        # Japanese and Chinese characters when the next character changes.
        shared = re.sub(r"[A-Za-z0-9가-힣]+(?:['’][A-Za-z]+)*['’]?$", "", shared)
    result = shared.rstrip()
    return result if sum(c.isalnum() for c in result) >= 2 else ""


def adaptive_prefix(
    earlier: str, later: str, *, source_agrees: bool, retry: bool
) -> str:
    """Prefer literal agreement, with a bounded tentative lead on long speech."""
    shared = stable_prefix(earlier, later)
    if shared:
        return shared
    if not (retry or source_agrees):
        return ""
    # Translation may reorder the same source phrase. Preview at most two
    # space-separated words or four Han/kana, never an unconfirmed quantity.
    start = re.match(rf"{_WORD}(?:[ ]+{_WORD})?|[一-鿿ぁ-ヿ]{{2,4}}", later.strip())
    lead = start.group() if start else ""
    if sum(c.isalnum() for c in lead) < 2 or re.search(
        r"[零一二三四五六七八九十百千]", lead
    ):
        return ""
    return lead
