"""Conservative pre-translation joins within a single offline ASR window."""

import re
from collections.abc import Iterable, Iterator

type Fragment = tuple[int, int, str]  # start ms, end ms, source text

_NUMBER = r"[0-9零〇一二两兩三四五六七八九十百千万萬亿億]+"
_TERMINAL = re.compile(r"[.!?;。！？；…][\"'”’）)」』]*$")
_REPLY = re.compile(r"(?:yes|no|okay|ok|yeah)\b", re.IGNORECASE)


def _continues(left: str, right: str, language: str) -> bool:
    if _TERMINAL.search(left):
        return False
    if language == "en":
        if _REPLY.fullmatch(left) or _REPLY.match(right):
            return False
        return bool(
            right[0].islower()
            or re.search(
                r"(?:\b(?:a|an|the|to|at|in|on|of|for|with|and|or)|,)$",
                left,
                re.IGNORECASE,
            )
            # A proper name can be split between two capitalized words.
            or (right[0].isupper() and re.search(r"\s[A-Z][a-z]+$", left))
        )
    if language == "zh":
        return bool(
            (
                re.search(_NUMBER + "$", left)
                and right[0] in "年月日天时時分秒岁歲元人个個次名米万萬亿億"
            )
            or (
                left.endswith(("数", "數", "量"))
                and re.match(r"^(?:已|达|達|超过|超過|约|約|为|為|是)", right)
            )
            or left.endswith(("就是说", "就是說", "意味着", "意味著", "例如", "比如"))
            or (
                re.search(_NUMBER + r"[人位名]$", left)
                and right.startswith(("往往", "通常", "都会", "都會", "常常"))
            )
            or re.search(r"[在于於]" + _NUMBER + r"年[^，。]*[前后後]$", left)
        )
    if language == "ja":
        return left.endswith(("を", "へ", "に", "の", "で")) and not right.startswith(
            (
                "はい",
                "いいえ",
                "ええ",
                "うん",
                "いや",
                "そうです",
                "あ、",
                "え、",
                "いえ、",
            )
        )
    return False


def merge_fragments(fragments: Iterable[Fragment], language: str) -> Iterator[Fragment]:
    """Keep outer timing and every word, buffering only the pending group."""
    pending = None
    for start, end, text in fragments:
        if pending is not None:
            first, last, prior = pending
            if (
                0 <= start - last <= 250
                and end - first <= 9000
                and _continues(prior, text, language)
            ):
                separator = " " if language == "en" else ""
                pending = (first, end, prior + separator + text)
                continue
            yield pending
        pending = (start, end, text)
    if pending is not None:
        yield pending
