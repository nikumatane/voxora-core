"""Unambiguous pairs of spoken screen dimensions for English translation."""

import re

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_VALUES = {word: value for value, word in enumerate(_ONES)}
_VALUES.update({name: value * 10 for value, name in enumerate(_TENS, 2)})
_NUMBER = r"\b(?:" + "|".join([*_VALUES, "thousand", "hundred"]) + r")\b"
_SIDE = rf"{_NUMBER}(?:[- ]{_NUMBER})*"
_PAIR = re.compile(rf"({_SIDE}) by ({_SIDE})", re.IGNORECASE)
_SCREEN = re.compile(
    r"\b(?:pixels?|resolution|dimensions?|measures|screen|display)\b", re.IGNORECASE
)


def _small(words):
    values = [_VALUES.get(w) for w in words]
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        a, b = values
        if a and a >= 20 and b and b < 10:
            return a + b
    return None


def _side(phrase):
    words = phrase.lower().replace("-", " ").split()
    # "one thousand eighty", "seven hundred twenty"
    if len(words) > 1 and words[1] in ("thousand", "hundred"):
        scale = 1000 if words[1] == "thousand" else 100
        head = _small(words[:1])
        tail = _small(words[2:]) if words[2:] else 0
        if head and head < 10 and tail is not None:
            return head * scale + tail
        return None
    # Screen sizes are also read as pairs of two-digit groups.
    for split in (1, 2):
        head = _small(words[:split])
        tail = _small(words[split:])
        if head and head >= 10 and tail and tail >= 10:
            return head * 100 + tail
    return None


def screen_dimensions(text: str) -> str:
    """Leave ambiguous readings and quantities outside display contexts alone."""
    if not _SCREEN.search(text):
        return text

    def replace(match):
        width, height = map(_side, match.groups())
        if width and height and min(width, height) >= 100:
            return f"{width} × {height}"
        return match[0]

    return _PAIR.sub(replace, text)
