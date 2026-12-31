"""Small, local source-to-target glossaries for a single language pair."""

import json
import re
from pathlib import Path


class Glossary:
    def __init__(self, terms: dict[str, str]):
        if not isinstance(terms, dict) or not 1 <= len(terms) <= 64:
            raise ValueError("expected a JSON object with 1 to 64 term pairs")
        for term in (*terms, *terms.values()):
            if (
                not isinstance(term, str)
                or not 1 <= len(term) <= 48
                or not term.isprintable()
                or term.strip() != term
                or any(c in term for c in "〖〗")
            ):
                raise ValueError("expected single-line terms of 1 to 48 characters")
        # Match whole English words, optionally plural. Japanese and Chinese
        # terms can be adjacent to other letters without any whitespace.
        self.terms = {k.casefold(): v for k, v in terms.items()}
        if len(self.terms) != len(terms):
            raise ValueError("duplicate glossary term ignoring case")
        expressions = []
        for key in sorted(self.terms, key=len, reverse=True):
            word = re.escape(key)
            if re.match("[a-z0-9]", key):
                word = r"(?<![a-z0-9])" + word
            if re.search("[a-z0-9]$", key):
                word += r"(?=s?(?![a-z0-9]))"
            expressions.append(word)
        self.pattern = re.compile("|".join(expressions))

    @classmethod
    def load(cls, path: Path):
        def unique(pairs):
            terms = dict(pairs)
            if len(terms) != len(pairs):
                raise ValueError("duplicate glossary term")
            return terms

        return cls(
            json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
        )

    def hints(self, text: str) -> str:
        # Bound prompt cost and avoid priming the model with unspoken terms.
        matches = dict.fromkeys(self.pattern.findall(text.casefold()))
        return "；".join(f"{key} → {self.terms[key]}" for key in list(matches)[:6])
