from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Cue:
    start_ms: int
    end_ms: int
    source_text: str
    target_text: str

    def __post_init__(self):
        if self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ValueError("expected 0 <= start_ms < end_ms")
        if not self.target_text.strip():
            raise ValueError("empty subtitle text")


def _timestamp(ms: int) -> str:
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def write_srt(cues: Iterable[Cue], path: Path | str, bilingual: bool = False) -> int:
    """Consume the stream once. Never overwrite an existing file or leave a partial SRT."""
    path = Path(path)
    out = path.open("x", encoding="utf-8", newline="\n")
    count = 0
    try:
        with out:
            for count, cue in enumerate(cues, start=1):
                source = " ".join(cue.source_text.split())
                text = " ".join(cue.target_text.split())
                if bilingual and source and source != text:
                    text = source + "\n" + text
                out.write(
                    f"{count}\n{_timestamp(cue.start_ms)} --> {_timestamp(cue.end_ms)}\n{text}\n\n"
                )
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return count
