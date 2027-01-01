import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns
from typing import Self

from .audio import BYTES_PER_MS
from .glossary import Glossary
from .segmentation import Fragment, merge_fragments
from .subtitles import Cue
from .translation import LANGUAGES, target_name, translate_text

__all__ = ["LANGUAGES", "InferenceTiming", "LiveRecognition", "Pipeline"]


@dataclass(slots=True)
class InferenceTiming:
    """Accumulated Core processing times for one PCM window, without cue text."""

    prep_ms: float = 0.0
    asr_setup_ms: float = 0.0
    asr_decode_ms: float = 0.0
    mt_ms: float = 0.0
    mt_calls: int = 0


@dataclass(frozen=True, slots=True)
class LiveRecognition:
    """An uncommitted window in media time, with no model or audio references."""

    language: str
    fragments: tuple[Fragment, ...]


def _timed_segments(segments, timing: InferenceTiming):
    """Measure Whisper's lazy work, including the final next() but never a yield."""
    stream = iter(segments)
    while True:
        begin = monotonic_ns()
        try:
            segment = next(stream)
        except StopIteration:
            return
        finally:
            timing.asr_decode_ms += (monotonic_ns() - begin) / 1_000_000
        yield segment


def _repeated_opening(previous: str, text: str) -> bool:
    """Parallel English sentences can make a small translator copy the prior ending."""
    words = re.findall(r"[a-z0-9']+", text.casefold())
    if len(words) < 3:
        return False
    prior = re.findall(r"[a-z0-9']+", previous.casefold())
    return any(prior[i : i + 3] == words[:3] for i in range(len(prior) - 2))


def _month_boundary(previous: str, text: str) -> tuple[str, str]:
    """Restore a split Nov/Dec after an explicit year in Japanese or Chinese."""
    if (re.search(r"年の?十$", previous) and re.match(r"[一二]月", text)) or (
        re.search(r"年の?[1１]$", previous) and re.match(r"[12１２]月", text)
    ):
        return previous[:-1], previous[-1] + text
    return previous, text


def _new_words(words, previous: str, overlap_ms: int):
    """Trim a matching prefix only while the aligned words occupy reused audio."""

    def key(text):
        # Keep Latin words and numbers whole, including in mixed Japanese text.
        return re.findall(r"[a-z0-9]+|[^\W_]", text.casefold())

    suffix = key(previous)
    prefix = []
    skip = 0
    for index, word in enumerate(words):
        if round(word.end * 1000) > overlap_ms:
            break
        prefix += key(word.word)
        if prefix and suffix[-len(prefix) :] == prefix:
            skip = index + 1
    return words[skip:]


def _fragments(
    segments, offset_ms: int, duration_ms: int, prior: list[Cue], overlap_ms: int
) -> Iterator[Fragment]:
    for segment in segments:
        text = segment.text.strip()
        start = round(segment.start * 1000)
        end = min(round(segment.end * 1000), duration_ms)
        if prior and start < overlap_ms and segment.words:
            words = segment.words
            for cue in prior:
                covered = min(overlap_ms, cue.end_ms - offset_ms)
                onset = round(words[0].start * 1000)
                if not cue.start_ms - offset_ms <= onset < covered:
                    continue
                words = _new_words(words, cue.source_text, covered)
                if not words:
                    break
            if not words:
                continue
            if len(words) != len(segment.words):
                text = "".join(w.word for w in words).strip()
                start = round(1000 * words[0].start)
            covered = min(overlap_ms, prior[-1].end_ms - offset_ms)
            if end > covered:
                start = max(start, covered)
        if not text or end <= start:
            continue
        yield start + offset_ms, end + offset_ms, text


class Pipeline:
    """Load both engines once per session and stream completed cues in media time."""

    def __init__(
        self,
        asr: Path | str,
        mt: Path | str,
        *,
        source="auto",
        target="zh",
        asr_device="cpu",
        mt_gpu_layers=-1,
        context=False,
        glossary: Glossary | None = None,
    ):
        asr, mt = Path(asr), Path(mt)
        for name in ("config.json", "model.bin", "tokenizer.json"):
            if not (asr / name).is_file():
                raise FileNotFoundError(f"missing local ASR file: {asr / name}")
        if not mt.is_file():
            raise FileNotFoundError(f"missing local translation model: {mt}")
        target_name(target)
        if asr_device not in ("cpu", "cuda", "mps"):
            raise ValueError(f"unsupported Whisper device: {asr_device}")
        try:
            import onnxruntime
            from llama_cpp import Llama

            if asr_device == "mps":
                from .whisper import LiveWhisper as WhisperModel
            else:
                from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(f"install voxora-core[inference]: {exc}") from exc

        # Silero VAD uses ONNX Runtime. Keep its usage telemetry disabled locally.
        onnxruntime.disable_telemetry_events()
        recognizer = WhisperModel(
            str(asr),
            device=asr_device,
            local_files_only=True,
            compute_type="int8" if asr_device == "cpu" else "float16",
        )
        translator = Llama(
            model_path=str(mt), n_gpu_layers=mt_gpu_layers, n_ctx=2048, verbose=False
        )

        self._initialize(recognizer, translator, source, target, context, glossary)

    @classmethod
    def from_engines(
        cls,
        asr,
        mt,
        *,
        source="auto",
        target="zh",
        context=False,
        glossary: Glossary | None = None,
    ) -> Self:
        """Start a fresh session using caller-owned, already loaded local engines."""
        target_name(target)
        session = cls.__new__(cls)
        session._initialize(asr, mt, source, target, context, glossary)
        return session

    def _initialize(self, asr, mt, source, target, context, glossary):
        self.asr = asr
        self.mt = mt
        self.source = None if source == "auto" else source
        self.target = target
        self.context = context
        self.glossary = glossary
        self._previous = None
        self._last_window: list[Cue] = []

    def translate_text(
        self,
        text: str,
        previous: str = "",
        *,
        on_update: Callable[[str], None] | None = None,
    ) -> str:
        return translate_text(
            self.mt,
            text,
            source=getattr(self, "source", None),
            target=self.target,
            previous=previous,
            glossary=getattr(self, "glossary", None),
            on_update=on_update,
        )

    def transcribe_pcm(
        self,
        pcm: bytes,
        offset_ms: int = 0,
        *,
        live: bool = False,
        overlap_ms: int = 0,
        smart: bool = False,
        timing: InferenceTiming | None = None,
    ) -> Iterator[Cue]:
        """Translate mono 16 kHz PCM16-LE. Live windows have already passed VAD.

        overlap_ms is audio shared with the preceding input, not a time span
        to discard. Recovered words in that region can still be new.
        smart joins related fragments inside this window before translation.
        Supply a fresh timing object and consume the iterator for complete totals.
        """
        return self._window(
            pcm, offset_ms, live=live, overlap_ms=overlap_ms, smart=smart, timing=timing
        )

    def recognize_live(
        self,
        pcm: bytes,
        offset_ms: int = 0,
        *,
        overlap_ms: int = 0,
        timing: InferenceTiming | None = None,
        draft: bool = False,
    ) -> LiveRecognition:
        """Decode without advancing the live history.

        Use draft only for a disposable preview of a few seconds of speech.
        It limits decoding work and can truncate the last fragment.
        """
        language, fragments = self._recognize(
            pcm, offset_ms, live=True, overlap_ms=overlap_ms, timing=timing, draft=draft
        )
        return LiveRecognition(language, tuple(fragments))

    def commit_live(
        self,
        recognition: LiveRecognition,
        *,
        timing: InferenceTiming | None = None,
        on_update: Callable[[str], None] | None = None,
    ) -> Iterator[Cue]:
        """Consume once in order. Discard alternatives before committing the next window."""
        return self._emit(
            recognition.language,
            recognition.fragments,
            live=True,
            timing=timing,
            on_update=on_update,
        )

    def preview_live(
        self,
        recognition: LiveRecognition,
        *,
        on_update: Callable[[str], None] | None = None,
    ) -> Iterator[Cue]:
        """Translate an unfinished prefix without changing context or overlap history."""
        return self._emit(
            recognition.language,
            recognition.fragments,
            live=False,
            timing=None,
            on_update=on_update,
            preview=True,
        )

    def _window(
        self,
        pcm: bytes,
        offset_ms: int,
        *,
        live=False,
        overlap_ms=0,
        smart=False,
        timing: InferenceTiming | None = None,
    ) -> Iterator[Cue]:
        language, fragments = self._recognize(
            pcm, offset_ms, live=live, overlap_ms=overlap_ms, timing=timing
        )
        if smart and language != self.target:
            fragments = merge_fragments(fragments, language)
        yield from self._emit(language, fragments, live=live, timing=timing)

    def _recognize(
        self,
        pcm: bytes,
        offset_ms: int,
        *,
        live: bool,
        overlap_ms: int,
        timing: InferenceTiming | None,
        draft: bool = False,
    ) -> tuple[str, Iterator[Fragment]]:
        if offset_ms < 0 or len(pcm) % 2:
            raise ValueError("expected a non-negative offset and whole PCM16 samples")
        if not 0 <= overlap_ms <= len(pcm) // BYTES_PER_MS or (overlap_ms and not live):
            raise ValueError("overlap must be inside a live PCM window")
        if not pcm:
            # No window to commit. A decoded silent window still has a language.
            return "", iter(())
        import numpy as np

        begin = monotonic_ns() if timing is not None else 0
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if timing is not None:
            timing.prep_ms += (monotonic_ns() - begin) / 1_000_000
            begin = monotonic_ns()
        try:
            segments, info = self.asr.transcribe(
                samples,
                language=self.source,
                beam_size=1 if draft else 3,
                vad_filter=not live,
                word_timestamps=bool(overlap_ms),
                # Partial words can trigger several long temperature retries.
                # Cap only disposable drafts, never a candidate for commit.
                **({"temperature": 0.0} if overlap_ms or draft else {}),
                **({"max_new_tokens": 48} if draft else {}),
                vad_parameters={"min_silence_duration_ms": 450, "speech_pad_ms": 160},
                condition_on_previous_text=False,
            )
        finally:
            if timing is not None:
                timing.asr_setup_ms += (monotonic_ns() - begin) / 1_000_000
        if timing is not None:
            segments = _timed_segments(segments, timing)
        prior = []
        if overlap_ms and self._previous and self._previous[1] == info.language:
            prior = self._last_window
        return info.language, _fragments(
            segments, offset_ms, len(pcm) // BYTES_PER_MS, prior, overlap_ms
        )

    def _emit(
        self,
        language: str,
        source: Iterable[Fragment],
        *,
        live: bool,
        timing: InferenceTiming | None,
        on_update: Callable[[str], None] | None = None,
        preview: bool = False,
    ) -> Iterator[Cue]:
        if not language:
            return
        if not preview:
            self._last_window = []
        prior = self._previous if self.context else None
        for start, end, text in source:
            previous = ""
            current = text
            if self.context and prior:
                last_end, last_language, last_text = prior
                if last_language == language and 0 <= start - last_end <= 2500:
                    previous = last_text
                    if live and language == "en" and _repeated_opening(previous, text):
                        previous = ""
                    # Keep the original recognition for alignment and history.
                    if language in ("ja", "zh") and start - last_end <= 480:
                        previous, current = _month_boundary(previous, text)
            if language == self.target:
                translated = text
                if on_update is not None:
                    on_update(text)
            else:
                begin = monotonic_ns() if timing is not None else 0
                try:
                    if on_update is None:
                        translated = self.translate_text(current, previous)
                    else:
                        translated = self.translate_text(
                            current, previous, on_update=on_update
                        )
                finally:
                    if timing is not None:
                        timing.mt_ms += (monotonic_ns() - begin) / 1_000_000
                        timing.mt_calls += 1
            prior = (end, language, text)
            if not preview and (self.context or live):
                self._previous = prior
            cue = Cue(start, end, text, translated)
            if live:
                self._last_window.append(cue)
            yield cue

    def transcribe(
        self,
        path: Path | str,
        *,
        smart: bool = False,
        progress: Callable[[int], None] | None = None,
    ) -> Iterator[Cue]:
        """Report the media end time in ms after each window, including silence."""
        from .audio import chunks

        self._previous = None
        try:
            for start_ms, pcm in chunks(Path(path)):
                if smart:
                    yield from self._window(pcm, start_ms, smart=True)
                else:
                    yield from self.transcribe_pcm(pcm, start_ms)
                if progress is not None:
                    progress(start_ms + len(pcm) // BYTES_PER_MS)
        finally:
            self._previous = None
