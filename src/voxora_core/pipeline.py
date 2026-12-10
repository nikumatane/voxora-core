import re
from collections.abc import Iterator
from pathlib import Path

from .subtitles import Cue

LANGUAGES = {"zh": "简体中文", "en": "英语", "ja": "日语", "ko": "韩语"}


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
    ):
        asr, mt = Path(asr), Path(mt)
        for name in ("config.json", "model.bin", "tokenizer.json"):
            if not (asr / name).is_file():
                raise FileNotFoundError(f"missing local ASR file: {asr / name}")
        if not mt.is_file():
            raise FileNotFoundError(f"missing local translation model: {mt}")
        if target not in LANGUAGES:
            raise ValueError(f"unsupported translation target: {target}")
        if asr_device not in ("cpu", "cuda", "mps"):
            raise ValueError(f"unsupported Whisper device: {asr_device}")
        try:
            import onnxruntime
            from faster_whisper import WhisperModel
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(f"install voxora-core[inference]: {exc}") from exc

        # Silero VAD uses ONNX Runtime. Keep its usage telemetry disabled locally.
        onnxruntime.disable_telemetry_events()
        self.source = None if source == "auto" else source
        self.target = target
        self.context = context
        self._previous = None
        self._last_window: list[Cue] = []
        self.asr = WhisperModel(
            str(asr),
            device=asr_device,
            local_files_only=True,
            compute_type="int8" if asr_device == "cpu" else "float16",
        )
        self.mt = Llama(
            model_path=str(mt), n_gpu_layers=mt_gpu_layers, n_ctx=2048, verbose=False
        )

    def translate_text(self, text: str, previous: str = "") -> str:
        if previous:
            prompt = (
                f"〖背景信息〗\n{previous}\n请结合背景信息将以下文本翻译为"
                f"{LANGUAGES[self.target]}。\n〖待翻译文本〗\n{text}"
            )
        else:
            prompt = (
                f"将以下文本翻译为{LANGUAGES[self.target]}，注意只需要输出翻译后的结果，"
                f"不要额外解释：\n\n{text}"
            )
        response = self.mt.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            repeat_penalty=1.05,
        )
        choice = response["choices"][0]
        if choice["finish_reason"] == "length":
            raise RuntimeError("translation hit the token limit")
        result = choice["message"]["content"]
        if not result or not result.strip():
            raise RuntimeError("translator returned empty text")
        return result.strip()

    def transcribe_pcm(
        self, pcm: bytes, offset_ms: int = 0, *, live: bool = False, overlap_ms: int = 0
    ) -> Iterator[Cue]:
        """Translate mono 16 kHz PCM16-LE. Live windows have already passed VAD.

        overlap_ms is audio shared with the preceding input, not a time span
        to discard. Recovered words in that region can still be new.
        """
        if offset_ms < 0 or len(pcm) % 2:
            raise ValueError("expected a non-negative offset and whole PCM16 samples")
        if not 0 <= overlap_ms <= len(pcm) // 32 or (overlap_ms and not live):
            raise ValueError("overlap must be inside a live PCM window")
        if not pcm:
            return
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        segments, info = self.asr.transcribe(
            samples,
            language=self.source,
            beam_size=3,
            vad_filter=not live,
            word_timestamps=bool(overlap_ms),
            # Avoid repeated sampling of a low-confidence fragment after a cut.
            # Other windows keep faster-whisper's normal fallback policy.
            **({"temperature": 0.0} if overlap_ms else {}),
            vad_parameters={"min_silence_duration_ms": 450, "speech_pad_ms": 160},
            condition_on_previous_text=False,
        )
        prior = []
        if overlap_ms and self._previous and self._previous[1] == info.language:
            prior = self._last_window
        self._last_window = []
        for segment in segments:
            text = segment.text.strip()
            start = round(segment.start * 1000)
            end = min(round(segment.end * 1000), len(pcm) // 32)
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
            start += offset_ms
            end += offset_ms
            previous = ""
            if self.context and self._previous:
                last_end, language, last_text = self._previous
                if language == info.language and 0 <= start - last_end <= 2500:
                    previous = last_text
            translated = (
                text
                if info.language == self.target
                else self.translate_text(text, previous)
            )
            if self.context or live:
                self._previous = (end, info.language, text)
            cue = Cue(start, end, text, translated)
            if live:
                self._last_window.append(cue)
            yield cue

    def transcribe(self, path: Path | str) -> Iterator[Cue]:
        from .audio import chunks

        self._previous = None
        try:
            for start_ms, pcm in chunks(Path(path)):
                yield from self.transcribe_pcm(pcm, start_ms)
        finally:
            self._previous = None
