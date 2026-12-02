from collections.abc import Iterator
from pathlib import Path

from .subtitles import Cue

LANGUAGES = {"zh": "简体中文", "en": "英语", "ja": "日语", "ko": "韩语"}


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
    ):
        asr, mt = Path(asr), Path(mt)
        for name in ("config.json", "model.bin", "tokenizer.json"):
            if not (asr / name).is_file():
                raise FileNotFoundError(f"missing local ASR file: {asr / name}")
        if not mt.is_file():
            raise FileNotFoundError(f"missing local translation model: {mt}")
        if target not in LANGUAGES:
            raise ValueError(f"unsupported translation target: {target}")
        try:
            from faster_whisper import WhisperModel
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(f"install voxora-core[inference]: {exc}") from exc

        self.source = None if source == "auto" else source
        self.target = target
        self.asr = WhisperModel(
            str(asr),
            device=asr_device,
            local_files_only=True,
            compute_type="int8" if asr_device == "cpu" else "float16",
        )
        self.mt = Llama(
            model_path=str(mt), n_gpu_layers=mt_gpu_layers, n_ctx=2048, verbose=False
        )

    def translate_text(self, text: str) -> str:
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

    def transcribe_pcm(self, pcm: bytes, offset_ms: int = 0) -> Iterator[Cue]:
        """Translate one 16 kHz mono signed PCM16-LE utterance."""
        if offset_ms < 0 or len(pcm) % 2:
            raise ValueError("expected a non-negative offset and whole PCM16 samples")
        if not pcm:
            return
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        segments, info = self.asr.transcribe(
            samples,
            language=self.source,
            beam_size=3,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 450, "speech_pad_ms": 160},
            condition_on_previous_text=False,
        )
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            start = round(segment.start * 1000)
            end = min(round(segment.end * 1000), len(pcm) // 32)
            if end <= start:
                continue
            translated = (
                text if info.language == self.target else self.translate_text(text)
            )
            yield Cue(offset_ms + start, offset_ms + end, text, translated)

    def transcribe(self, path: Path | str) -> Iterator[Cue]:
        from .audio import chunks

        for start_ms, pcm in chunks(Path(path)):
            yield from self.transcribe_pcm(pcm, start_ms)
