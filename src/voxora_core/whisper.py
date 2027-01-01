"""Share a single encoder pass inside one auto-language Whisper window."""

from copy import copy

import numpy as np
from faster_whisper import WhisperModel


class LiveWhisper(WhisperModel):
    """Used for local MPS inference. Never change a caller-provided recognizer."""

    _align = False
    _saved = None

    def transcribe(self, audio, *args, **kwargs):
        # Pipeline disables VAD only for pre-segmented live PCM. The upstream
        # segment iterator is lazy, so each call needs its own cache lifetime.
        if args or kwargs.get("language") or kwargs.get("vad_filter", True):
            return super().transcribe(audio, *args, **kwargs)
        window = copy(self)  # share model weights, not per-window state
        window._align = True
        return super(LiveWhisper, window).transcribe(audio, **kwargs)

    def detect_language(self, *args, **kwargs):
        features = kwargs.get("features")
        if not self._align or features is None or features.shape[-1] < 2:
            return super().detect_language(*args, **kwargs)
        # faster-whisper excludes the last mel frame from the first decode.
        # Use that same span for detection, keeping the original detector
        # decision on ambiguous input. Neither path changes the decoder input.
        result = super().detect_language(**{**kwargs, "features": features[..., :-1]})
        self._align = False
        if result[1] < 0.80:
            return super().detect_language(**kwargs)
        return result

    def encode(self, features):
        if self._saved is not None and np.array_equal(self._saved[0], features):
            _, encoded = self._saved
            self._saved = None
            return encoded
        encoded = super().encode(features)
        if self._align:
            self._saved = features, encoded
        return encoded
