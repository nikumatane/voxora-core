"""Local speech translation. Importing this module never loads model weights."""

from .pipeline import Pipeline
from .subtitles import Cue, write_srt

__all__ = ["Cue", "Pipeline", "write_srt"]
