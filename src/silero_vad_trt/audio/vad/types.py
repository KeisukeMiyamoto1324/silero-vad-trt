from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SpeechOptions:
    threshold: float = 0.5
    min_speech_duration_ms: float = 250
    min_silence_duration_ms: float = 100
    speech_pad_ms: float = 30

    def __post_init__(self) -> None:
        if not 0 < self.threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        durations = (self.min_speech_duration_ms, self.min_silence_duration_ms, self.speech_pad_ms)
        if any(not isfinite(value) or value < 0 for value in durations):
            raise ValueError("Speech duration, silence duration, and padding must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    start: float
    end: float


@dataclass(frozen=True, slots=True, eq=False)
class AudioVADCreateResponse:
    segments: tuple[SpeechSegment, ...]
    probabilities: NDArray[np.float32]
