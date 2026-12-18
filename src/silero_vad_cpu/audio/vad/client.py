from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from ...backend.engine import Engine
from ..input import AudioArray, AudioInput, load_audio
from .segments import speech_segments
from .types import AudioVADCreateResponse, SpeechOptions


class VADClient:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create(
        self,
        *,
        file: AudioInput | None = None,
        audio: AudioArray | None = None,
        sample_rate: int | None = None,
        options: SpeechOptions = SpeechOptions(),
    ) -> AudioVADCreateResponse:
        source = audio if audio is not None else file
        if source is None or (audio is not None and file is not None):
            raise ValueError("Pass exactly one of file or audio")
        if audio is not None and not isinstance(audio, np.ndarray):
            raise TypeError("audio must be a NumPy array")

        samples = load_audio(source, sample_rate)
        probabilities = self._engine.probabilities(samples)
        segments = speech_segments(probabilities, samples.size, options)
        return AudioVADCreateResponse(segments, probabilities)

    def create_batch(
        self,
        *,
        files: Sequence[AudioInput],
        sample_rate: int | None = None,
        options: SpeechOptions = SpeechOptions(),
        workers: int = 8,
    ) -> list[AudioVADCreateResponse]:
        if workers < 1:
            raise ValueError("workers must be positive")
        if workers == 1 or len(files) < 2:
            return [self.create(file=file, sample_rate=sample_rate, options=options) for file in files]

        detect = partial(self._detect, sample_rate=sample_rate, options=options)
        with ThreadPoolExecutor(max_workers=min(workers, len(files))) as executor:
            return list(executor.map(detect, files))

    def _detect(self, file: AudioInput, *, sample_rate: int | None, options: SpeechOptions) -> AudioVADCreateResponse:
        return self.create(file=file, sample_rate=sample_rate, options=options)
