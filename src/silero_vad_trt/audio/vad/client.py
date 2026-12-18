from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

from ...backend.batching import Detector, frame_count
from ...backend.runtime import Samples
from ..input import AudioArray, AudioInput, load_audio
from .segments import speech_segments
from .types import AudioVADCreateResponse, SpeechOptions


def decode_batch(files: Sequence[AudioInput], sample_rate: int | None, workers: int) -> Iterator[tuple[int, Samples]]:
    if all(isinstance(source, np.ndarray) for source in files):
        for index in sorted(range(len(files)), key=lambda index: -np.asarray(files[index]).size):
            yield index, load_audio(files[index], sample_rate)
        return

    indexed = iter(enumerate(files))
    with ThreadPoolExecutor(max_workers=min(workers, len(files))) as executor:
        pending = deque((index, executor.submit(load_audio, source, sample_rate)) for index, source in islice(indexed, workers))
        for index, source in indexed:
            result_index, future = pending.popleft()
            pending.append((index, executor.submit(load_audio, source, sample_rate)))
            yield result_index, future.result()
        for index, future in pending:
            yield index, future.result()


class VADClient:
    def __init__(self, detector: Detector) -> None:
        self._detector = detector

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
        if not samples.size:
            return AudioVADCreateResponse((), np.empty(0, dtype=np.float32))
        ((probabilities, sample_count),) = self._detector.run(((0, samples),), 1, frame_count(samples.size))
        return AudioVADCreateResponse(speech_segments(probabilities, sample_count, options), probabilities)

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
        if not len(files):
            return []
        if len(files) == 1:
            return [self.create(file=files[0], sample_rate=sample_rate, options=options)]

        recordings = decode_batch(files, sample_rate, workers)
        try:
            outputs = self._detector.run(recordings, len(files))
        finally:
            recordings.close()
        return [AudioVADCreateResponse(speech_segments(probabilities, count, options), probabilities) for probabilities, count in outputs]
