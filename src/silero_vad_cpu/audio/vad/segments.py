import numpy as np
from numpy.typing import NDArray

from ...backend.engine import FRAME_SAMPLES, SAMPLE_RATE
from .types import SpeechOptions, SpeechSegment


def speech_segments(probabilities: NDArray[np.float32], samples: int, options: SpeechOptions) -> tuple[SpeechSegment, ...]:
    min_speech = options.min_speech_duration_ms * SAMPLE_RATE / 1000
    min_silence = options.min_silence_duration_ms * SAMPLE_RATE / 1000
    negative_threshold = max(options.threshold - 0.15, 0.01)
    regions: list[tuple[int, int]] = []
    start = silence_start = None
    for position, probability in enumerate(probabilities.tolist()):
        sample = position * FRAME_SAMPLES
        if probability >= options.threshold:
            silence_start = None
            if start is None:
                start = sample
        elif start is not None and probability < negative_threshold:
            if silence_start is None:
                silence_start = sample
            if sample - silence_start >= min_silence:
                if silence_start - start > min_speech:
                    regions.append((start, silence_start))
                start = silence_start = None
    if start is not None and samples - start > min_speech:
        regions.append((start, samples))
    if not regions:
        return ()

    pad = int(options.speech_pad_ms * SAMPLE_RATE / 1000)
    first = max(0, regions[0][0] - pad)
    starts = [first]
    ends: list[int] = []
    for (_, end), (next_start, _) in zip(regions, regions[1:]):
        margin = min(pad, (next_start - end) // 2)
        ends.append(end + margin)
        starts.append(next_start - margin)
    ends.append(min(samples, regions[-1][1] + pad))
    return tuple(SpeechSegment(start / SAMPLE_RATE, end / SAMPLE_RATE) for start, end in zip(starts, ends, strict=True))
