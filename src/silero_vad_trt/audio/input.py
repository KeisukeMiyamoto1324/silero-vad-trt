from os import PathLike

import numpy as np
import soundfile as sf
import soxr
from numpy.typing import NDArray

from ..backend.models import SAMPLE_RATE

type AudioArray = NDArray[np.float32] | NDArray[np.float64] | NDArray[np.int16]
type AudioInput = str | PathLike[str] | AudioArray


def load_audio(source: AudioInput, sample_rate: int | None) -> NDArray[np.float32]:
    if isinstance(source, np.ndarray):
        if sample_rate is None or sample_rate < 1:
            raise ValueError("A positive sample_rate is required for NumPy audio")
        if source.ndim not in (1, 2) or (source.ndim == 2 and not source.shape[1]):
            raise ValueError("Audio must have shape (samples,) or (samples, channels)")
        if source.dtype not in (np.float32, np.float64, np.int16):
            raise TypeError("Audio must be float32, float64, or int16")
        audio = source.astype(np.float32, copy=False)
        if source.dtype == np.int16:
            audio *= np.float32(1 / 32768)
    else:
        audio, sample_rate = sf.read(source, dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE and audio.size:
        audio = soxr.resample(audio, sample_rate, SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)
