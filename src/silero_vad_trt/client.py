from types import TracebackType
from typing import Self

from .audio.client import AudioClient
from .backend.batching import Detector
from .backend.models import DEFAULT_BATCH_SIZE, DEFAULT_BLOCK_FRAMES


class SileroVADClient:
    def __init__(self, *, device: int = 0, batch_size: int = DEFAULT_BATCH_SIZE, block_frames: int = DEFAULT_BLOCK_FRAMES) -> None:
        self._detector = Detector(device, batch_size, block_frames)
        self.audio = AudioClient(self._detector)

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        self.close()
