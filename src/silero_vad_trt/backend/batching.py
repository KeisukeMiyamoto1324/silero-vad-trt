from collections import OrderedDict
from collections.abc import Iterable
from threading import Lock

from .cuda import use_device
from .models import FRAME_SAMPLES
from .runtime import Runtime, Samples


class Detector:
    def __init__(self, device: int, batch_size: int, block_frames: int) -> None:
        if min(batch_size, block_frames) < 1:
            raise ValueError("batch_size and block_frames must be positive")
        if device < 0:
            raise ValueError("device must be non-negative")
        self.device = device
        self.batch_size = batch_size
        self.block_frames = block_frames
        self._lock = Lock()
        self._closed = False
        self._runtimes: OrderedDict[tuple[int, int], Runtime] = OrderedDict()

    def run(self, recordings: Iterable[tuple[int, Samples]], count: int, frames: int | None = None) -> list[tuple[Samples, int]]:
        with self._lock, use_device(self.device):
            if self._closed:
                raise RuntimeError("The Silero VAD client is closed")
            batch_size = min(count, self.batch_size)
            block_frames = self.block_frames if frames is None else min(self.block_frames, 1 << (frames - 1).bit_length())
            shape = batch_size, block_frames
            if shape not in self._runtimes:
                if len(self._runtimes) >= 4:
                    self._runtimes.popitem(last=False)[1].close()
                self._runtimes[shape] = Runtime(self.device, *shape)
            self._runtimes.move_to_end(shape)
            return self._runtimes[shape].run(recordings, count)

    def close(self) -> None:
        with self._lock:
            while self._runtimes:
                self._runtimes.popitem()[1].close()
            self._closed = True


def frame_count(samples: int) -> int:
    return (samples + FRAME_SAMPLES - 1) // FRAME_SAMPLES
