from ..backend.batching import Detector
from .vad.client import VADClient


class AudioClient:
    def __init__(self, detector: Detector) -> None:
        self.vad = VADClient(detector)
