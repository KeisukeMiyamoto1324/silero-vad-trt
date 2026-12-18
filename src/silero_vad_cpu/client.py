from .audio.client import AudioClient
from .backend.engine import DEFAULT_BLOCK_FRAMES, Engine


class SileroVADClient:
    def __init__(self, *, block_frames: int = DEFAULT_BLOCK_FRAMES) -> None:
        self.audio = AudioClient(Engine(block_frames))
