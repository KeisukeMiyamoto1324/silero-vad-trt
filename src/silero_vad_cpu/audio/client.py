from ..backend.engine import Engine
from .vad.client import VADClient


class AudioClient:
    def __init__(self, engine: Engine) -> None:
        self.vad = VADClient(engine)
