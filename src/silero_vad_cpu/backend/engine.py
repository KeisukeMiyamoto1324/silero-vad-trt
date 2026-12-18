from importlib.resources import files

import numpy as np
import onnxruntime as ort
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
DEFAULT_BLOCK_FRAMES = 128
FFT_SIZE = 256
FFT_HOP = FFT_SIZE // 2
MODEL_NAME = "silero_vad_16k_cpu.onnx"
_HANN = np.hanning(FFT_SIZE + 1)[:-1].astype(np.float32)


def cpu_session(model: str | bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


class Engine:
    def __init__(self, block_frames: int) -> None:
        if block_frames < 1:
            raise ValueError("block_frames must be positive")
        model = files("silero_vad_cpu.backend").joinpath("models", MODEL_NAME)
        self._session = cpu_session(model.read_bytes())
        self._block_frames = block_frames

    def probabilities(self, audio: NDArray[np.float32]) -> NDArray[np.float32]:
        frame_count = (audio.size + FRAME_SAMPLES - 1) // FRAME_SAMPLES
        output = np.empty(frame_count, dtype=np.float32)
        if not frame_count:
            return output

        # ---------------------------------------------------------
        # The first frame has zero context. Only the last frame can
        # need zero padding. LSTM state lives for this recording.
        # ---------------------------------------------------------
        h = c = np.zeros((1, 1, 128), dtype=np.float32)
        block_frames = min(self._block_frames, frame_count)
        frames = np.empty((block_frames, FRAME_SAMPLES + 2 * CONTEXT_SAMPLES), dtype=np.float32)
        payload = frames[:, CONTEXT_SAMPLES : CONTEXT_SAMPLES + FRAME_SAMPLES]
        for start in range(0, frame_count, block_frames):
            end = min(start + block_frames, frame_count)
            block = frames[: end - start]
            samples = audio[start * FRAME_SAMPLES : end * FRAME_SAMPLES]
            full_frames, remainder = divmod(samples.size, FRAME_SAMPLES)
            payload[:full_frames] = samples[: full_frames * FRAME_SAMPLES].reshape(full_frames, FRAME_SAMPLES)
            if remainder:
                payload[full_frames, :remainder] = samples[-remainder:]
                payload[full_frames, remainder:] = 0
            block[0, :CONTEXT_SAMPLES] = audio[start * FRAME_SAMPLES - CONTEXT_SAMPLES : start * FRAME_SAMPLES] if start else 0
            block[1:, :CONTEXT_SAMPLES] = payload[: len(block) - 1, -CONTEXT_SAMPLES:]

            # ---------------------------------------------------------
            # The v6.3 STFT drops its first reflected window. Of the
            # four remaining windows, only the last needs right padding.
            # ---------------------------------------------------------
            block[:, -CONTEXT_SAMPLES:] = block[:, -CONTEXT_SAMPLES - 2 : -2 * CONTEXT_SAMPLES - 2 : -1]
            windows = sliding_window_view(block, FFT_SIZE, axis=1)[:, ::FFT_HOP]
            features = np.abs(np.fft.rfft(windows * _HANN))
            output[start:end], h, c = self._session.run(None, {"features": features, "h": h, "c": c})
        return output
