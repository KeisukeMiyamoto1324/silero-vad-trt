from importlib.resources import files

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
INPUT_SAMPLES = FRAME_SAMPLES + CONTEXT_SAMPLES
STATE_SIZE = 128
DEFAULT_BLOCK_FRAMES = 128
DEFAULT_BATCH_SIZE = 16


def model_bytes() -> bytes:
    return files(__package__).joinpath("models", "silero_vad_16k_sequence.onnx").read_bytes()
