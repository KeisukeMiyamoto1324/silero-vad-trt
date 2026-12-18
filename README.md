# Silero VAD TensorRT

Detect speech locally on an NVIDIA GPU with [Silero VAD v6.3](https://github.com/snakers4/silero-vad/tree/v6.3) and TensorRT FP32. The model returns speech intervals and one probability per 32 ms frame.

## Installation

Use Python 3.12 or later, a CUDA 13-compatible NVIDIA driver, and a GPU and platform supported by [TensorRT 11](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html).

```bash
python -m pip install "silero-vad-trt @ git+https://github.com/KeisukeMiyamoto1324/silero-vad-engine.git"
```

The first inference for a batch and block shape builds a GPU-specific TensorRT plan. Plans are cached in `~/.cache/silero-vad-trt` by default. Set `SILERO_TRT_CACHE` to use a different directory.

## Usage

```python
import soundfile as sf

from silero_vad_trt import SileroVADClient, SpeechOptions

with SileroVADClient() as client:
    vad = client.audio.vad
    result = vad.create(file="speech.wav")
    for segment in result.segments:
        print(f"{segment.start:.3f}–{segment.end:.3f} s")

    waveform, sample_rate = sf.read("speech.wav", dtype="float32")
    result = vad.create(audio=waveform, sample_rate=sample_rate)
    print(result.probabilities)

    batch = vad.create_batch(
        files=["speech.wav", waveform],
        sample_rate=sample_rate,
        options=SpeechOptions(threshold=0.5),
    )
```

NumPy arrays accept `float32`, `float64`, or `int16` and shape `(samples,)` or `(samples, channels)`. Multichannel input is downmixed and audio is resampled to 16 kHz. Batch results follow input order. `workers` controls file decoding concurrency. `SileroVADClient(device=0, batch_size=16, block_frames=128)` controls GPU placement and inference shape.

The CUDA runtime packs the waveform frames on the GPU and keeps each recording's LSTM state on the GPU across blocks. TensorRT runs the full model in FP32 with TF32 disabled and replays a CUDA Graph for each block.

## Benchmarks

See [benchmarks](benchmarks/README.md) for the command and results.
