# Silero VAD CPU

Run Silero VAD v6.3 locally on a CPU. The library detects speech in audio files and NumPy arrays and returns speech intervals and frame-level probabilities.

## Installation

Requires Python 3.12 or later and Git.

```bash
python -m pip install "silero-vad-cpu @ git+https://github.com/KeisukeMiyamoto1324/silero-vad-engine.git"
```

The package includes the 16 kHz ONNX model. Inference runs offline after installation.

## Usage

```python
from silero_vad_cpu import SileroVADClient, SpeechOptions

client = SileroVADClient()

result = client.audio.vad.create(
    file="meeting.wav",
    options=SpeechOptions(threshold=0.5, min_silence_duration_ms=100),
)
for segment in result.segments:
    print(segment.start, segment.end)

results = client.audio.vad.create_batch(
    files=["meeting-a.wav", "meeting-b.wav"],
    workers=8,
)
```

Segment times are in seconds, and `result.probabilities` contains one speech probability per 32 ms frame. Batch results follow the input order. Reuse the client to keep the model session loaded.

### In-memory audio

Pass a NumPy array and its original sample rate to run inference directly on audio you have already loaded.

```python
result = client.audio.vad.create(audio=waveform, sample_rate=48000)
```

Arrays can be mono `(samples,)` or multichannel `(samples, channels)`, with normalized `float32` or `float64` samples or `int16` PCM. The library averages channels and resamples to 16 kHz as needed. To process several waveforms, pass them in `create_batch(files=[waveform_a, waveform_b], sample_rate=48000)`. In a mixed batch, each file supplies its own sample rate.

## Benchmarks

Measured on an AMD Ryzen Threadripper PRO 9975WX with ONNX Runtime 1.32.0 and Python 3.12.16, using 128 Japanese recordings totaling 32 hours, 56 minutes, and 12 seconds.

| Backend | Total inference time | Real-time speedup |
| --- | ---: | ---: |
| Official Silero frame ONNX | 166.44 s | 712× |
| Official Silero sequence ONNX | 94.05 s | 1,261× |
| Silero VAD CPU | 23.65 s | 5,014× |

Silero VAD CPU was 7.04× as fast as the official frame model and 3.98× as fast as the official sequence model. Default speech intervals matched on all 128 recordings. The maximum absolute probability difference was 0.000182.

With 12 workers, the full batch took 4.12 s, including audio decoding and speech interval detection. See the [benchmark instructions and raw results](benchmarks/README.md) for timing details and reproduction commands.

## Model license

The bundled CPU graph is derived from the official Silero VAD v6.3 sequence model, released under the MIT license. [Upstream model](https://github.com/snakers4/silero-vad/tree/v6.3) · [Bundled license](src/silero_vad_cpu/backend/models/LICENSE)
