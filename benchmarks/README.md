# Benchmarks

Install the package from GitHub and run the benchmark from a checkout of this repository. Place your WAV recordings under `data/` or point `--data` at their directory.

```bash
python -m pip install "silero-vad-cpu @ git+https://github.com/KeisukeMiyamoto1324/silero-vad-engine.git"
git clone https://github.com/KeisukeMiyamoto1324/silero-vad-engine.git
cd silero-vad-engine
python -m benchmarks.run --data data --reference frame sequence \
  --workers 1 4 8 12 --trials 3 --output outputs/vad.json
```

The benchmark downloads the requested official models from GitHub and verifies their SHA-256 hashes. Pass `--reference-dir` to use local copies of `silero_vad.onnx` and `silero_vad_16k_sequence.onnx`. Pass `--batch-only` and omit `--reference` to measure end-to-end processing alone.

## Timing

Inference timing starts with decoded audio and ends at the frame probabilities. The published comparison measures four groups of recordings concurrently, one single-threaded inference process per CPU core, and adds the four elapsed inference times. All three backends process the same recordings. Real-time speedup is the total audio duration divided by that sum. [Inference results](ja-audio-inference.json)

Batch timing covers file decoding through speech interval detection. The published results are the median of three runs per worker count with CPU affinity set to cores 8–19. Both measurements exclude model initialization and warm-up. [Batch results](ja-audio-batch.json)

| Workers | End-to-end time |
| ---: | ---: |
| 1 | 25.88 s |
| 4 | 7.38 s |
| 8 | 4.67 s |
| 12 | 4.12 s |

## CPU model

The optimized model uses NumPy's real FFT for the frequency transform and ONNX Runtime matrix multiplication for the encoder convolutions. The default block size is 128 frames (4.096 s). Each block carries the waveform context and LSTM state into the next one. Use `--block-frames` to benchmark a different size.

To regenerate the optimized graph from a local copy of the official v6.3 sequence model, install the development extra and run the exporter.

```bash
python -m pip install "silero-vad-cpu[dev] @ git+https://github.com/KeisukeMiyamoto1324/silero-vad-engine.git"
python -m silero_vad_cpu.backend.export /path/to/silero_vad_16k_sequence.onnx ./silero_vad_16k_cpu.onnx
```
