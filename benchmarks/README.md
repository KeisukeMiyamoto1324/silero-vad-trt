# Benchmarks

Install the package from GitHub and run the benchmark from a checkout. Place WAV recordings under `data/` or pass another directory with `--data`.

```bash
python -m pip install "silero-vad-trt @ git+https://github.com/KeisukeMiyamoto1324/silero-vad-engine.git"
python -m benchmarks.run --data data --workers 12 --trials 3 --output outputs/vad.json
```

Both timing modes include GPU transfers, TensorRT inference, and speech interval extraction. Array timing starts with decoded, 16 kHz mono NumPy waveforms. File timing also includes decoding and resampling when needed. Each mode runs one untimed warm-up before reporting the median.

## Japanese audio

128 recordings totaling 32 h 56 min 12 s, measured on an RTX 5090 with TensorRT 11.5, 16 GPU lanes, 128 frames per block, and 12 file workers. [Full results](ja-audio-tensorrt-fp32.json)

| Input | Median of 3 runs | Audio duration ÷ elapsed time |
| --- | ---: | ---: |
| NumPy arrays | 2.87 s | 41,324× |
| WAV files | 3.25 s | 36,511× |

All 128 recordings produced the same speech intervals as the previous CPU implementation. The largest absolute probability difference was 0.000313.
