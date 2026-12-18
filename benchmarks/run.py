import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import soundfile as sf
import tensorrt as trt
from cuda.bindings import runtime as cuda

from silero_vad_trt import SileroVADClient
from silero_vad_trt.audio.input import AudioInput, load_audio
from silero_vad_trt.backend.cuda import checked
from silero_vad_trt.backend.models import DEFAULT_BATCH_SIZE, DEFAULT_BLOCK_FRAMES, SAMPLE_RATE


def measure(client: SileroVADClient, sources: Sequence[AudioInput], workers: int, trials: int, duration: float) -> dict[str, float | list[float]]:
    client.audio.vad.create_batch(files=sources, sample_rate=SAMPLE_RATE, workers=workers)
    seconds = []
    for _ in range(trials):
        start = perf_counter()
        client.audio.vad.create_batch(files=sources, sample_rate=SAMPLE_RATE, workers=workers)
        seconds.append(perf_counter() - start)
    elapsed = median(seconds)
    return {"seconds": seconds, "median_seconds": elapsed, "real_time_factor_speedup": duration / elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TensorRT FP32 Silero VAD")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--mode", choices=("arrays", "files", "both"), default="both")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--block-frames", type=int, default=DEFAULT_BLOCK_FRAMES)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.trials < 1:
        parser.error("--workers and --trials must be positive")
    paths = sorted(path for path in args.data.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    if not paths:
        parser.error(f"No WAV files found under {args.data}")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        duration = sum(info.duration for info in executor.map(sf.info, paths))
    properties = checked(cuda.cudaGetDeviceProperties(args.device))
    report = {
        "gpu": properties.name.decode(),
        "tensorrt": trt.__version__,
        "precision": "FP32",
        "recordings": len(paths),
        "audio_seconds": duration,
        "batch_size": args.batch_size,
        "block_frames": args.block_frames,
        "workers": args.workers,
    }
    print(f"Benchmarking {len(paths)} recordings ({duration:.1f} s)", flush=True)
    with SileroVADClient(device=args.device, batch_size=args.batch_size, block_frames=args.block_frames) as client:
        if args.mode in ("arrays", "both"):
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                audio = list(executor.map(partial(load_audio, sample_rate=None), paths))
            report["arrays"] = measure(client, audio, args.workers, args.trials, duration)
            del audio
        if args.mode in ("files", "both"):
            report["files"] = measure(client, paths, args.workers, args.trials, duration)
    result = json.dumps(report, indent=2) + "\n"
    print(result, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)


if __name__ == "__main__":
    main()
