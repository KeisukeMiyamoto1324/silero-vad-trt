import argparse
import hashlib
import json
import platform
from collections.abc import Callable, Iterator
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from silero_vad_cpu import SileroVADClient, SpeechOptions
from silero_vad_cpu.audio.input import load_audio
from silero_vad_cpu.audio.vad.segments import speech_segments
from silero_vad_cpu.backend.engine import CONTEXT_SAMPLES, DEFAULT_BLOCK_FRAMES, FRAME_SAMPLES, SAMPLE_RATE, Engine, cpu_session

REVISION = "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01"
REFERENCES = {
    "frame": ("silero_vad.onnx", "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
    "sequence": ("silero_vad_16k_sequence.onnx", "b8918bcf4e9e13870dd43a6eda22ab4faaa0afcb22b9c7cd6bc85900d30cffca"),
}
type Audio = NDArray[np.float32]
type Predictor = Callable[[Audio], Audio]


def reference_session(kind: str, directory: Path | None) -> ort.InferenceSession:
    filename, sha256 = REFERENCES[kind]
    if directory is None:
        url = f"https://raw.githubusercontent.com/snakers4/silero-vad/{REVISION}/src/silero_vad/data/{filename}"
        with urlopen(url, timeout=60) as response:
            model = response.read()
    else:
        model = (directory / filename).read_bytes()
    if hashlib.sha256(model).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    return cpu_session(model)


def frame_blocks(audio: Audio, block_frames: int) -> Iterator[Audio]:
    samples_per_block = block_frames * FRAME_SAMPLES
    for start in range(0, audio.size, samples_per_block):
        samples = audio[max(0, start - CONTEXT_SAMPLES) : start + samples_per_block]
        left = CONTEXT_SAMPLES if start == 0 else 0
        right = (-(samples.size + left - CONTEXT_SAMPLES)) % FRAME_SAMPLES
        padded = np.pad(samples, (left, right))
        yield sliding_window_view(padded, FRAME_SAMPLES + CONTEXT_SAMPLES)[::FRAME_SAMPLES].copy()


class FrameReference:
    def __init__(self, session: ort.InferenceSession, block_frames: int) -> None:
        self._session = session
        self._block_frames = block_frames
        self._rate = np.asarray(SAMPLE_RATE, dtype=np.int64)

    def __call__(self, audio: Audio) -> Audio:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        output = np.empty((audio.size + FRAME_SAMPLES - 1) // FRAME_SAMPLES, dtype=np.float32)
        index = 0
        for block in frame_blocks(audio, self._block_frames):
            for frame in block:
                y, state = self._session.run(None, {"input": frame[None, :], "state": state, "sr": self._rate})
                output[index] = y[0, 0]
                index += 1
        return output


class SequenceReference:
    def __init__(self, session: ort.InferenceSession, block_frames: int) -> None:
        self._session = session
        self._block_frames = block_frames

    def __call__(self, audio: Audio) -> Audio:
        h = c = np.zeros((1, 1, 128), dtype=np.float32)
        output = np.empty((audio.size + FRAME_SAMPLES - 1) // FRAME_SAMPLES, dtype=np.float32)
        for start, block in enumerate(frame_blocks(audio, self._block_frames)):
            index = start * self._block_frames
            output[index : index + len(block)], h, c = self._session.run(None, {"input": block, "h": h, "c": c})
        return output


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def inference(
    paths: list[Path],
    runners: dict[str, Predictor],
    trials: int,
) -> tuple[float, dict[str, Any]]:
    durations = {mode: [0.0] * trials for mode in runners}
    error = {mode: 0.0 for mode in runners if mode != "cpu"}
    differing_files = dict.fromkeys(error, 0)
    options = SpeechOptions()
    samples = 0
    for index, path in enumerate(paths, start=1):
        audio = load_audio(path, None)
        samples += audio.size
        for trial in range(trials):
            values = {}
            order = runners if (index + trial) % 2 else reversed(runners)
            for mode in order:
                start = perf_counter()
                values[mode] = runners[mode](audio)
                durations[mode][trial] += perf_counter() - start
            if trial == 0 and error and audio.size:
                segments = speech_segments(values["cpu"], audio.size, options)
                for mode in error:
                    error[mode] = max(error[mode], float(np.max(np.abs(values[mode] - values["cpu"]))))
                    differing_files[mode] += speech_segments(values[mode], audio.size, options) != segments
        if index % 16 == 0 or index == len(paths):
            print(f"Inference: {index}/{len(paths)} files", flush=True)
    return samples / SAMPLE_RATE, {
        "inference_seconds": {mode: median(values) for mode, values in durations.items()},
        "inference_trials_seconds": durations,
        "max_absolute_probability_error": error,
        "files_with_different_segments": differing_files,
    }


def batch(paths: list[Path], workers: list[int], block_frames: int, trials: int) -> dict[str, list[float]]:
    client = SileroVADClient(block_frames=block_frames)
    results: dict[str, list[float]] = {}
    for count in workers:
        client.audio.vad.create_batch(files=paths[:count], workers=count)
        times = []
        for _ in range(trials):
            start = perf_counter()
            client.audio.vad.create_batch(files=paths, workers=count)
            times.append(perf_counter() - start)
        results[str(count)] = times
        print(f"Batch ({count} workers): {median(times):.3f}s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU VAD on local WAV recordings")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", nargs="+", choices=tuple(REFERENCES), default=[])
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--block-frames", type=int, default=DEFAULT_BLOCK_FRAMES)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--workers", nargs="*", type=int, default=[1, 8])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-only", action="store_true")
    args = parser.parse_args()
    if min(args.trials, args.block_frames, *args.workers) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Trials, block frames, worker counts, and limit must be positive")
    paths = sorted(path for path in args.data.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")[: args.limit]
    if not paths:
        parser.error(f"No WAV files found in {args.data}")
    if args.batch_only and (args.reference or not args.workers):
        parser.error("--batch-only requires worker counts and cannot be combined with --reference")

    report = {
        "cpu": cpu_name(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "block_frames": args.block_frames,
        "files": len(paths),
    }
    if not args.batch_only:
        runners: dict[str, Predictor] = {"cpu": Engine(args.block_frames).probabilities}
        factories = {"frame": FrameReference, "sequence": SequenceReference}
        for mode in dict.fromkeys(args.reference):
            runners[mode] = factories[mode](reference_session(mode, args.reference_dir), args.block_frames)
        warmup = load_audio(paths[0], None)[: SAMPLE_RATE * 3]
        for runner in runners.values():
            runner(warmup)
        seconds, measures = inference(paths, runners, args.trials)
        report.update(audio_seconds=seconds, **measures)
    if args.workers:
        times = batch(paths, args.workers, args.block_frames, args.trials)
        report.update(batch_trials_seconds=times, batch_seconds={mode: median(values) for mode, values in times.items()})

    result = json.dumps(report, indent=2)
    print(result, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
