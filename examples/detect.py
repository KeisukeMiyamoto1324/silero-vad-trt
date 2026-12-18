import argparse
from pathlib import Path

from silero_vad_trt import SileroVADClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Print speech intervals for each audio file")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with SileroVADClient() as client:
        results = client.audio.vad.create_batch(files=args.files, workers=args.workers)
    for file, result in zip(args.files, results, strict=True):
        print(file)
        for segment in result.segments:
            print(f"  {segment.start:.3f}  {segment.end:.3f}")


if __name__ == "__main__":
    main()
