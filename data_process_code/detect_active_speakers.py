#!/usr/bin/env python3
"""Run the Fast-ASD TalkNet pipeline and save per-frame speaker boxes."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect active speakers with TalkNet.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--output-suffix", default="_fast_asd.json")
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--end-time", type=float, default=-1.0)
    parser.add_argument("--in-memory-threshold", type=int, default=0)
    parser.add_argument(
        "--prefer-cropped",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def cropped_version(path: Path) -> Path:
    return path.with_name(path.stem + "_cropped.mp4")


def output_path_for(path: Path, suffix: str) -> Path:
    return path.with_name(path.stem + suffix)


def main() -> None:
    args = parse_args()
    try:
        from demoTalkNet import setup
        from demoTalkNet_mys import main as run_talknet
    except ImportError as error:
        raise ImportError(
            "Run this script with the Fast-ASD talknet directory on PYTHONPATH"
        ) from error

    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")

    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    model, detector = setup()

    failures = 0
    for original_value in tqdm(dataframe[args.path_column].dropna().astype(str)):
        original_path = Path(original_value).expanduser().resolve()
        video_path = original_path
        candidate = cropped_version(original_path)
        if args.prefer_cropped and candidate.is_file():
            video_path = candidate
        output_path = output_path_for(original_path, args.output_suffix)

        try:
            result, _num_frames, _fps = run_talknet(
                model,
                detector,
                str(video_path),
                start_seconds=args.start_time,
                end_seconds=args.end_time,
                return_visualization=False,
                face_boxes="",
                in_memory_threshold=args.in_memory_threshold,
                save_path=str(work_dir),
                pyaviPath=str(work_dir / "pyavi"),
                pyframesPath=str(work_dir / "pyframes"),
                pyworkPath=str(work_dir / "pywork"),
                pycropPath=str(work_dir / "pycrop"),
                audioFilePath=str(work_dir / "pyavi" / "audio.wav"),
            )
            by_frame = {
                str(item["frame_number"]): list(item.get("faces", []))
                for item in result
            }
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as output_file:
                json.dump(by_frame, output_file, ensure_ascii=False, indent=2)
        except Exception as error:
            failures += 1
            tqdm.write(
                f"Failed {original_path}: {type(error).__name__}: {error}"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Active-speaker detection complete; failed videos: {failures}")


if __name__ == "__main__":
    main()
