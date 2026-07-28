#!/usr/bin/env python3
"""Detect scene boundaries for videos listed in a CSV file."""

import argparse
import csv
import multiprocessing as mp
from pathlib import Path
from typing import Iterable

import pandas as pd
from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector
from tqdm import tqdm


OUTPUT_COLUMNS = [
    "path",
    "start_time",
    "end_time",
    "duration",
    "start_frame",
    "end_frame",
    "fps",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect scene intervals for videos listed in a CSV file."
    )
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--threshold", type=float, nargs="+", default=[27.0])
    parser.add_argument("--frame-skip", type=int, nargs="+", default=[4])
    parser.add_argument("--min-seconds", type=float, default=3.0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument(
        "--workers", type=int, default=max(1, (mp.cpu_count() or 2) // 2)
    )
    return parser.parse_args()


def detect_scenes(
    video_path: str,
    thresholds: Iterable[float],
    frame_skips: Iterable[int],
    min_seconds: float,
) -> list[dict[str, object]]:
    frame_timecodes = {}
    fps = 0.0

    for threshold, frame_skip in zip(thresholds, frame_skips):
        video = open_video(video_path, backend="pyav")
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=threshold, min_scene_len=10))
        manager.detect_scenes(video, frame_skip=frame_skip, show_progress=False)
        scene_list = manager.get_scene_list(start_in_scene=True)
        for start, end in scene_list:
            frame_timecodes[start.get_frames()] = start
            frame_timecodes[end.get_frames()] = end
            fps = float(start.get_framerate())

    points = sorted(frame_timecodes)
    rows = []
    for start_frame, end_frame in zip(points, points[1:]):
        start = frame_timecodes[start_frame]
        end = frame_timecodes[end_frame]
        start_time = float(start.get_seconds())
        end_time = float(end.get_seconds())
        if end_time - start_time < min_seconds:
            continue
        rows.append(
            {
                "path": video_path,
                "start_time": start_time,
                "end_time": end_time,
                "duration": end_time - start_time,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "fps": fps,
            }
        )
    return rows


def process_video(task: tuple) -> tuple[str, list[dict[str, object]], str | None]:
    video_path, thresholds, frame_skips, min_seconds = task
    if not Path(video_path).is_file():
        return video_path, [], "file not found"
    try:
        return (
            video_path,
            detect_scenes(video_path, thresholds, frame_skips, min_seconds),
            None,
        )
    except Exception as error:  # Continue processing the remaining dataset.
        return video_path, [], f"{type(error).__name__}: {error}"


def main() -> None:
    args = parse_args()
    if len(args.threshold) != len(args.frame_skip):
        raise ValueError("--threshold and --frame-skip must have equal lengths")
    if args.start_index < 0 or args.workers < 1:
        raise ValueError("--start-index must be non-negative and --workers must be positive")

    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")

    end_index = len(dataframe) if args.end_index is None else args.end_index
    paths = dataframe[args.path_column].iloc[args.start_index:end_index].astype(str)
    tasks = [
        (path, args.threshold, args.frame_skip, args.min_seconds) for path in paths
    ]

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        with mp.Pool(args.workers) as pool:
            for path, rows, error in tqdm(
                pool.imap_unordered(process_video, tasks), total=len(tasks)
            ):
                if error:
                    failures += 1
                    tqdm.write(f"Skipped {path}: {error}")
                    continue
                writer.writerows(rows)
                output_file.flush()

    print(f"Wrote scene metadata to {output_path}; failed videos: {failures}")


if __name__ == "__main__":
    main()
