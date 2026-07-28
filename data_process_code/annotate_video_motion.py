#!/usr/bin/env python3
"""Estimate average video motion with CoTracker 3."""

import argparse
import multiprocessing as mp
import os
import tempfile
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Annotate average point-track displacement with CoTracker 3."
    )
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--checkpoint")
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--grid-query-frame", type=int, default=0)
    parser.add_argument("--backward-tracking", action="store_true")
    parser.add_argument(
        "--gpus", default="0", help="Comma-separated physical GPU identifiers."
    )
    return parser.parse_args()


def process_partition(
    gpu_id: str,
    video_paths: list[str],
    part_path: str,
    checkpoint: str | None,
    grid_size: int,
    grid_query_frame: int,
    backward_tracking: bool,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

    from cotracker.predictor import CoTrackerPredictor
    from cotracker.utils.visualizer import read_video_from_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint:
        model = CoTrackerPredictor(checkpoint=checkpoint)
    else:
        model = torch.hub.load(
            "facebookresearch/co-tracker", "cotracker3_offline", trust_repo=True
        )
    model = model.to(device).eval()

    rows = []
    for video_path in tqdm(video_paths, desc=f"GPU {gpu_id}", position=0):
        try:
            frames = read_video_from_path(video_path)
            video = (
                torch.from_numpy(frames)
                .permute(0, 3, 1, 2)[None]
                .float()
                .to(device)
            )
            with torch.inference_mode():
                tracks, _visibility = model(
                    video,
                    grid_size=grid_size,
                    grid_query_frame=grid_query_frame,
                    backward_tracking=backward_tracking,
                )
                motion = torch.abs(tracks[:, 1:] - tracks[:, :-1]).mean().item()
            rows.append({"path": video_path, "ave_motion": motion})
            del video, tracks, _visibility
        except Exception as error:
            tqdm.write(f"Failed {video_path}: {type(error).__name__}: {error}")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pd.DataFrame(rows, columns=["path", "ave_motion"]).to_csv(part_path, index=False)


def main() -> None:
    args = parse_args()
    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")

    gpu_ids = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU identifier")
    paths = dataframe[args.path_column].dropna().astype(str).tolist()
    partitions = [paths[index::len(gpu_ids)] for index in range(len(gpu_ids))]

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="cotracker_parts_", dir=output_path.parent
    ) as temporary_directory:
        processes = []
        part_paths = []
        for worker_index, (gpu_id, partition) in enumerate(zip(gpu_ids, partitions)):
            part_path = str(Path(temporary_directory) / f"part_{worker_index}.csv")
            part_paths.append(part_path)
            process = mp.Process(
                target=process_partition,
                args=(
                    gpu_id,
                    partition,
                    part_path,
                    args.checkpoint,
                    args.grid_size,
                    args.grid_query_frame,
                    args.backward_tracking,
                ),
            )
            process.start()
            processes.append(process)

        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"CoTracker worker exited with code {process.exitcode}")

        parts = [pd.read_csv(path) for path in part_paths]
        result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        result.to_csv(output_path, index=False)

    print(f"Wrote motion annotations to {output_path}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
