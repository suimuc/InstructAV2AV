#!/usr/bin/env python3
"""Create object masks for non-speech videos with Grounding DINO and SAM 2."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from grounded_sam_utils import load_models, prefer_cropped_video, segment_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment labeled video objects.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--label-column", default="predicted_object")
    parser.add_argument("--output-suffix", default="_grounded_sam2.json")
    parser.add_argument("--grounding-dino-config", required=True)
    parser.add_argument("--grounding-dino-checkpoint", required=True)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--sam2-checkpoint", required=True)
    parser.add_argument("--frame-interval", type=int, default=50)
    parser.add_argument("--max-frames", type=int, default=700)
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument(
        "--prefer-cropped",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = pd.read_csv(args.input_csv)
    for column in (args.path_column, args.label_column):
        if column not in dataframe.columns:
            raise ValueError(f"Missing CSV column: {column}")
    if args.frame_interval <= 0 or args.max_frames <= 0:
        raise ValueError("--frame-interval and --max-frames must be positive")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    grounding_model, video_predictor = load_models(
        args.grounding_dino_config,
        args.grounding_dino_checkpoint,
        args.sam2_config,
        args.sam2_checkpoint,
        device,
    )
    output_csv = (
        Path(args.output_csv)
        if args.output_csv
        else Path(args.input_csv).with_name(
            f"{Path(args.input_csv).stem}_grounded_sam2.csv"
        )
    )

    statuses = []
    for row in tqdm(dataframe.to_dict(orient="records"), desc="Segmenting objects"):
        original_path = str(row[args.path_column])
        label = row[args.label_column]
        if pd.isna(label) or str(label).strip().lower() == "none":
            statuses.append("no_label")
        else:
            video_path = prefer_cropped_video(original_path, args.prefer_cropped)
            output_path = str(
                Path(original_path).with_name(Path(original_path).stem + args.output_suffix)
            )
            try:
                status = segment_video(
                    video_predictor,
                    grounding_model,
                    video_path,
                    str(label),
                    output_path,
                    device,
                    frame_interval=args.frame_interval,
                    max_frames=args.max_frames,
                    box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    require_single_object=True,
                )
            except Exception as error:
                tqdm.write(
                    f"Failed {original_path}: {type(error).__name__}: {error}"
                )
                status = "error"
            statuses.append(status)
        result = dataframe.iloc[: len(statuses)].copy()
        result["status"] = statuses
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_csv, index=False)

    if not statuses:
        result = dataframe.copy()
        result["status"] = pd.Series(dtype="string")
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_csv, index=False)

    print(f"Wrote processing status to {output_csv}")


if __name__ == "__main__":
    main()
