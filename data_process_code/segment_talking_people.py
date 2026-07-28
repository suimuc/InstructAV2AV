#!/usr/bin/env python3
"""Create talking-person masks using Fast-ASD boxes, Grounding DINO, and SAM 2."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from grounded_sam_utils import load_models, prefer_cropped_video, segment_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment active speakers in videos.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--asd-suffix", default="_fast_asd.json")
    parser.add_argument("--output-suffix", default="_talking_person_mask.json")
    parser.add_argument("--grounding-dino-config", required=True)
    parser.add_argument("--grounding-dino-checkpoint", required=True)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--sam2-checkpoint", required=True)
    parser.add_argument("--frame-interval", type=int, default=50)
    parser.add_argument("--max-frames", type=int, default=700)
    parser.add_argument("--speaker-score-threshold", type=float, default=0.2)
    parser.add_argument("--overlap-threshold", type=float, default=0.7)
    parser.add_argument("--minimum-matches", type=int, default=3)
    parser.add_argument("--lookahead-frames", type=int, default=30)
    parser.add_argument(
        "--prefer-cropped",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def make_speaker_filter(
    annotations: dict,
    score_threshold: float,
    overlap_threshold: float,
    minimum_matches: int,
    lookahead_frames: int,
):
    def filter_boxes(
        boxes: np.ndarray,
        confidences: list[float],
        annotation_frame: int,
        end_frame: int,
    ) -> tuple[np.ndarray, list[float]]:
        selected_boxes = []
        selected_confidences = []
        search_end = min(end_frame, annotation_frame + lookahead_frames)
        for box, confidence in zip(boxes, confidences):
            x1, y1, x2, y2 = box
            matches = 0
            for frame_index in range(annotation_frame, search_end):
                for speaker_box in annotations.get(str(frame_index), []):
                    if float(speaker_box.get("raw_score", 0.0)) < score_threshold:
                        continue
                    sx1 = float(speaker_box["x1"])
                    sy1 = float(speaker_box["y1"])
                    sx2 = float(speaker_box["x2"])
                    sy2 = float(speaker_box["y2"])
                    intersection_width = min(x2, sx2) - max(x1, sx1)
                    intersection_height = min(y2, sy2) - max(y1, sy1)
                    speaker_area = max(0.0, sx2 - sx1) * max(0.0, sy2 - sy1)
                    if intersection_width <= 0 or intersection_height <= 0 or speaker_area == 0:
                        continue
                    overlap = intersection_width * intersection_height / speaker_area
                    if overlap > overlap_threshold:
                        matches += 1
            if matches >= minimum_matches:
                selected_boxes.append(box)
                selected_confidences.append(confidence)
        if not selected_boxes:
            return np.empty((0, 4), dtype=np.float32), []
        return np.asarray(selected_boxes), selected_confidences

    return filter_boxes


def main() -> None:
    args = parse_args()
    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")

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
        else Path(args.input_csv).with_name(f"{Path(args.input_csv).stem}_talking_masks.csv")
    )

    statuses = []
    for row in tqdm(dataframe.to_dict(orient="records"), desc="Segmenting speakers"):
        original_path = str(row[args.path_column])
        source = Path(original_path)
        asd_path = source.with_name(source.stem + args.asd_suffix)
        if not asd_path.is_file():
            statuses.append("no_fast_asd")
        else:
            try:
                with asd_path.open("r", encoding="utf-8") as input_file:
                    annotations = json.load(input_file)
                box_filter = make_speaker_filter(
                    annotations,
                    args.speaker_score_threshold,
                    args.overlap_threshold,
                    args.minimum_matches,
                    args.lookahead_frames,
                )
                video_path = prefer_cropped_video(original_path, args.prefer_cropped)
                output_path = source.with_name(source.stem + args.output_suffix)
                status = segment_video(
                    video_predictor,
                    grounding_model,
                    video_path,
                    "person",
                    str(output_path),
                    device,
                    frame_interval=args.frame_interval,
                    max_frames=args.max_frames,
                    require_single_object=False,
                    box_filter=box_filter,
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
