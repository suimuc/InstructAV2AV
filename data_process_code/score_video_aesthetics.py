#!/usr/bin/env python3
"""Compute video-level aesthetic scores from sampled frames."""

import argparse
import csv
from pathlib import Path
from typing import Iterator

import clip
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from tqdm import tqdm


ImageFile.LOAD_TRUNCATED_IMAGES = True


class AestheticMLP(nn.Module):
    """MLP architecture used by improved-aesthetic-predictor checkpoints."""

    def __init__(self, input_size: int = 768) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def iter_sampled_frames(video_path: str, step_seconds: float) -> Iterator[Image.Image]:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return
    timestamp = 0.0
    while True:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        success, frame = capture.read()
        if not success:
            break
        yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        timestamp += step_seconds
    capture.release()


def score_video(
    video_path: str,
    clip_model,
    preprocess,
    predictor: nn.Module,
    device: torch.device,
    step_seconds: float,
    batch_size: int,
) -> float | None:
    batch = []
    scores: list[float] = []

    def flush() -> None:
        if not batch:
            return
        images = torch.stack(batch).to(device, non_blocking=True)
        batch.clear()
        with torch.inference_mode():
            features = F.normalize(clip_model.encode_image(images).float(), dim=-1)
            scores.extend(predictor(features).squeeze(-1).cpu().tolist())

    for image in iter_sampled_frames(video_path, step_seconds):
        batch.append(preprocess(image))
        if len(batch) >= batch_size:
            flush()
    flush()
    return float(np.mean(scores)) if scores else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score video aesthetics from a CSV.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--mlp-checkpoint", required=True)
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--score-column", default="aesthetic_score")
    parser.add_argument("--sample-step", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--clip-model", default="ViT-L/14")
    parser.add_argument("--embedding-dim", type=int, default=768)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sample_step <= 0 or args.batch_size <= 0:
        raise ValueError("--sample-step and --batch-size must be positive")

    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = AestheticMLP(args.embedding_dim)
    state_dict = torch.load(args.mlp_checkpoint, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    state_dict = {
        key.removeprefix("model.").removeprefix("module."): value
        for key, value in state_dict.items()
    }
    predictor.load_state_dict(state_dict)
    predictor.to(device).eval()
    clip_model, preprocess = clip.load(args.clip_model, device=device)
    clip_model.eval()

    fieldnames = list(dataframe.columns)
    if args.score_column not in fieldnames:
        fieldnames.append(args.score_column)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in tqdm(dataframe.to_dict(orient="records"), desc="Scoring videos"):
            video_path = str(row[args.path_column])
            if not Path(video_path).is_file():
                continue
            try:
                score = score_video(
                    video_path,
                    clip_model,
                    preprocess,
                    predictor,
                    device,
                    args.sample_step,
                    args.batch_size,
                )
            except Exception as error:
                tqdm.write(f"Failed {video_path}: {type(error).__name__}: {error}")
                continue
            if score is not None:
                row[args.score_column] = score
                writer.writerow(row)
                output_file.flush()

    print(f"Wrote aesthetic scores to {output_path}")


if __name__ == "__main__":
    main()
