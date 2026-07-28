#!/usr/bin/env python3
# Adapted from Meta's AudioBox Aesthetics inference pipeline (CC BY 4.0).
"""Annotate audio quality with the AudioBox Aesthetics model."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm

from audiobox_aesthetics.model.aes_wavlm import (
    Normalize,
    WavlmAudioEncoderMultiOutput,
)
from audiobox_aesthetics.utils import load_model


AXES = ("CE", "CU", "PC", "PQ")


def load_audio(item: dict[str, Any], path_column: str) -> tuple[torch.Tensor, int]:
    path = item[path_column]
    if "start_time" in item and "end_time" in item:
        sample_rate = torchaudio.info(path).sample_rate
        start = int(float(item["start_time"]) * sample_rate)
        length = int((float(item["end_time"]) - float(item["start_time"])) * sample_rate)
        waveform, sample_rate = torchaudio.load(
            path, frame_offset=start, num_frames=length
        )
    else:
        waveform, sample_rate = torchaudio.load(path)
    return waveform.mean(dim=0, keepdim=True), sample_rate


def make_windows(
    waveforms: list[torch.Tensor], sample_rate: int, window_seconds: int = 10
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    windows = []
    masks = []
    weights = []
    batch_ids = []
    window_length = window_seconds * sample_rate
    for batch_id, waveform in enumerate(waveforms):
        for offset in range(0, waveform.shape[-1], window_length):
            window = waveform[..., offset : offset + window_length]
            valid_length = window.shape[-1]
            if valid_length < window_length:
                window = F.pad(window, (0, window_length - valid_length))
            mask = torch.zeros_like(window, dtype=torch.bool)
            mask[..., :valid_length] = True
            windows.append(window)
            masks.append(mask)
            weights.append(valid_length / window_length)
            batch_ids.append(batch_id)
    return (
        torch.stack(windows),
        torch.stack(masks),
        torch.tensor(weights),
        torch.tensor(batch_ids),
    )


@dataclass
class AudioQualityPredictor:
    checkpoint: str | None
    path_column: str = "path"
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_file = load_model(self.checkpoint)
        checkpoint = torch.load(checkpoint_file, map_location=self.device)
        state_dict = {
            re.sub(r"^model\.", "", key): value
            for key, value in checkpoint["state_dict"].items()
        }
        config_keys = (
            "proj_num_layer",
            "proj_ln",
            "proj_act_fn",
            "proj_dropout",
            "nth_layer",
            "use_weighted_layer_sum",
            "precision",
            "normalize_embed",
            "output_dim",
        )
        self.model = WavlmAudioEncoderMultiOutput(
            **{key: checkpoint["model_cfg"][key] for key in config_keys}
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()
        self.transforms = {
            axis: Normalize(
                mean=checkpoint["target_transform"][axis]["mean"],
                std=checkpoint["target_transform"][axis]["std"],
            )
            for axis in AXES
        }

    def predict(self, items: list[dict[str, Any]]) -> list[dict[str, float]]:
        waveforms = []
        for item in items:
            waveform, original_rate = load_audio(item, self.path_column)
            waveforms.append(
                torchaudio.functional.resample(
                    waveform, original_rate, self.sample_rate
                )
            )
        windows, masks, weights, batch_ids = make_windows(
            waveforms, self.sample_rate
        )
        windows = windows.to(self.device)
        masks = masks.to(self.device)
        weights = weights.to(self.device)
        batch_ids = batch_ids.to(self.device)

        with torch.inference_mode():
            predictions = self.model({"wav": windows, "mask": masks})
        results = {axis: [] for axis in AXES}
        for axis in AXES:
            values = self.transforms[axis].inverse(predictions[axis])
            for batch_id in range(len(items)):
                selection = batch_ids == batch_id
                selected_weights = weights[selection]
                score = (
                    (values[selection] * selected_weights).sum()
                    / selected_weights.sum()
                )
                results[axis].append(float(score.item()))
        return [dict(zip(AXES, values)) for values in zip(*(results[a] for a in AXES))]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score audio quality from a CSV.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--path-column", default="path")
    parser.add_argument(
        "--audio-suffix",
        default=".wav",
        help="Replace each input media extension with this suffix before scoring.",
    )
    parser.add_argument("--batch-size", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    records = dataframe.to_dict(orient="records")
    valid_records = []
    for record in records:
        source = Path(str(record[args.path_column]))
        audio_path = source.with_name(source.stem + args.audio_suffix)
        record = dict(record)
        record[args.path_column] = str(audio_path)
        if audio_path.is_file():
            valid_records.append(record)

    predictor = AudioQualityPredictor(args.checkpoint, args.path_column)
    output_rows = []
    for start in tqdm(range(0, len(valid_records), args.batch_size)):
        batch = valid_records[start : start + args.batch_size]
        try:
            scores = predictor.predict(batch)
            for item, score in zip(batch, scores):
                output_rows.append({args.path_column: item[args.path_column], **score})
        except Exception as error:
            tqdm.write(f"Skipped batch at {start}: {type(error).__name__}: {error}")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows, columns=[args.path_column, *AXES]).to_csv(
        output_path, index=False
    )
    print(f"Wrote audio-quality scores to {output_path}")


if __name__ == "__main__":
    main()
