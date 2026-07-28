#!/usr/bin/env python3
"""Batch-transcribe audio through the ElevenLabs speech-to-text API."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm


API_URL = "https://api.elevenlabs.io/v1/speech-to-text"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe CSV audio with ElevenLabs.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--model-id", default="scribe_v1")
    parser.add_argument("--api-key", help="Defaults to ELEVENLABS_API_KEY.")
    parser.add_argument("--audio-suffix", default=".wav")
    parser.add_argument("--output-suffix", default="_elevenlabs.json")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = args.api_key or os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise ValueError("Provide --api-key or set ELEVENLABS_API_KEY")

    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")

    headers = {"xi-api-key": api_key}
    failures = 0
    for media_value in tqdm(dataframe[args.path_column].dropna().astype(str)):
        media_path = Path(media_value)
        audio_path = media_path.with_name(media_path.stem + args.audio_suffix)
        output_path = audio_path.with_name(audio_path.stem + args.output_suffix)
        if not audio_path.is_file() or (output_path.exists() and not args.overwrite):
            continue

        try:
            with audio_path.open("rb") as audio_file:
                files = {
                    "file": (audio_path.name, audio_file, "audio/wav"),
                    "model_id": (None, args.model_id),
                    "diarize": (None, "true"),
                    "additional_formats": (None, "[]"),
                }
                response = requests.post(
                    API_URL, headers=headers, files=files, timeout=args.timeout
                )
            if response.status_code == 402:
                raise RuntimeError("ElevenLabs account has insufficient credits")
            response.raise_for_status()
            with output_path.open("w", encoding="utf-8") as output_file:
                json.dump(response.json(), output_file, ensure_ascii=False, indent=2)
        except Exception as error:
            failures += 1
            tqdm.write(f"Failed {audio_path}: {type(error).__name__}: {error}")
            if isinstance(error, RuntimeError):
                break

    print(f"Transcription complete; failed files: {failures}")


if __name__ == "__main__":
    main()
