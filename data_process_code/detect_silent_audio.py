#!/usr/bin/env python3
"""Mark input audio files as silent or non-silent."""

import argparse
import csv
from pathlib import Path

import pandas as pd
from pydub import AudioSegment
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect silent audio files.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--tag-column", default="audio_tag")
    parser.add_argument("--threshold-dbfs", type=float, default=-45.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = pd.read_csv(args.input_csv)
    if args.path_column not in dataframe.columns:
        raise ValueError(f"Missing CSV column: {args.path_column}")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=[args.path_column, args.tag_column]
        )
        writer.writeheader()
        for audio_path in tqdm(dataframe[args.path_column].dropna().astype(str)):
            try:
                audio = AudioSegment.from_file(audio_path)
                writer.writerow(
                    {
                        args.path_column: audio_path,
                        args.tag_column: int(audio.dBFS >= args.threshold_dbfs),
                    }
                )
                output_file.flush()
            except Exception as error:
                tqdm.write(f"Skipped {audio_path}: {type(error).__name__}: {error}")

    print(f"Wrote silence annotations to {output_path}")


if __name__ == "__main__":
    main()
