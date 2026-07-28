import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .artifacts import ItemArtifacts


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare masked clips and separate target/residual audio with SAM-Audio."
    )
    parser.add_argument("--csv", required=True, help="CSV with path, good_interval and item_index columns")
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--output-log", default=None)
    parser.add_argument("--sam-audio-model", default=str(PROJECT_ROOT / "weights" / "sam-audio-large"))
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available")
    parser.add_argument("--subdir-limit", type=int, default=1000)
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    from .audio_separation import SAMAudioSeparator
    from .media import (
        extract_audio_segment,
        prepare_clip,
        save_mask_video,
        save_tensor_video_with_audio,
    )

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Task CSV not found: {csv_path}")
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_log = Path(args.output_log).expanduser().resolve() if args.output_log else output_root / "separation_results.csv"

    tasks = pd.read_csv(csv_path).fillna("")
    missing_columns = {"path", "good_interval", "item_index"} - set(tasks.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    separator = SAMAudioSeparator(args.sam_audio_model, device=args.device)
    results = []
    for row_number, row in tasks.iterrows():
        record = row.to_dict()
        record.update(
            status="Failed",
            error_message="",
            separation_path="",
            target_path="",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        try:
            item_index = int(row["item_index"])
            artifacts = ItemArtifacts.build(
                output_root,
                row["path"],
                item_index,
                subdir_limit=args.subdir_limit,
            )
            artifacts.create_workdir()
            if args.skip_existing and artifacts.separated_audio.is_file() and artifacts.target_audio.is_file():
                record["status"] = "Skipped"
            else:
                clip = prepare_clip(row["path"], row["good_interval"])
                save_mask_video(clip.masks, artifacts.mask_video, clip.fps)
                extract_audio_segment(clip, artifacts.original_audio)
                save_tensor_video_with_audio(
                    clip.normalized_video_tensor,
                    artifacts.original_audio,
                    artifacts.ground_truth_video,
                    clip.fps,
                )
                separator.separate(
                    artifacts.ground_truth_video,
                    clip.masked_video_for_separation,
                    artifacts.target_audio,
                    artifacts.separated_audio,
                )
                record["status"] = "Success"
            record["separation_path"] = str(artifacts.separated_audio)
            record["target_path"] = str(artifacts.target_audio)
            record["mask_path"] = str(artifacts.mask_video)
            record["ground_truth_video"] = str(artifacts.ground_truth_video)
        except Exception as error:
            record["error_message"] = str(error)
            print(f"[row {row_number}] separation failed: {error}")
        results.append(record)
        pd.DataFrame(results).to_csv(output_log, index=False)

    print(f"Separation finished. Results: {output_log}")


if __name__ == "__main__":
    main()
