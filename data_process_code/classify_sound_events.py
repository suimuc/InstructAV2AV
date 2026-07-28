#!/usr/bin/env python3
"""Label dominant sound events and speech presence with Qwen3-Omni."""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import torch


LABEL_COLUMN = "semantic_sound_event_label"
SPEECH_COLUMN = "is_speech"
AUDIO_EXTENSIONS = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav"}
VIDEO_EXTENSIONS = {".avi", ".flv", ".mkv", ".mov", ".mp4", ".mpeg", ".webm"}
SYSTEM_PROMPT = """You are an expert audio and audiovisual event classifier.
Base the sound-event label and speech decision on what is audible. Video frames may only be used
as supporting context."""
USER_PROMPT = """Return exactly one JSON object with these fields:

1. "semantic_sound_event_label": a short, specific, lower-case English label for the single
   dominant audible sound event, such as "dog barking", "glass breaking", or "human speech".
2. "is_speech": 1 if audible human spoken language is present; otherwise 0. Singing, humming,
   laughter, crying, and other non-linguistic vocalizations alone are not speech.

Do not add markdown, explanations, or other fields.
Required format: {"semantic_sound_event_label": "dog barking", "is_speech": 0}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify sound events with Qwen3-Omni.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv")
    parser.add_argument(
        "--model-path",
        default="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        help="Local model directory or Hugging Face model identifier.",
    )
    parser.add_argument("--audio-column")
    parser.add_argument("--video-column")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def clean_cell(value: Any) -> str | None:
    if pd.isna(value):
        return None
    value = str(value).strip()
    return value or None


def resolve_path(value: str | None, base_directory: Path) -> str | None:
    if value is None or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_directory / path
    return str(path.resolve())


def infer_media_type(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(f"Cannot infer media type from extension {suffix!r}: {path}")


def media_paths(
    row: pd.Series, args: argparse.Namespace, base_directory: Path
) -> tuple[str | None, str | None]:
    audio_path = resolve_path(
        clean_cell(row[args.audio_column]) if args.audio_column else None,
        base_directory,
    )
    video_path = resolve_path(
        clean_cell(row[args.video_column]) if args.video_column else None,
        base_directory,
    )
    if args.path_column:
        generic_path = resolve_path(clean_cell(row[args.path_column]), base_directory)
        if generic_path:
            if infer_media_type(generic_path) == "audio":
                audio_path = audio_path or generic_path
            else:
                video_path = video_path or generic_path

    if audio_path is None and video_path is None:
        raise ValueError("No audio or video path is present in this row")
    for path in (audio_path, video_path):
        if path and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", path):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
    return audio_path, video_path


def build_conversation(
    audio_path: str | None, video_path: str | None
) -> tuple[list[dict[str, Any]], bool]:
    content = []
    if video_path:
        content.append({"type": "video", "video": video_path})
    if audio_path:
        content.append({"type": "audio", "audio": audio_path})
    content.append({"type": "text", "text": USER_PROMPT})
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
    return conversation, video_path is not None and audio_path is None


def parse_response(response: str) -> tuple[str, int]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip())
    match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model response: {response!r}")
    result = json.loads(match.group(0))
    label = str(result.get(LABEL_COLUMN, "")).strip().lower()
    if not label:
        raise ValueError(f"Missing {LABEL_COLUMN} in model response")
    value = result.get(SPEECH_COLUMN)
    if isinstance(value, str):
        mapping = {"0": 0, "1": 1, "false": 0, "true": 1, "no": 0, "yes": 1}
        value = mapping.get(value.strip().lower(), value)
    is_speech = int(value)
    if is_speech not in (0, 1):
        raise ValueError(f"Invalid {SPEECH_COLUMN}: {value!r}")
    return label, is_speech


@torch.inference_mode()
def classify(
    model,
    processor,
    process_mm_info,
    audio_path: str | None,
    video_path: str | None,
    max_new_tokens: int,
) -> tuple[str, int]:
    conversation, use_audio_in_video = build_conversation(audio_path, video_path)
    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    audios, images, videos = process_mm_info(
        conversation, use_audio_in_video=use_audio_in_video
    )
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )
    inputs = inputs.to(model.device).to(model.dtype)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_audio=False,
        thinker_return_dict_in_generate=True,
        use_audio_in_video=use_audio_in_video,
    )
    text_output = output[0] if isinstance(output, tuple) else output
    sequences = text_output.sequences if hasattr(text_output, "sequences") else text_output
    completion = sequences[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(
        completion,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    return parse_response(response)


def save_csv(dataframe: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    dataframe.to_csv(temporary_path, index=False)
    os.replace(temporary_path, output_path)


def main() -> None:
    args = parse_args()
    if args.start_index < 0 or args.save_every <= 0:
        raise ValueError("--start-index must be non-negative and --save-every positive")

    input_path = Path(args.input_csv).expanduser().resolve()
    output_path = (
        Path(args.output_csv).expanduser().resolve()
        if args.output_csv
        else input_path.with_name(f"{input_path.stem}_sound_events.csv")
    )
    dataframe = (
        pd.read_csv(output_path)
        if args.resume and output_path.exists()
        else pd.read_csv(input_path)
    )
    for column in (args.audio_column, args.video_column):
        if column and column not in dataframe.columns:
            raise ValueError(f"Missing CSV column: {column}")
    if args.path_column and args.path_column not in dataframe.columns:
        if args.path_column == "path" and (args.audio_column or args.video_column):
            args.path_column = None
        else:
            raise ValueError(f"Missing CSV column: {args.path_column}")
    if not any((args.audio_column, args.video_column, args.path_column)):
        raise ValueError("Specify at least one audio, video, or generic path column")
    if LABEL_COLUMN not in dataframe.columns:
        dataframe[LABEL_COLUMN] = pd.Series(pd.NA, index=dataframe.index, dtype="string")
    if SPEECH_COLUMN not in dataframe.columns:
        dataframe[SPEECH_COLUMN] = pd.Series(pd.NA, index=dataframe.index, dtype="Int64")

    indices = list(dataframe.index[dataframe.index >= args.start_index])
    if args.resume:
        indices = [
            index
            for index in indices
            if pd.isna(dataframe.at[index, LABEL_COLUMN])
            or pd.isna(dataframe.at[index, SPEECH_COLUMN])
        ]
    if args.max_rows is not None:
        indices = indices[: args.max_rows]
    if not indices:
        save_csv(dataframe, output_path)
        return

    try:
        from qwen_omni_utils import process_mm_info
        from transformers import (
            Qwen3OmniMoeForConditionalGeneration,
            Qwen3OmniMoeProcessor,
        )
    except ImportError as error:
        raise ImportError(
            "Qwen3-Omni requires qwen-omni-utils and a compatible transformers build"
        ) from error

    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(args.model_path)

    failures = 0
    for attempted, index in enumerate(indices, start=1):
        try:
            audio_path, video_path = media_paths(
                dataframe.loc[index], args, input_path.parent
            )
            label, is_speech = classify(
                model,
                processor,
                process_mm_info,
                audio_path,
                video_path,
                args.max_new_tokens,
            )
            dataframe.at[index, LABEL_COLUMN] = label
            dataframe.at[index, SPEECH_COLUMN] = is_speech
        except Exception as error:
            failures += 1
            print(f"Row {index} failed: {type(error).__name__}: {error}")
        if attempted % args.save_every == 0:
            save_csv(dataframe, output_path)

    save_csv(dataframe, output_path)
    print(f"Wrote labels to {output_path}; failed rows: {failures}")


if __name__ == "__main__":
    main()
