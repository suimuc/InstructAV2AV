import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .artifacts import ItemArtifacts


PROJECT_ROOT = Path(__file__).resolve().parent
WEIGHTS_ROOT = PROJECT_ROOT / "weights"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate edited audio, mix it with SAM-Audio residuals, and render edited videos."
    )
    parser.add_argument("--csv", required=True, help="Same task CSV used by separate_audio.py")
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--output-log", default=None)
    parser.add_argument("--diffusion-checkpoint", default=str(WEIGHTS_ROOT / "mask_guided_wan_dit.safetensors"))
    parser.add_argument("--text-encoder-checkpoint", default=str(WEIGHTS_ROOT / "models_t5_umt5-xxl-enc-bf16.pth"))
    parser.add_argument("--vae-checkpoint", default=str(WEIGHTS_ROOT / "Wan2.2_VAE.pth"))
    parser.add_argument("--tokenizer-path", default=str(WEIGHTS_ROOT / "google" / "umt5-xxl"))
    parser.add_argument("--wav2vec-path", default=str(WEIGHTS_ROOT / "wav2vec2-large-xlsr-53-english"))
    parser.add_argument(
        "--wav2vec-checkpoint",
        default=str(WEIGHTS_ROOT / "wav2vec2-large-xlsr-53-english" / "model.safetensors"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--subdir-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--vision-model", default="qwen3-vl-plus")
    parser.add_argument("--text-model", default="qwen-max")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    import librosa

    from .audio_generation import (
        build_multimodal_client,
        generate_edit_plan,
        generate_sound_prompt,
        mix_generated_audio,
        require_environment,
        synthesize_sound_effect,
    )
    from .media import prepare_clip
    from .video_editing import EditingModelPaths, EditingModels

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Task CSV not found: {csv_path}")
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_log = Path(args.output_log).expanduser().resolve() if args.output_log else output_root / "editing_results.csv"

    tasks = pd.read_csv(csv_path).fillna("")
    missing_columns = {"path", "caption", "good_interval", "item_index"} - set(tasks.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    require_environment("ELEVEN_API_KEY")
    client = build_multimodal_client(args.base_url)
    model_paths = EditingModelPaths.from_values(
        args.diffusion_checkpoint,
        args.text_encoder_checkpoint,
        args.vae_checkpoint,
        args.tokenizer_path,
        args.wav2vec_path,
        args.wav2vec_checkpoint,
    )
    models = EditingModels(model_paths, device=args.device)

    results = []
    for row_number, row in tasks.iterrows():
        record = row.to_dict()
        record.update(
            status="Failed",
            error_message="",
            editing_prompt="",
            edit_type="",
            edit_object="",
            audio_prompt="",
            output_path="",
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
            artifacts.require_separation_outputs()
            if args.skip_existing and artifacts.edited_video.is_file():
                record["status"] = "Skipped"
                record["output_path"] = str(artifacts.edited_video)
            else:
                clip = prepare_clip(row["path"], row["good_interval"])
                plan = generate_edit_plan(
                    client,
                    artifacts.ground_truth_video,
                    artifacts.mask_video,
                    str(row["caption"]),
                    model=args.vision_model,
                )
                sound_prompt = generate_sound_prompt(
                    client,
                    plan["edit_caption"],
                    plan["new_object"],
                    plan["change_type"],
                    model=args.text_model,
                )
                original_audio, original_sample_rate = librosa.load(
                    str(artifacts.original_audio),
                    sr=None,
                )
                duration = librosa.get_duration(y=original_audio, sr=original_sample_rate)
                synthesize_sound_effect(sound_prompt, duration, artifacts.generated_audio)
                mix_generated_audio(
                    artifacts.separated_audio,
                    artifacts.generated_audio,
                    artifacts.edited_audio,
                )
                models.edit(
                    clip,
                    artifacts.edited_audio,
                    plan["edit_caption"],
                    artifacts.edited_video,
                    seed=args.seed,
                )
                record.update(
                    status="Success",
                    editing_prompt=plan["edit_caption"],
                    edit_type=plan["change_type"],
                    edit_object=plan["new_object"],
                    audio_prompt=sound_prompt,
                    output_path=str(artifacts.edited_video),
                )
        except Exception as error:
            record["error_message"] = str(error)
            print(f"[row {row_number}] editing failed: {error}")
        results.append(record)
        pd.DataFrame(results).to_csv(output_log, index=False)

    print(f"Editing finished. Results: {output_log}")


if __name__ == "__main__":
    main()
