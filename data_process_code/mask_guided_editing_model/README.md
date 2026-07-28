# Mask-Guided Audio-Video Editing

This directory provides a complete inference pipeline for mask-guided audio-video editing. The system first separates the sound associated with the masked target in a video, then generates a new sound effect that matches a new object or action, and finally produces the edited video with a mask-guided model trained on Wan2.2-TI2V-5B.

The custom video-editing weights are available at:

- [suimu/mask_guided_editing_model](https://huggingface.co/suimu/mask_guided_editing_model)

The Wan base components are provided by:

- [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)

## Pipeline

```text
input video + object masks
            │
            ▼
  Stage 1: SAM-Audio separation
            │
            ├── target audio
            └── residual/background audio
                         │
                         ▼
       Stage 2: Qwen edit planning
                         │
                         ▼
             ElevenLabs sound generation
                         │
                         ▼
       residual audio + generated audio
                         │
                         ▼
        mask-guided Wan video generation
                         │
                         ▼
              edited audio-video pair
```

The pipeline has two entry points that can be run independently:

1. `separate_audio.py` prepares fixed-length video clips, mask videos, and source audio, then uses SAM-Audio to separate the target sound from the residual audio.
2. `generate_edited_videos.py` creates an editing plan and a new sound effect, mixes the generated sound with the residual audio, and invokes the mask-guided Wan model to generate the edited video.

The second stage explicitly validates all artifacts produced by the first stage and no longer relies on the implicit file conventions used in the original experimental scripts.

### Video-Editing Model Interface

The video-editing wrapper follows `Wan2.2-TI2V-5B-audio-mask-wans2v.py`. It uses the standard `WanVideoPipeline(...)` inference entry point with these conditioning inputs:

- the 81-frame source video clip;
- the edited audio, converted to Wan-S2V Wav2Vec2 embeddings;
- the binary object mask decoded from `<video>.json`;
- the text editing prompt.

The video, audio embeddings, and mask are passed directly as `input_video_ori`, `audio_embed_s2v`, and `instance_mask`. The pipeline does not use the long-video inference entry point, latent-frame masks, or mask-type conditioning.

## Repository Layout

```text
mask_guided_editing_model/
├── separate_audio.py             # Stage 1 entry point
├── generate_edited_videos.py     # Stage 2 entry point
├── artifacts.py                  # Output directories and file naming
├── media.py                      # Mask decoding, video cropping, and media export
├── audio_separation.py           # SAM-Audio inference wrapper
├── audio_generation.py           # Qwen, ElevenLabs, and audio mixing
├── audio_encoder.py              # Wav2Vec2 audio feature encoder
├── video_editing.py              # Wan model loading and video editing
├── vendor/
│   ├── sam_audio/                # SAM-Audio model code
│   └── diffsynth/                # Minimal Wan/DiffSynth inference code
├── weights/
├── licenses/
└── requirements.txt
```

`vendor/diffsynth` contains only the components required by this pipeline: the Wan pipeline, Wan/Wan-S2V model architectures, VAE, text encoder, scheduler, prompt processing, VRAM management, and weight-loading code. Other model families from DiffSynth-Studio are not included.

## Model Weights

### Weight Sources

| Component | Hugging Face Repository | Files Used by This Project |
| --- | --- | --- |
| Mask-guided Wan DiT | `suimu/mask_guided_editing_model` | `mask_guided_wan_dit.safetensors` |
| Wan text encoder | `Wan-AI/Wan2.2-TI2V-5B` | `models_t5_umt5-xxl-enc-bf16.pth` |
| Wan VAE | `Wan-AI/Wan2.2-TI2V-5B` | `Wan2.2_VAE.pth` |
| UMT5 tokenizer | `Wan-AI/Wan2.2-TI2V-5B` | `google/umt5-xxl/*` |
| Wav2Vec2 audio encoder | `Wan-AI/Wan2.2-S2V-14B` | Only `wav2vec2-large-xlsr-53-english/*` is downloaded |
| Audio separation | `facebook/sam-audio-large` | SAM-Audio model directory |

The mask-guided DiT, text encoder, VAE, and tokenizer are all based on the Wan2.2 family. Wav2Vec2 serves as the audio-conditioning feature encoder. Because it is not included in the TI2V-5B repository, its subdirectory must be downloaded separately from the Wan2.2-S2V-14B repository. This project does not download or load the S2V-14B diffusion-model weights.

The custom checkpoint must match the `wan_mask_s2v` architecture used by the reference inference script. The local loader accepts only that checkpoint signature (`45134900c2a7f281fc25611b3e71042a`) and rejects unrelated Wan experimental variants, including checkpoints that require mask-type conditioning.

Upload the custom checkpoint to `suimu/mask_guided_editing_model` with the following filename:

```text
mask_guided_wan_dit.safetensors
```

This filename matches the default configuration used by the code.

### Download Weights

Install the Hugging Face CLI:

```bash
pip install -U huggingface_hub
```

If the SAM-Audio repository requires approval, request access on its model page and then log in:

```bash
hf auth login
```

Run the following commands from the `data_process_code` directory:

```bash
# 1. Custom mask-guided Wan DiT
hf download suimu/mask_guided_editing_model \
  mask_guided_wan_dit.safetensors \
  --local-dir mask_guided_editing_model/weights

# 2. Text encoder, VAE, and tokenizer from Wan2.2-TI2V-5B
hf download Wan-AI/Wan2.2-TI2V-5B \
  --include \
    "models_t5_umt5-xxl-enc-bf16.pth" \
    "Wan2.2_VAE.pth" \
    "google/umt5-xxl/*" \
  --local-dir mask_guided_editing_model/weights

# 3. Download only the Wav2Vec2 subdirectory from Wan2.2-S2V-14B
hf download Wan-AI/Wan2.2-S2V-14B \
  --include "wav2vec2-large-xlsr-53-english/*" \
  --local-dir mask_guided_editing_model/weights

# 4. SAM-Audio
hf download facebook/sam-audio-large \
  --local-dir mask_guided_editing_model/weights/sam-audio-large
```

After downloading, the directory should have the following structure:

```text
mask_guided_editing_model/weights/
├── mask_guided_wan_dit.safetensors
├── models_t5_umt5-xxl-enc-bf16.pth
├── Wan2.2_VAE.pth
├── google/
│   └── umt5-xxl/
│       ├── special_tokens_map.json
│       ├── spiece.model
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── wav2vec2-large-xlsr-53-english/
│   ├── config.json
│   ├── model.safetensors
│   ├── preprocessor_config.json
│   ├── special_tokens_map.json
│   └── vocab.json
└── sam-audio-large/
    └── ...
```

## Installation

SAM-Audio currently requires Python 3.11. We recommend creating a dedicated environment:

```bash
conda create -n mask-guided-edit python=3.11 -y
conda activate mask-guided-edit
```

First, install PyTorch, TorchVision, and TorchAudio for your system's CUDA version. For example:

```bash
# Select the appropriate command at https://pytorch.org/get-started/locally/
pip install torch torchvision torchaudio
```

Then install the remaining dependencies:

```bash
pip install -r mask_guided_editing_model/requirements.txt
```

The system must also have `ffmpeg` installed:

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y ffmpeg
```

The video-editing model uses CUDA and BF16 inference. CPU inference is not supported at a practical speed. Actual VRAM usage depends on the number of frames, resolution, inference steps, and memory-management settings; a GPU with a large amount of VRAM is recommended.

## API Credentials

Stage 2 uses the DashScope OpenAI-compatible API and ElevenLabs:

```bash
export DASHSCOPE_API_KEY='<YOUR_DASHSCOPE_API_KEY>'
export ELEVEN_API_KEY='<YOUR_ELEVENLABS_API_KEY>'
```

See `.env.example` for an additional reference. The code does not provide default credentials or write credentials to logs.

Never commit real credentials to Python files, README files, shell scripts, CSV files, or Git history.

## Input Format

### Task CSV

The CSV file must contain at least the following columns:

| Column | Stage | Description |
| --- | --- | --- |
| `path` | Stage 1/2 | Path to the source video |
| `good_interval` | Stage 1/2 | Valid frame interval, specified as `[start, end]` or `[[start, end], ...]` |
| `item_index` | Stage 1/2 | Unique integer identifier used in output filenames |
| `caption` | Stage 2 | English description of the source video |

Example:

```csv
path,caption,good_interval,item_index
/data/videos/example.mp4,"A dog is running across a grassy field.","[[0, 160]]",0
```

If `<video_stem>_cropped.mp4` exists in the same directory as the source video, the code reads the cropped version first. The mask JSON is still resolved using the original video filename.

### Mask Files

Each video must be accompanied by one JSON file:

```text
example.mp4
example.json
```

`example.json` must contain at least:

```json
{
  "mask": [[{"size": [720, 1280], "counts": "..."}]],
  "is_detect": [true],
  "confidences": [[0.98]]
}
```

The `mask` array must cover every frame in the selected `good_interval`. Masks use the COCO RLE format. The same decoded mask is used for SAM-Audio separation, mask-video export, and mask-guided Wan inference; no additional mask file is required.

The model uses 81 frames per clip. `good_interval` must therefore contain at least 81 frames. The selected video frames and masks are center-cropped/resized to `1280 × 704`.

## Inference

Run all commands below from the `data_process_code` directory.

### Stage 1: Audio Separation

```bash
python -m mask_guided_editing_model.separate_audio \
  --csv /path/to/tasks.csv \
  --output-root /path/to/output \
  --sam-audio-model mask_guided_editing_model/weights/sam-audio-large
```

Main optional arguments:

- `--device`: Device used by SAM-Audio; CUDA is selected automatically by default.
- `--subdir-limit`: Maximum number of tasks in each output subdirectory; defaults to `1000`.
- `--skip-existing`: Skip tasks for which the target and residual audio files already exist.
- `--output-log`: Custom path for the result CSV file.

### Stage 2: Audio Generation and Video Editing

With the default weight layout:

```bash
python -m mask_guided_editing_model.generate_edited_videos \
  --csv /path/to/tasks.csv \
  --output-root /path/to/output
```

The equivalent full command is:

```bash
python -m mask_guided_editing_model.generate_edited_videos \
  --csv /path/to/tasks.csv \
  --output-root /path/to/output \
  --diffusion-checkpoint mask_guided_editing_model/weights/mask_guided_wan_dit.safetensors \
  --text-encoder-checkpoint mask_guided_editing_model/weights/models_t5_umt5-xxl-enc-bf16.pth \
  --vae-checkpoint mask_guided_editing_model/weights/Wan2.2_VAE.pth \
  --tokenizer-path mask_guided_editing_model/weights/google/umt5-xxl \
  --wav2vec-path mask_guided_editing_model/weights/wav2vec2-large-xlsr-53-english \
  --wav2vec-checkpoint mask_guided_editing_model/weights/wav2vec2-large-xlsr-53-english/model.safetensors \
  --device cuda \
  --seed 0
```

Main optional arguments:

- `--vision-model`: Multimodal model used for edit planning; defaults to `qwen3-vl-plus`.
- `--text-model`: Model used to generate sound-effect prompts; defaults to `qwen-max`.
- `--base-url`: OpenAI-compatible API endpoint.
- `--seed`: Random seed for video diffusion.
- `--skip-existing`: Skip tasks whose final videos have already been generated.

Both stages must use the same values for:

- `--csv`
- `--output-root`
- `--subdir-limit`

## Output Structure

By default, every 1,000 `item_index` values are grouped into a five-digit subdirectory:

```text
output_root/
├── separation_results.csv
├── editing_results.csv
└── 00001/
    ├── <stem>_<index>_mask.mp4
    ├── <stem>_<index>_ori_audio.wav
    ├── <stem>_<index>_target.wav
    ├── <stem>_<index>_sep.wav
    ├── <stem>_<index>_gen.wav
    ├── <stem>_<index>_edited_audio.wav
    ├── <stem>_<index>_gt_video.mp4
    └── <stem>_<index>_resulted_video.mp4
```

File descriptions:

| Suffix | Description |
| --- | --- |
| `_mask.mp4` | Video containing the target mask decoded from `<video>.json` |
| `_ori_audio.wav` | Original audio from the current video clip |
| `_target.wav` | Target sound separated by SAM-Audio |
| `_sep.wav` | Residual/background audio after removing the target sound |
| `_gen.wav` | New sound effect generated by ElevenLabs |
| `_edited_audio.wav` | Mixture of the residual audio and the new sound effect |
| `_gt_video.mp4` | Original video and audio aligned with the processed clip |
| `_resulted_video.mp4` | Final edited video |

Both stages save their result CSV files incrementally. If an individual task fails, its `error_message` is recorded and subsequent tasks continue to run.
