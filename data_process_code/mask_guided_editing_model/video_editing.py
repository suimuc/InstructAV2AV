from dataclasses import dataclass
from pathlib import Path

import librosa
import torch
from transformers import Wav2Vec2Processor

from .audio_encoder import WanS2VAudioEncoder
from .media import PreparedClip, downsample_mask, save_tensor_video_with_audio
from .vendor.diffsynth.models.utils import load_state_dict_from_safetensors
from .vendor.diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipeline


DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，画面风格，作品，画作，画面静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def _required_path(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


@dataclass
class EditingModelPaths:
    diffusion_checkpoint: Path
    text_encoder_checkpoint: Path
    vae_checkpoint: Path
    tokenizer_path: Path
    wav2vec_path: Path
    wav2vec_checkpoint: Path

    @classmethod
    def from_values(
        cls,
        diffusion_checkpoint,
        text_encoder_checkpoint,
        vae_checkpoint,
        tokenizer_path,
        wav2vec_path,
        wav2vec_checkpoint,
    ):
        return cls(
            diffusion_checkpoint=_required_path(diffusion_checkpoint, "Diffusion checkpoint"),
            text_encoder_checkpoint=_required_path(text_encoder_checkpoint, "Wan text encoder"),
            vae_checkpoint=_required_path(vae_checkpoint, "Wan VAE"),
            tokenizer_path=_required_path(tokenizer_path, "UMT5 tokenizer"),
            wav2vec_path=_required_path(wav2vec_path, "Wav2Vec2 processor"),
            wav2vec_checkpoint=_required_path(wav2vec_checkpoint, "Wav2Vec2 checkpoint"),
        )


class EditingModels:
    def __init__(self, paths: EditingModelPaths, device: str = "cuda"):
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the Wan editing model but no CUDA device is available")
        self.device = device
        self.dtype = torch.bfloat16

        self.audio_processor = Wav2Vec2Processor.from_pretrained(str(paths.wav2vec_path))
        self.audio_encoder = WanS2VAudioEncoder()
        state_dict = load_state_dict_from_safetensors(
            str(paths.wav2vec_checkpoint),
            torch_dtype=self.dtype,
            device="cpu",
        )
        state_dict = {f"model.{key}": value for key, value in state_dict.items()}
        self.audio_encoder.load_state_dict(state_dict, strict=False)
        self.audio_encoder = self.audio_encoder.eval().to(device, dtype=self.dtype)

        self.video_pipeline = WanVideoPipeline.from_pretrained(
            torch_dtype=self.dtype,
            device=device,
            model_configs=[
                ModelConfig(path=[str(paths.diffusion_checkpoint)]),
                ModelConfig(path=str(paths.text_encoder_checkpoint)),
                ModelConfig(path=str(paths.vae_checkpoint)),
            ],
            tokenizer_path=str(paths.tokenizer_path),
        )
        dit = self.video_pipeline.dit
        if dit.__class__.__name__ != "WanModel_S2V" or getattr(dit, "in_dim", None) != 49:
            raise ValueError(
                "The diffusion checkpoint is not the Wan2.2-TI2V-5B mask-guided "
                "Wan-S2V model used by Wan2.2-TI2V-5B-audio-mask-wans2v.py"
            )
        if getattr(dit, "masktype_adain", False):
            raise ValueError(
                "The diffusion checkpoint uses mask-type AdaIN, but this pipeline expects "
                "the video + audio + mask checkpoint without mask-type conditioning"
            )

    @torch.inference_mode()
    def edit(
        self,
        clip: PreparedClip,
        edited_audio_path: str | Path,
        prompt: str,
        output_path: str | Path,
        seed: int = 0,
    ) -> Path:
        audio, sample_rate = librosa.load(str(edited_audio_path), sr=16000)
        audio_embeds = self.audio_encoder.get_audio_feats_per_inference(
            audio,
            sample_rate,
            self.audio_processor,
            fps=clip.fps,
            batch_frames=80,
            dtype=self.dtype,
            device=self.device,
        )[: clip.num_frames]
        if len(audio_embeds) < clip.num_frames:
            padding = torch.zeros(
                (clip.num_frames - len(audio_embeds), *audio_embeds.shape[1:]),
                dtype=audio_embeds.dtype,
                device=self.device,
            )
            audio_embeds = torch.cat([audio_embeds, padding], dim=0)
        audio_embeds = audio_embeds.unsqueeze(0)

        mask = downsample_mask(clip.masks, self.device)
        video = self.video_pipeline(
            input_video_ori=clip.frames,
            instance_mask=mask,
            prompt=prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            seed=seed,
            tiled=True,
            height=704,
            width=1280,
            vocal_audio_tensor=None,
            audio_embed_s2v=audio_embeds,
            num_frames=clip.num_frames,
            return_tensor=True,
            audio_embed_s2v_not_wav=True,
        )
        video = (video.permute(0, 2, 1, 3, 4).cpu() + 1.0) / 2.0
        return save_tensor_video_with_audio(
            video.float(),
            edited_audio_path,
            output_path,
            clip.fps,
        )
