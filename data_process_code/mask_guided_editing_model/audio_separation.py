import sys
from pathlib import Path

import torch
import torchaudio


VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
if str(VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDOR_ROOT))

from sam_audio import SAMAudio, SAMAudioProcessor  # noqa: E402


class SAMAudioSeparator:
    def __init__(self, model_path: str | Path, device: str | None = None):
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"SAM-Audio weights not found: {model_path}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SAMAudio.from_pretrained(str(model_path)).eval().to(self.device)
        self.processor = SAMAudioProcessor.from_pretrained(str(model_path))

    @torch.inference_mode()
    def separate(
        self,
        video_path: str | Path,
        masked_video: torch.Tensor,
        target_path: str | Path,
        residual_path: str | Path,
    ) -> None:
        inputs = self.processor(
            audios=[str(video_path)],
            descriptions=[""],
            masked_videos=[masked_video],
        ).to(self.device)
        result = self.model.separate(inputs)
        sample_rate = self.processor.audio_sampling_rate
        torchaudio.save(str(target_path), result.target[0].cpu(), sample_rate)
        torchaudio.save(str(residual_path), result.residual[0].cpu(), sample_rate)
