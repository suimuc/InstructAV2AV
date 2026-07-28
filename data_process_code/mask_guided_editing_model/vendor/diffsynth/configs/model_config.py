"""Model signatures required by the mask-guided Wan-S2V pipeline."""

from ..models.wan_video_dit_s2v import WanModel_S2V
from ..models.wan_video_text_encoder import WanTextEncoder
from ..models.wan_video_vae import WanVideoVAE, WanVideoVAE38


model_loader_configs = [
    # Wan2.2-TI2V-5B mask + Wan-S2V audio checkpoint used by the reference script.
    (None, "45134900c2a7f281fc25611b3e71042a", ["wan_video_dit"], [WanModel_S2V], "civitai"),
    (None, "9c8818c2cbea55eca56c7b447df170da", ["wan_video_text_encoder"], [WanTextEncoder], "civitai"),
    (None, "1378ea763357eea97acdef78e65d6d96", ["wan_video_vae"], [WanVideoVAE], "civitai"),
    (None, "ccc42284ea13e1ad04693284c7a09be6", ["wan_video_vae"], [WanVideoVAE], "civitai"),
    (None, "e1de6c02cdac79f8b739f4d3698cd216", ["wan_video_vae"], [WanVideoVAE38], "civitai"),
]

huggingface_model_loader_configs = []
patch_model_loader_configs = []
