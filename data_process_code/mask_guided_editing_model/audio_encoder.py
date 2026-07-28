import math

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC


def linear_interpolation(features, input_fps, output_fps, output_len=None):
    features = features.transpose(1, 2)
    duration = features.shape[2] / float(input_fps)
    output_len = output_len or int(duration * output_fps)
    return F.interpolate(features, size=output_len, align_corners=True, mode="linear").transpose(1, 2)


def get_sample_indices(original_fps, total_frames, target_fps, num_sample, fixed_start=None):
    required_duration = num_sample / target_fps
    required_frames = int(np.ceil(required_duration * original_fps))
    if required_duration > total_frames / original_fps:
        raise ValueError("required duration exceeds audio length")
    if fixed_start is not None and fixed_start >= 0:
        start_frame = fixed_start
    else:
        start_frame = np.random.randint(0, total_frames - required_frames + 1)
    time_points = np.linspace(
        start_frame / original_fps,
        start_frame / original_fps + required_duration,
        num_sample,
        endpoint=False,
    )
    return np.clip(np.round(time_points * original_fps).astype(int), 0, total_frames - 1)


class WanS2VAudioEncoder(torch.nn.Module):
    """Wav2Vec2 feature extractor used by the local mask-guided Wan checkpoint."""

    def __init__(self):
        super().__init__()
        config = {
            "activation_dropout": 0.05,
            "apply_spec_augment": True,
            "attention_dropout": 0.1,
            "bos_token_id": 1,
            "conv_bias": True,
            "conv_dim": [512] * 7,
            "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
            "conv_stride": [5, 2, 2, 2, 2, 2, 2],
            "ctc_loss_reduction": "mean",
            "ctc_zero_infinity": True,
            "do_stable_layer_norm": True,
            "eos_token_id": 2,
            "feat_extract_activation": "gelu",
            "feat_extract_dropout": 0.0,
            "feat_extract_norm": "layer",
            "feat_proj_dropout": 0.05,
            "final_dropout": 0.0,
            "hidden_act": "gelu",
            "hidden_dropout": 0.05,
            "hidden_size": 1024,
            "initializer_range": 0.02,
            "intermediate_size": 4096,
            "layer_norm_eps": 1e-5,
            "layerdrop": 0.05,
            "mask_channel_length": 10,
            "mask_channel_min_space": 1,
            "mask_channel_prob": 0.0,
            "mask_feature_length": 10,
            "mask_feature_prob": 0.0,
            "mask_time_length": 10,
            "mask_time_min_space": 1,
            "mask_time_prob": 0.05,
            "model_type": "wav2vec2",
            "num_attention_heads": 16,
            "num_conv_pos_embedding_groups": 16,
            "num_conv_pos_embeddings": 128,
            "num_feat_extract_layers": 7,
            "num_hidden_layers": 24,
            "pad_token_id": 0,
            "vocab_size": 33,
        }
        self.model = Wav2Vec2ForCTC(Wav2Vec2Config(**config))
        self.video_rate = 30

    def extract_audio_feat(self, audio, sample_rate, processor, dtype, device):
        values = processor(audio, sampling_rate=sample_rate, return_tensors="pt").input_values
        values = values.to(dtype=dtype, device=device)
        result = self.model(values, output_hidden_states=True)
        features = torch.cat(result.hidden_states)
        return linear_interpolation(features, input_fps=50, output_fps=self.video_rate)

    def get_audio_embed_bucket_fps(self, audio_embed, fps=16, batch_frames=81, m=0):
        num_layers, audio_frame_num, audio_dim = audio_embed.shape
        scale = self.video_rate / fps
        min_batch_num = int(audio_frame_num / (batch_frames * scale)) + 1
        bucket_num = min_batch_num * batch_frames
        padded_length = math.ceil(min_batch_num * batch_frames / fps * self.video_rate)
        indices = get_sample_indices(
            original_fps=self.video_rate,
            total_frames=padded_length,
            target_fps=fps,
            num_sample=bucket_num,
            fixed_start=0,
        )
        embeddings = []
        stride = int(self.video_rate / fps)
        for frame_index in indices:
            if frame_index >= audio_frame_num:
                break
            chosen = range(frame_index - m * stride, frame_index + (m + 1) * stride, stride)
            chosen = [min(max(index, 0), audio_frame_num - 1) for index in chosen]
            embeddings.append(audio_embed[:, chosen].flatten(start_dim=-2, end_dim=-1))
        if not embeddings:
            return torch.empty((0, num_layers, audio_dim), device=audio_embed.device)
        return torch.stack(embeddings)

    @torch.no_grad()
    def get_audio_feats_per_inference(
        self,
        audio,
        sample_rate,
        processor,
        fps=16,
        batch_frames=80,
        m=0,
        dtype=torch.float32,
        device="cpu",
    ):
        features = self.extract_audio_feat(audio, sample_rate, processor, dtype=dtype, device=device)
        return self.get_audio_embed_bucket_fps(features, fps=fps, batch_frames=batch_frames, m=m)
