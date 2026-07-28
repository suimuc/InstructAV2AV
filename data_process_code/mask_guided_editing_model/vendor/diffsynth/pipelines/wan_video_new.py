import torch, warnings, glob, os, types
import numpy as np
from PIL import Image
from einops import repeat, reduce
from typing import Optional, Dict, Union, Tuple
from dataclasses import dataclass
from modelscope import snapshot_download
from einops import rearrange
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm
from typing import Optional
from typing_extensions import Literal
import time
from transformers import Wav2Vec2Model, Wav2Vec2Processor
from ..utils import BasePipeline, ModelConfig, PipelineUnit, PipelineUnitRunner
from ..models import ModelManager, load_state_dict
from ..models.wan_video_dit import WanModel, RMSNorm, sinusoidal_embedding_1d
from ..models.wan_video_text_encoder import WanTextEncoder, T5RelativeEmbedding, T5LayerNorm
from ..models.wan_video_vae import WanVideoVAE, RMS_norm, CausalConv3d, Upsample
from ..models.wan_video_image_encoder import WanImageEncoder
from ..models.wan_video_vace import VaceWanModel
from ..models.wan_video_motion_controller import WanMotionControllerModel
from ..schedulers.flow_match import FlowMatchScheduler
from ..prompters import WanPrompter
from ..vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear, WanAutoCastLayerNorm
from ..lora import GeneralLoRALoader
import torch.nn.functional as F
import cv2
from pathlib import Path
import copy

def binarize_instance_mask(
    mask_pred: torch.Tensor,
    instance_mask: torch.Tensor,
    threshold: Union[float, torch.Tensor] = 0.3,
    *,
    from_logits: bool = True,
    activation: str = "sigmoid",      # 可选: "sigmoid" | "none"
    return_bool: bool = False,         # True: 返回bool节省内存/便于逻辑操作；False: 返回0/1浮点
    clip_probs: bool = True,          # 避免数值边界
    per_pixel_threshold: bool = False,# 支持阈值为同形状tensor
    postprocess_kernel: int = 0,      # >0 时做一次形态学闭运算(填小洞)，如 3/5
    keepdim: bool = True,             # 尽量保持 (N,1,H,W) 等通道维
    sanitize_instance: bool = True,   # 自动把 instance_mask -> 0/1
    with_stats: bool = False           # 同时返回一些区域统计
) -> Dict[str, torch.Tensor]:
    """
    将预测mask与实例mask融合、阈值化，并提供可选后处理与统计指标。

    Returns:
        dict 包含:
          - "binary": 二值mask (bool 或 0/1 float)
          - "prob":   实例约束后的概率/分数图 (float, 未二值)
          - (可选) "mean_prob_inside": 实例区域内的平均概率
          - (可选) "max_prob_inside":  实例区域内的最大概率
          - (可选) "area":            二值mask面积(像素数)
    """
    if activation not in ("sigmoid", "none"):
        raise ValueError(f"Unsupported activation: {activation}")

    # 统一形状/广播
    # 强制在同设备、同dtype上计算
    device = mask_pred.device
    dtype  = mask_pred.dtype

    inst = instance_mask.to(device=device, dtype=dtype)
    pred = mask_pred.to(device=device, dtype=dtype)

    # 规范通道维 (尽量保持 Nx1xHxW 或 HxW)
    def _ensure_channel_dim(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:      # H W
            return x.unsqueeze(0).unsqueeze(0) if keepdim else x
        if x.ndim == 3:      # N H W
            return x.unsqueeze(1) if keepdim else x
        # 允许 (N,1,H,W) / (1,H,W) / (N,C,H,W)
        return x
    pred = _ensure_channel_dim(pred)
    inst = _ensure_channel_dim(inst)

    # 清洗 instance_mask：阈值到{0,1}
    if sanitize_instance:
        inst = (inst > 0.5).to(dtype)

    # 激活到概率域
    if from_logits and activation == "sigmoid":
        prob = torch.sigmoid(pred)
    elif activation == "none":
        prob = pred
    else:
        prob = pred

    if clip_probs:
        prob = prob.clamp_(0.0, 1.0)

    # 广播到同形状
    prob, inst = torch.broadcast_tensors(prob, inst)

    prob_mask = prob * inst

    # 阈值可为标量或与 prob_mask 同形状的 tensor
    if not per_pixel_threshold and isinstance(threshold, torch.Tensor):
        # 如果给了tensor阈值但 per_pixel_threshold=False，取其标量均值
        threshold_val = float(threshold.mean().item())
    else:
        threshold_val = threshold

    thr = threshold_val
    if isinstance(thr, torch.Tensor):
        thr = thr.to(device=device, dtype=dtype)
        thr, _ = torch.broadcast_tensors(thr, prob_mask)
        binary = (prob_mask > thr)
    else:
        binary = (prob_mask > float(thr))

    # 形态学闭运算（先膨胀后腐蚀）以去除小孔/小伪影（可选）
    
    if postprocess_kernel and postprocess_kernel > 1:
        k = postprocess_kernel
        pad2 = k // 2
        x = binary.float()

        if x.ndim == 5:
            # (N,C,T,H,W) -> (N*C*T, 1, H, W)
            N, C, T, H, W = x.shape
            x4 = x.reshape(N*C*T, 1, H, W)
            dil = F.max_pool2d(x4, kernel_size=k, stride=1, padding=pad2)
            ero = 1.0 - F.max_pool2d(1.0 - dil, kernel_size=k, stride=1, padding=pad2)
            y = (ero > 0.5).reshape(N, C, T, H, W)

        elif x.ndim == 4:  # (N,C,H,W)
            dil = F.max_pool2d(x, kernel_size=k, stride=1, padding=pad2)
            y = 1.0 - F.max_pool2d(1.0 - dil, kernel_size=k, stride=1, padding=pad2)
            y = (y > 0.5)

        elif x.ndim == 3:  # (N,H,W) 或 (C,H,W)
            x4 = x.unsqueeze(1)
            dil = F.max_pool2d(x4, kernel_size=k, stride=1, padding=pad2)
            y = 1.0 - F.max_pool2d(1.0 - dil, kernel_size=k, stride=1, padding=pad2)
            y = (y > 0.5).squeeze(1)

        elif x.ndim == 2:  # (H,W)
            x4 = x.unsqueeze(0).unsqueeze(0)
            dil = F.max_pool2d(x4, kernel_size=k, stride=1, padding=pad2)
            y = 1.0 - F.max_pool2d(1.0 - dil, kernel_size=k, stride=1, padding=pad2)
            y = (y > 0.5).squeeze(0).squeeze(0)

        else:
            raise RuntimeError(f"Unsupported ndim {x.ndim} for morphological op.")

        binary = y
        
        # k = postprocess_kernel
        # pad = k // 2
        # # 使用 max_pool2d 模拟膨胀, min_pool2d 可用 max_pool2d 作用在反相图
        # x = binary.float()
        # # 膨胀
        # dil = F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)
        # # 腐蚀（对反相做膨胀再反相）
        # ero = 1.0 - F.max_pool2d(1.0 - dil, kernel_size=k, stride=1, padding=pad)
        # binary = (ero > 0.5)

    out_dtype = torch.bool if return_bool else dtype
    binary = binary.to(out_dtype)

    result: Dict[str, torch.Tensor] = {
        "binary": binary,
        "prob": prob_mask
    }

    if with_stats:
        # 实例区域内统计
        eps = 1e-8
        inst_area = inst.sum(dim=(-1, -2), keepdim=True).clamp_min(eps)  # 维持N,C,1,1
        mean_inside = (prob_mask.sum(dim=(-1, -2), keepdim=True) / inst_area)
        max_inside = prob_mask.amax(dim=(-1, -2), keepdim=True)

        # 二值面积（像素计数）
        bin_area = binary.float().sum(dim=(-1, -2), keepdim=True)

        result.update({
            "mean_prob_inside": mean_inside,   # N,C,1,1
            "max_prob_inside":  max_inside,    # N,C,1,1
            "area":             bin_area,      # N,C,1,1
        })

    return result

      
def split_audio_sequence(audio_proj_length, num_frames=81):
    """
    Map the audio feature sequence to corresponding latent frame slices.

    Args:
        audio_proj_length (int): The total length of the audio feature sequence
                                (e.g., 173 in audio_proj[1, 173, 768]).
        num_frames (int): The number of video frames in the training data (default: 81).

    Returns:
        list: A list of [start_idx, end_idx] pairs. Each pair represents the index range
            (within the audio feature sequence) corresponding to a latent frame.
    """
    # Average number of tokens per original video frame
    tokens_per_frame = audio_proj_length / num_frames

    # Each latent frame covers 4 video frames, and we want the center
    tokens_per_latent_frame = tokens_per_frame * 4
    half_tokens = int(tokens_per_latent_frame / 2)

    pos_indices = []
    for i in range(int((num_frames - 1) / 4) + 1):
        if i == 0:
            pos_indices.append(0)
        else:
            start_token = tokens_per_frame * ((i - 1) * 4 + 1)
            end_token = tokens_per_frame * (i * 4 + 1)
            center_token = int((start_token + end_token) / 2) - 1
            pos_indices.append(center_token)

    # Build index ranges centered around each position
    pos_idx_ranges = [[idx - half_tokens, idx + half_tokens] for idx in pos_indices]

    # Adjust the first range to avoid negative start index
    pos_idx_ranges[0] = [
        -(half_tokens * 2 - pos_idx_ranges[1][0]),
        pos_idx_ranges[1][0],
    ]

    return pos_idx_ranges

def split_tensor_with_padding(input_tensor, pos_idx_ranges, expand_length=0):
    """
    Split the input tensor into subsequences based on index ranges, and apply right-side zero-padding
    if the range exceeds the input boundaries.

    Args:
        input_tensor (Tensor): Input audio tensor of shape [1, L, 768].
        pos_idx_ranges (list): A list of index ranges, e.g. [[-7, 1], [1, 9], ..., [165, 173]].
        expand_length (int): Number of tokens to expand on both sides of each subsequence.

    Returns:
        sub_sequences (Tensor): A tensor of shape [1, F, L, 768], where L is the length after padding.
                                Each element is a padded subsequence.
        k_lens (Tensor): A tensor of shape [F], representing the actual (unpadded) length of each subsequence.
                        Useful for ignoring padding tokens in attention masks.
    """
    pos_idx_ranges = [
        [idx[0] - expand_length, idx[1] + expand_length] for idx in pos_idx_ranges
    ]
    sub_sequences = []
    seq_len = input_tensor.size(1)  # 173
    max_valid_idx = seq_len - 1  # 172
    k_lens_list = []
    for start, end in pos_idx_ranges:
        # Calculate the fill amount
        pad_front = max(-start, 0)
        pad_back = max(end - max_valid_idx, 0)

        # Calculate the start and end indices of the valid part
        valid_start = max(start, 0)
        valid_end = min(end, max_valid_idx)

        # Extract the valid part
        if valid_start <= valid_end:
            valid_part = input_tensor[:, valid_start : valid_end + 1, :]
        else:
            valid_part = input_tensor.new_zeros((1, 0, input_tensor.size(2)))

        # In the sequence dimension (the 1st dimension) perform padding
        padded_subseq = F.pad(
            valid_part,
            (0, 0, 0, pad_back + pad_front, 0, 0),
            mode="constant",
            value=0,
        )
        k_lens_list.append(padded_subseq.size(-2) - pad_back - pad_front)

        sub_sequences.append(padded_subseq)
    return torch.stack(sub_sequences, dim=1), torch.tensor(
        k_lens_list, dtype=torch.long
    )
    
def save_mask_as_binary_video(mask_tensor: torch.Tensor, output_path: str, fps: int = 10):
    """
    将一个5D的实例掩码张量（(B, C, T, H, W)）保存为黑白的二值化视频。

    此函数会将所有非零的掩码值（所有实例）都处理为白色(255)，
    将零值（背景）处理为黑色(0)。

    Args:
        mask_tensor (torch.Tensor): 形状为 (1, 1, T, H, W) 的输入掩码张量。
        output_path (str): 输出视频文件的路径 (例如 'output/mask_binary.mp4')。
        fps (int): 输出视频的帧率 (Frames Per Second)。
    """
    # --- 1. 输入验证和张量预处理 ---
    if mask_tensor.dim() != 5 or mask_tensor.shape[0] != 1 or mask_tensor.shape[1] != 1:
        raise ValueError(f"输入张量必须是 5D 且形状为 (1, 1, T, H, W)，但得到的是 {mask_tensor.shape}")

    # 移除批次和通道维度，移至 CPU 并转为 NumPy 数组
    mask_numpy = mask_tensor.squeeze().cpu().numpy()
    
    num_frames, height, width = mask_numpy.shape

    # --- 2. 将掩码二值化 (0-1 -> 0-255) ---
    # 创建一个 uint8 类型的空数组
    binary_frames = np.zeros_like(mask_numpy, dtype=np.uint8)
    # 将 mask_numpy 中所有大于 0 的位置在 binary_frames 中设置为 255 (白色)
    binary_frames[mask_numpy > 0] = 255

    # --- 3. 使用 OpenCV 写入视频文件 ---
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 定义视频编码器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not video_writer.isOpened():
        print(f"错误: 无法打开视频写入器，请检查路径 '{output_path}'")
        return

    # 逐帧写入
    for frame in binary_frames:
        # OpenCV 的写入器需要一个3通道的BGR图像，因此需要将灰度图转换
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        video_writer.write(bgr_frame)

    # 释放资源
    video_writer.release()
    # print(f"✅ 黑白视频已成功保存至: {output_path}")


def tensor_to_video(
    video_tensor: torch.Tensor, 
    output_path: str, 
    fps: int = 30
):
    """
    将一个 5D PyTorch Tensor (B, C, T, H, W) 转换为视频文件。

    Args:
        video_tensor (torch.Tensor): 输入的 Tensor，形状应为 (1, C, T, H, W)。
                                     Batch size (B) 必须为 1。
                                     像素值范围应为 [0, 1] 或 [-1, 1]。
        output_path (str): 输出视频文件的路径，例如 'output.mp4'。
        fps (int, optional): 输出视频的帧率。默认为 30。
        fourcc (str, optional): 视频编码器。'mp4v' 适用于 .mp4 文件。
                                其他选项如 'XVID' 适用于 .avi 文件。默认为 'mp4v'。
    """
    # 1. 输入检查
    if not isinstance(video_tensor, torch.Tensor):
        raise TypeError(f"输入必须是 torch.Tensor，但得到的是 {type(video_tensor)}")
    
    if video_tensor.ndim != 5:
        raise ValueError(f"输入 Tensor 必须是 5D (B, C, T, H, W)，但其形状为 {video_tensor.shape}")
        
    if video_tensor.shape[0] != 1:
        raise ValueError(f"Batch size 必须为 1，但得到的是 {video_tensor.shape[0]}")

    # 2. 移除 Batch 维度并重排
    # (1, C, T, H, W) -> (C, T, H, W) -> (T, H, W, C)
    tensor_for_video = video_tensor.squeeze(0).permute(1, 2, 3, 0).cpu()

    # 3. 数据类型和范围转换
    # 检查值范围是否可能在 [-1, 1]
    if tensor_for_video.min() < 0:
        print("检测到负值，假设范围是 [-1, 1]，将归一化到 [0, 255]")
        video_np = ((tensor_for_video + 1) / 2 * 255).byte().numpy()
    else:
        print("假设范围是 [0, 1]，将归一化到 [0, 255]")
        video_np = (tensor_for_video * 255).byte().numpy()

    # 4. 初始化 OpenCV VideoWriter
    height, width, _ = video_np[0].shape
    
    try:
        # 定义视频编码器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # 创建 VideoWriter 对象
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not out.isOpened():
            raise IOError(f"无法打开视频文件进行写入: {output_path}。请检查编码器 '{fourcc}' 或路径权限。")

        # 5. 逐帧写入视频
        for frame in video_np:
            # OpenCV 默认使用 BGR 格式，需将 RGB 转换为 BGR
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)

    finally:
        # 6. 确保资源被释放
        if 'out' in locals() and out.isOpened():
            out.release()
            
    print(f"视频已成功保存到: {output_path}")

class WanVideoPipeline(BasePipeline):

    def __init__(self, device="cuda", torch_dtype=torch.bfloat16, tokenizer_path=None):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16, time_division_factor=4, time_division_remainder=1
        )
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.prompter = WanPrompter(tokenizer_path=tokenizer_path)
        self.text_encoder: WanTextEncoder = None
        self.image_encoder: WanImageEncoder = None
        self.dit: WanModel = None
        self.dit2: WanModel = None
        self.vae: WanVideoVAE = None
        self.motion_controller: WanMotionControllerModel = None
        self.vace: VaceWanModel = None
        self.in_iteration_models = ("dit", "motion_controller", "vace")
        self.in_iteration_models_2 = ("dit2", "motion_controller", "vace")
        self.unit_runner = PipelineUnitRunner()
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_InputVideoEmbedder(),
            # WanVideoUnit_InputMaskEmbedder(),
            WanVideoUnit_PromptEmbedder(),
            WanVideoUnit_ImageEmbedderVAE(),
            WanVideoUnit_ImageEmbedderCLIP(),
            WanVideoUnit_ImageEmbedderFused(),
            WanVideoUnit_FunControl(),
            WanVideoUnit_FunReference(),
            WanVideoUnit_FunCameraControl(),
            WanVideoUnit_SpeedControl(),
            WanVideoUnit_VACE(),
            WanVideoUnit_UnifiedSequenceParallel(),
            WanVideoUnit_TeaCache(),
            WanVideoUnit_CfgMerger(),
        ]
        self.model_fn = model_fn_wan_video
        
        #wav2vec add 0711
        # wav2vec_model_path = "<WAV2VEC2_MODEL_PATH>"
        # self.wav2vec_processor = Wav2Vec2Processor.from_pretrained(wav2vec_model_path)
        # self.wav2vec = Wav2Vec2Model.from_pretrained(wav2vec_model_path).to(self.device)
        
    
    def load_lora(self, module, path, alpha=1):
        loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
        lora = load_state_dict(path, torch_dtype=self.torch_dtype, device=self.device)
        loader.load(module, lora, alpha=alpha)

    
    
    def training_loss_mask(self, **inputs):
        # import pdb; pdb.set_trace()
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * self.scheduler.num_train_timesteps)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * self.scheduler.num_train_timesteps)
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)
        
        inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        
        
        # import pdb; pdb.set_trace()
        if ("instance_mask" in inputs):
            instance_mask = inputs["instance_mask"]
            inputs["latents"] = inputs["latents"] * instance_mask + inputs["input_latents"] * (1 - instance_mask)
            
        if ("latent_frame_mask" in inputs):
            if ("has_ref_img" in inputs and inputs["has_ref_img"]):
                latent_frame_mask = inputs["latent_frame_mask"][:,1:]
            else:
                latent_frame_mask = inputs["latent_frame_mask"]
            inputs["latents"] = torch.where(latent_frame_mask[:, None, :, None, None], inputs["latents"], inputs["input_latents"])
                
        ## ref
        if ("has_ref_img" in inputs and inputs["has_ref_img"]):
            inputs["latents"] = torch.cat([inputs["hed_latent"], inputs["latents"]], dim=2)
            
        
            # print(latent_frame_mask)
        # import pdb; pdb.set_trace()
        
        
        if (self.dit.inject_control_condition and self.dit.condition_ref):
            inputs["latent_frame_mask"] = torch.cat([torch.zeros_like(latent_frame_mask[:, :1]), torch.ones_like(latent_frame_mask)], dim=1)
            inputs["latents"] = torch.cat([inputs["hed_latent"], inputs["latents"]], dim=2)
            
        
            
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)
        # import pdb; pdb.set_trace()
        if ("instance_mask" in inputs):
            if ((self.dit.inject_control_condition and self.dit.condition_ref) or ("has_ref_img" in inputs and inputs["has_ref_img"])):
                instance_mask_tmp = inputs["instance_mask"].clone()
                instance_mask_tmp = torch.cat([torch.zeros_like(instance_mask[:, :, : 1]), instance_mask_tmp], dim=2)
                inputs["instance_mask"] = instance_mask_tmp
                inputs["latents"] = torch.cat([inputs["latents"], instance_mask_tmp], dim = 1)
            else:
                inputs["latents"] = torch.cat([inputs["latents"], instance_mask], dim = 1)
        
        if (self.dit.predict_mask or self.dit.mask_refine_net or self.dit.mask_refine_net_variant or self.dit.mask_refine_net_variant_with_audio
            or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
            noise_pred, mask_pred = self.model_fn(**inputs, timestep=timestep)
        else:
            noise_pred = self.model_fn(**inputs, timestep=timestep)
        # import pdb; pdb.set_trace()
        
        if ((self.dit.inject_control_condition and self.dit.condition_ref) or ("has_ref_img" in inputs and inputs["has_ref_img"])):
            inputs["instance_mask"] = inputs["instance_mask"][:,:,1:]
            noise_pred = noise_pred[:,:,1:]
        
        # if ("has_ref_img" in inputs and inputs["has_ref_img"]):
            
            
        # diff = (noise_pred.float() - training_target.float())
        # if ("instance_mask" in inputs):
        #     instance_mask = inputs["instance_mask"]
        #     diff = diff * instance_mask
        # loss = (diff ** 2).mean()
        
        # import pdb; pdb.set_trace()
        if (self.dit.predict_mask and not self.dit.predict_mask_latent):
            # mask_loss = focal_loss_with_logits(mask_pred, inputs["instance_mask_ori"])
            # mask_loss = dice_loss_with_logits(mask_pred, inputs["instance_mask_ori"], mode="log-cosh")
            loss += mask_loss
        elif (self.dit.predict_mask_latent):
            mask_loss = focal_loss_with_logits(mask_pred, inputs["instance_mask_ori_ds"])
            loss += mask_loss
        elif (self.dit.mask_refine_net or self.dit.mask_refine_net_variant or self.dit.mask_refine_net_variant_with_audio
              or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
            loss = focal_loss_with_logits(mask_pred, inputs["instance_mask_ori_ds"], mask_loss = inputs["instance_mask"])
            # loss += mask_loss
            # loss = mask_loss
        # loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.scheduler.training_weight(timestep)
        return loss
    
    
    def training_loss(self, **inputs):
        # import pdb; pdb.set_trace()
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * self.scheduler.num_train_timesteps)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * self.scheduler.num_train_timesteps)
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)
        
        inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        
        
        # import pdb; pdb.set_trace()
        if ("instance_mask" in inputs):
            instance_mask = inputs["instance_mask"]
            inputs["latents"] = inputs["latents"] * instance_mask + inputs["input_latents"] * (1 - instance_mask)
            
        if ("latent_frame_mask" in inputs):
            if ("has_ref_img" in inputs and inputs["has_ref_img"]):
                latent_frame_mask = inputs["latent_frame_mask"][:,1:]
            else:
                latent_frame_mask = inputs["latent_frame_mask"]
            inputs["latents"] = torch.where(latent_frame_mask[:, None, :, None, None], inputs["latents"], inputs["input_latents"])
                
        ## ref
        if ("has_ref_img" in inputs and inputs["has_ref_img"]):
            inputs["latents"] = torch.cat([inputs["hed_latent"], inputs["latents"]], dim=2)
            
        
            # print(latent_frame_mask)
        # import pdb; pdb.set_trace()
        if (self.dit.inject_control_condition and self.dit.condition_ref):
            # inputs["hed_latent"]
            inputs["latent_frame_mask"] = torch.cat([torch.zeros_like(latent_frame_mask[:, :1]), torch.ones_like(latent_frame_mask)], dim=1)
            inputs["latents"] = torch.cat([inputs["hed_latent"], inputs["latents"]], dim=2)
            
        
            
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)
        # import pdb; pdb.set_trace()
        if ("instance_mask" in inputs):
            if ((self.dit.inject_control_condition and self.dit.condition_ref) or ("has_ref_img" in inputs and inputs["has_ref_img"])):
                instance_mask_tmp = inputs["instance_mask"].clone()
                instance_mask_tmp = torch.cat([torch.zeros_like(instance_mask[:, :, : 1]), instance_mask_tmp], dim=2)
                inputs["instance_mask"] = instance_mask_tmp
                inputs["latents"] = torch.cat([inputs["latents"], instance_mask_tmp], dim = 1)
            else:
                inputs["latents"] = torch.cat([inputs["latents"], instance_mask], dim = 1)
        
        if (self.dit.predict_mask or self.dit.mask_refine_net or self.dit.mask_refine_net_variant or self.dit.mask_refine_net_variant_with_audio
            or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
            noise_pred, mask_pred = self.model_fn(**inputs, timestep=timestep)
        else:
            noise_pred = self.model_fn(**inputs, timestep=timestep)
        # import pdb; pdb.set_trace()
        
        if ((self.dit.inject_control_condition and self.dit.condition_ref) or ("has_ref_img" in inputs and inputs["has_ref_img"])):
            inputs["instance_mask"] = inputs["instance_mask"][:,:,1:]
            noise_pred = noise_pred[:,:,1:]
        
        # if ("has_ref_img" in inputs and inputs["has_ref_img"]):
            
            
        diff = (noise_pred.float() - training_target.float())
        if ("instance_mask" in inputs):
            instance_mask = inputs["instance_mask"]
            diff = diff * instance_mask
        loss = (diff ** 2).mean()
        
        # import pdb; pdb.set_trace()
        if (self.dit.predict_mask and not self.dit.predict_mask_latent):
            # mask_loss = focal_loss_with_logits(mask_pred, inputs["instance_mask_ori"])
            # mask_loss = dice_loss_with_logits(mask_pred, inputs["instance_mask_ori"], mode="log-cosh")
            loss += mask_loss
        elif (self.dit.predict_mask_latent):
            # mask_loss = focal_loss_with_logits(mask_pred, inputs["instance_mask_ori_ds"])
            loss += mask_loss
        elif (self.dit.mask_refine_net or self.dit.mask_refine_net_variant or self.dit.mask_refine_net_variant_with_audio
              or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
            mask_loss = focal_loss_with_logits(mask_pred, inputs["instance_mask_ori_ds"], mask_loss = inputs["instance_mask"])
            loss += mask_loss
            # loss = mask_loss
        # loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.scheduler.training_weight(timestep)
        return loss


    def enable_vram_management(self, num_persistent_param_in_dit=None, vram_limit=None, vram_buffer=0.5):
        self.vram_management_enabled = True
        if num_persistent_param_in_dit is not None:
            vram_limit = None
        else:
            if vram_limit is None:
                vram_limit = self.get_vram()
            vram_limit = vram_limit - vram_buffer
        if self.text_encoder is not None:
            dtype = next(iter(self.text_encoder.parameters())).dtype
            enable_vram_management(
                self.text_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Embedding: AutoWrappedModule,
                    T5RelativeEmbedding: AutoWrappedModule,
                    T5LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit is not None:
            dtype = next(iter(self.dit.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            # device = self.device
            print(f"Enabling VRAM management for DIT with dtype {dtype} on device {device}.")
            enable_vram_management(
                self.dit,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.Conv1d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit2 is not None:
            dtype = next(iter(self.dit2.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit2,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.vae is not None:
            dtype = next(iter(self.vae.parameters())).dtype
            enable_vram_management(
                self.vae,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    RMS_norm: AutoWrappedModule,
                    CausalConv3d: AutoWrappedModule,
                    Upsample: AutoWrappedModule,
                    torch.nn.SiLU: AutoWrappedModule,
                    torch.nn.Dropout: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=self.device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
        if self.image_encoder is not None:
            dtype = next(iter(self.image_encoder.parameters())).dtype
            enable_vram_management(
                self.image_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.motion_controller is not None:
            dtype = next(iter(self.motion_controller.parameters())).dtype
            enable_vram_management(
                self.motion_controller,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.vace is not None:
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.vace,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                    RMSNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.audio_encoder is not None:
            dtype = next(iter(self.audio_encoder.parameters())).dtype
            enable_vram_management(
                self.audio_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.LayerNorm: AutoWrappedModule,
                    torch.nn.Conv1d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
            
            
    def initialize_usp(self):
        import torch.distributed as dist
        from xfuser.core.distributed import initialize_model_parallel, init_distributed_environment
        dist.init_process_group(backend="nccl", init_method="env://")
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=1,
            ulysses_degree=dist.get_world_size(),
        )
        torch.cuda.set_device(dist.get_rank())
            
            
    def enable_usp(self):
        from xfuser.core.distributed import get_sequence_parallel_world_size
        from ..distributed.xdit_context_parallel import usp_attn_forward, usp_dit_forward

        for block in self.dit.blocks:
            block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
        self.dit.forward = types.MethodType(usp_dit_forward, self.dit)
        if self.dit2 is not None:
            for block in self.dit2.blocks:
                block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
            self.dit2.forward = types.MethodType(usp_dit_forward, self.dit2)
        self.sp_size = get_sequence_parallel_world_size()
        self.use_unified_sequence_parallel = True


    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cuda",
        model_configs: list[ModelConfig] = None,
        tokenizer_path: str = None,
        audio_processor_config: ModelConfig = None,
        use_usp=False,
    ):
        if not model_configs:
            raise ValueError("model_configs must contain the Wan DiT, text encoder and VAE checkpoints")
        if not tokenizer_path:
            raise ValueError("tokenizer_path must point to the local UMT5 tokenizer directory")

        # Initialize pipeline
        pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype, tokenizer_path=tokenizer_path)
        if use_usp: pipe.initialize_usp()
        # import pdb; pdb.set_trace()
        # Download and load models
        model_manager = ModelManager()
        for model_config in model_configs:
            model_config.download_if_necessary(use_usp=use_usp)
            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or device,
                torch_dtype=model_config.offload_dtype or torch_dtype
            )
        
        # import pdb; pdb.set_trace()
        # Load models
        pipe.text_encoder = model_manager.fetch_model("wan_video_text_encoder")
        dit = model_manager.fetch_model("wan_video_dit", index=2)
        if isinstance(dit, list):
            pipe.dit, pipe.dit2 = dit
        else:
            pipe.dit = dit
        pipe.vae = model_manager.fetch_model("wan_video_vae")
        # pipe.image_encoder = model_manager.fetch_model("wan_video_image_encoder")
        # pipe.motion_controller = model_manager.fetch_model("wan_video_motion_controller")
        pipe.vace = model_manager.fetch_model("wan_video_vace")
        pipe.audio_encoder = model_manager.fetch_model("wans2v_audio_encoder")
        
        # Size division factor
        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        # Initialize tokenizer
        pipe.prompter.fetch_models(pipe.text_encoder)
        pipe.prompter.fetch_tokenizer(tokenizer_path)
        
        if audio_processor_config is not None:
            audio_processor_config.download_if_necessary(use_usp=use_usp)
            from transformers import Wav2Vec2Processor
            pipe.audio_processor = Wav2Vec2Processor.from_pretrained(audio_processor_config.path)
        
        # Unified Sequence Parallel
        if use_usp: pipe.enable_usp()
        return pipe


    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        # Video-Editing
        input_video_ori: Optional[list[Image.Image]] = None,
        instance_mask: Optional[torch.Tensor] = None,
        # wan-s2v
        audio_embed_s2v: Optional[torch.Tensor] = None,
        audio_embed_s2v_not_wav: Optional[bool] = False,
        # First-last-frame-to-video
        end_image: Optional[Image.Image] = None,
        # Video-to-video
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # ControlNet
        control_video: Optional[list[Image.Image]] = None,
        reference_image: Optional[Image.Image] = None,
        # Camera control
        camera_control_direction: Optional[Literal["Left", "Right", "Up", "Down", "LeftUp", "LeftDown", "RightUp", "RightDown"]] = None,
        camera_control_speed: Optional[float] = 1/54,
        camera_control_origin: Optional[tuple] = (0, 0.532139961, 0.946026558, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
        # VACE
        vace_video: Optional[list[Image.Image]] = None,
        vace_video_mask: Optional[Image.Image] = None,
        vace_reference_image: Optional[Image.Image] = None,
        vace_scale: Optional[float] = 1.0,
        # audio
        vocal_audio_tensor: Optional[torch.Tensor] = None,
        accm_audio_tensor: Optional[torch.Tensor] = None,
        music_audio_tensor: Optional[torch.Tensor] = None,
        return_tensor: Optional[bool] = False,
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 704,
        width: Optional[int] = 1280,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        # Boundary
        switch_DiT_boundary: Optional[float] = 0.875,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Speed control
        motion_bucket_id: Optional[int] = None,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # Sliding window
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # progress_bar
        progress_bar_cmd=tqdm,
        # Masked_audio_attn
        instance_mask_audioattn: Optional[bool] = False,
    ):
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)
        
        
        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        # import pdb; pdb.set_trace()
        
        if instance_mask is not None:
            self.load_models_to_device(["vae"])
            ori_video = self.preprocess_video(input_video_ori)
            ori_video_ds = self.vae.encode(ori_video, device=self.device, tiled=False, tile_size=False, tile_stride=False).to(dtype=self.torch_dtype, device=self.device)
        if (not audio_embed_s2v_not_wav):
            with torch.no_grad():
                fea_vocal = self.wav2vec(vocal_audio_tensor.to(self.device)).last_hidden_state
                # fea_accm = self.wav2vec(accm_audio_tensor.to(self.device)).last_hidden_state
                # fea_music = self.wav2vec(music_audio_tensor.to(self.device)).last_hidden_state
            pos_idx_ranges = split_audio_sequence(fea_vocal.size(1), num_frames=81)
            audio_proj_split_vocal, audio_context_lens_vocal = split_tensor_with_padding(fea_vocal, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        else:
            audio_proj_split_vocal = None
        # audio_proj_split_accm, audio_context_lens_accm = split_tensor_with_padding(fea_accm, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        # audio_proj_split_music, audio_context_lens_music = split_tensor_with_padding(fea_music, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        
        inputs_shared = {
            "input_image": input_image,
            "end_image": end_image,
            "input_video": input_video, "denoising_strength": denoising_strength,
            "control_video": control_video, "reference_image": reference_image,
            "camera_control_direction": camera_control_direction, "camera_control_speed": camera_control_speed, "camera_control_origin": camera_control_origin,
            "vace_video": vace_video, "vace_video_mask": vace_video_mask, "vace_reference_image": vace_reference_image, "vace_scale": vace_scale,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "vocal_audio_tensor": audio_proj_split_vocal,
            # "accm_audio_tensor": audio_proj_split_accm,
            # "music_audio_tensor": audio_proj_split_music,
            "motion_bucket_id": motion_bucket_id,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size, "sliding_window_stride": sliding_window_stride,
            "instance_mask_audioattn": instance_mask_audioattn,
            "instance_mask": instance_mask,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        # import pdb; pdb.set_trace()
        if (audio_embed_s2v is not None):
            inputs_shared['audio_embed_s2v'] = audio_embed_s2v.to(self.device, dtype=self.torch_dtype)
        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        # import pdb; pdb.set_trace()
        
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            # Switch DiT if necessary
            if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2
            if instance_mask is not None:
                inputs_shared["latents"] = inputs_shared["latents"] * instance_mask + ori_video_ds * (1 - instance_mask)
                inputs_shared["latents"] = torch.cat([inputs_shared["latents"] , instance_mask], dim = 1)
            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            
            # Inference
            # import pdb; pdb.set_trace()
            if self.dit.predict_mask:
                noise_pred_posi, mask_pred = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
            else:
                noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)


            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    if self.dit.predict_mask:
                        noise_pred_nega, mask_pred = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                    else:
                        noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi
            if instance_mask is not None:
                inputs_shared["latents"] = inputs_shared["latents"][:, :-1]
            # Scheduler
            inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])
            if "first_frame_latents" in inputs_shared:
                inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]
        
        # VACE (TODO: remove it)
        if vace_reference_image is not None:
            inputs_shared["latents"] = inputs_shared["latents"][:, :, 1:]

        # Decode
        self.load_models_to_device(['vae'])
        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if (return_tensor):
            self.load_models_to_device([])
            return video
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])

        return video
    
    @torch.no_grad()
    def inf_long_video(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        # Video-Editing
        input_video_ori: Optional[list[Image.Image]] = None,
        instance_mask_list: Optional[list[torch.Tensor]] = None,
        instance_mask_ori_list: Optional[list[torch.Tensor]] = None,
        mask_type_adain: Optional[int] = 0,
        # wan-s2v
        audio_embed_s2v: Optional[torch.Tensor] = None,
        audio_embed_s2v_not_wav: Optional[bool] = False,
        # First-last-frame-to-video
        end_image: Optional[Image.Image] = None,
        # Video-to-video
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # ControlNet
        control_video: Optional[list[Image.Image]] = None,
        reference_image: Optional[Image.Image] = None,
        # Camera control
        camera_control_direction: Optional[Literal["Left", "Right", "Up", "Down", "LeftUp", "LeftDown", "RightUp", "RightDown"]] = None,
        camera_control_speed: Optional[float] = 1/54,
        camera_control_origin: Optional[tuple] = (0, 0.532139961, 0.946026558, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
        # VACE
        vace_video: Optional[list[Image.Image]] = None,
        vace_video_mask: Optional[Image.Image] = None,
        vace_reference_image: Optional[Image.Image] = None,
        vace_scale: Optional[float] = 1.0,
        # audio
        vocal_audio_tensor: Optional[torch.Tensor] = None,
        accm_audio_tensor: Optional[torch.Tensor] = None,
        music_audio_tensor: Optional[torch.Tensor] = None,
        return_tensor: Optional[bool] = False,
        # latent_frame_mask
        latent_frame_mask: Optional[torch.Tensor] = None,
        first_frame_ds: Optional[torch.Tensor] = None,
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        # Boundary
        switch_DiT_boundary: Optional[float] = 0.875,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Speed control
        motion_bucket_id: Optional[int] = None,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # Sliding window
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # progress_bar
        progress_bar_cmd=tqdm,
        # Masked_audio_attn
        instance_mask_audioattn: Optional[bool] = False,
        # with_mask_refine
        mask_refine_net: Optional[bool] = False,
        mask_refine_net_variant: Optional[bool] = False,
        mask_refine_net_variant_with_audio: Optional[bool] = False,
        hed_detector: Optional[torch.nn.Module] = None,
        ref_condition: Optional[Image.Image] = None,
        pose_detector: Optional[torch.nn.Module] = None,
        mask_refine_type4: Optional[bool] = False,
        mask_thr: Optional[float] = 0.2,
        return_pre_mask: Optional[bool] = False,
        constant_precision: Optional[bool] = False,
        # has_ref
        has_ref_img: Optional[Image.Image] = None,
        
        keep_first_frame: Optional[bool] = False,
        
    ):
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)
        
        
        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        # import pdb; pdb.set_trace()
        
        
        # audio_proj_split_accm, audio_context_lens_accm = split_tensor_with_padding(fea_accm, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        # audio_proj_split_music, audio_context_lens_music = split_tensor_with_padding(fea_music, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        if (not audio_embed_s2v_not_wav):
            with torch.no_grad():
                fea_vocal = self.wav2vec(vocal_audio_tensor.to(self.device)).last_hidden_state
                # fea_accm = self.wav2vec(accm_audio_tensor.to(self.device)).last_hidden_state
                # fea_music = self.wav2vec(music_audio_tensor.to(self.device)).last_hidden_state
            pos_idx_ranges = split_audio_sequence(fea_vocal.size(1), num_frames=81)
            audio_proj_split_vocal, audio_context_lens_vocal = split_tensor_with_padding(fea_vocal, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        else:
            audio_proj_split_vocal = None
        
        inputs_shared = {
            "input_image": input_image,
            "end_image": end_image,
            "input_video": input_video, "denoising_strength": denoising_strength,
            "control_video": control_video, "reference_image": reference_image,
            "camera_control_direction": camera_control_direction, "camera_control_speed": camera_control_speed, "camera_control_origin": camera_control_origin,
            "vace_video": vace_video, "vace_video_mask": vace_video_mask, "vace_reference_image": vace_reference_image, "vace_scale": vace_scale,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "vocal_audio_tensor": audio_proj_split_vocal,
            # "accm_audio_tensor": audio_proj_split_accm,
            # "music_audio_tensor": audio_proj_split_music,
            "motion_bucket_id": motion_bucket_id,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size, "sliding_window_stride": sliding_window_stride,
            "instance_mask_audioattn": instance_mask_audioattn,
            # "instance_mask": instance_mask,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        # import pdb; pdb.set_trace()
        if (self.dit.masktype_adain or mask_refine_net or mask_refine_net_variant or mask_refine_net_variant_with_audio):
            mask_type_adain = torch.tensor(mask_type_adain)
            mask_type_adain = mask_type_adain.view(-1, 1).to(self.device, dtype=self.torch_dtype)
            inputs_shared['mask_type_adain'] = mask_type_adain
        
        if (hed_detector is not None):
            first_hed = ImageOps.grayscale(input_video_ori[0][0])
            first_hed = np.array(first_hed, copy=True)
            first_hed = torch.from_numpy(first_hed).unsqueeze(0).unsqueeze(0).float().to(self.device)
        if (pose_detector is not None):
            first_pose = np.array(input_video_ori[0][0]) # RGB
            first_pose = cv2.cvtColor(first_pose, cv2.COLOR_RGB2BGR) # BGR
            
        # import pdb; pdb.set_trace()
        if (ref_condition is not None):
            ref_img = self.preprocess_image(ref_condition)
            ref_img = ref_img.unsqueeze(0).permute(0,2,1,3,4)
            hed_latent = self.vae.encode(ref_img, device=self.device)
            torch.cuda.empty_cache()
            
        if (has_ref_img is not None):
            ref_img = self.preprocess_image(has_ref_img)
            ref_img = ref_img.unsqueeze(0).permute(0,2,1,3,4)
            hed_latent_ref = self.vae.encode(ref_img, device=self.device)
            torch.cuda.empty_cache()
            
            inputs_shared["hed_latent"] = hed_latent_ref
            inputs_shared["has_ref_img"] = True
            
                
            
        if instance_mask_list is not None:
            self.load_models_to_device(["vae"])
            ori_video_ds_list = []
            for input_video_o in input_video_ori:
                ori_video = self.preprocess_video(input_video_o)
                ori_video_ds = self.vae.encode(ori_video, device=self.device, tiled=False, tile_size=False, tile_stride=False).to(dtype=self.torch_dtype, device=self.device)
                ori_video_ds_list.append(ori_video_ds)
                
            if (keep_first_frame):
                # import pdb; pdb.set_trace()
                first_frame = self.preprocess_image(input_video_ori[0][0])
                first_frame = first_frame.unsqueeze(0).permute(0,2,1,3,4)
                first_frame_ds = self.vae.encode(first_frame, device=self.device)
                latent_frame_mask[0][0] = False
        
        # import pdb; pdb.set_trace()
        inputs_shared_ori = copy.deepcopy(inputs_shared)
        inputs_posi_ori = copy.deepcopy(inputs_posi)
        inputs_nega_ori = copy.deepcopy(inputs_nega)
        
        # if (audio_embed_s2v is not None):
            # audio_embed_s2v_list = [audio_embed_s2v[:, :81].to(self.device, dtype=self.torch_dtype), audio_embed_s2v[:, 80:].to(self.device, dtype=self.torch_dtype)]
            # inputs_shared['audio_embed_s2v'] = audio_embed_s2v.to(self.device, dtype=self.torch_dtype)
        # import pdb; pdb.set_trace()    
        # Denoise
        video_out_sum = []
        # latent_frame_mask = None
        # tmp = inputs_shared["latents"] * instance_mask + ori_video_ds * (1 - instance_mask)
        # tmpp = self.vae.decode(tmp, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        # video_out_sum.append(tmpp)
        # import pdb; pdb.set_trace()
        
        for ii in range(len(ori_video_ds_list)):
            inputs_shared = copy.deepcopy(inputs_shared_ori)
            inputs_posi = copy.deepcopy(inputs_posi_ori)
            inputs_nega = copy.deepcopy(inputs_nega_ori)
            instance_mask = instance_mask_list[ii]
            inputs_shared["instance_mask"] = instance_mask
            inputs_shared['audio_embed_s2v'] = audio_embed_s2v[ii].to(self.device, dtype=self.torch_dtype)
            
            if (instance_mask_ori_list is not None):
                instance_mask_ori = instance_mask_ori_list[ii]
            
            
            if (hed_detector is not None):
                first_hed_1 = hed_detector(first_hed)
                first_hed_1 = first_hed_1 * instance_mask_ori[:,:,0]
                # first_hed_1 = first_hed_1 * instance_mask[:,:,0]
                first_hed_1 = first_hed_1.unsqueeze(2)
                first_hed_1 = (first_hed_1 / 255.0) * 2.0 - 1.0
                hed_latent = self.vae.encode(first_hed_1, device=self.device)
                inputs_shared["hed_latent"] = hed_latent
            if (pose_detector is not None):
                first_frame_pose = pose_detector(first_pose)
                
                
                first_frame_mask = instance_mask_ori[0][0][0].clone()
                first_frame_mask = first_frame_mask.cpu().float().numpy()
                
                first_frame_pose = first_frame_pose * first_frame_mask[..., None]
                
                first_frame_pose = torch.from_numpy(first_frame_pose).permute(2,0,1).to(self.device, dtype=self.torch_dtype)
                first_frame_pose = first_frame_pose.unsqueeze(0).unsqueeze(0).permute(0,2,1,3,4)
                first_frame_pose = (first_frame_pose / 255.0) * 2.0 - 1.0
                
                hed_latent = self.vae.encode(first_frame_pose, device=self.device)
                
                inputs_shared["hed_latent"] = hed_latent
                
                
                

            ori_video_ds = ori_video_ds_list[ii]
            # import pdb; pdb.set_trace()
            if latent_frame_mask is not None and ref_condition is None and (not torch.all(latent_frame_mask).item()):
                inputs_shared["latent_frame_mask"] = latent_frame_mask
                ori_video_ds[:,:, 0:1] = first_frame_ds
                
                # inputs["latents"] = torch.cat([inputs["latents"], instance_mask_tmp], dim = 1)
                
            
                
            
            self.load_models_to_device(self.in_iteration_models)
            
            models = {name: getattr(self, name) for name in self.in_iteration_models}
            # import pdb; pdb.set_trace()
            instance_mask_pre = instance_mask.clone()
            
            for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
                # Switch DiT if necessary
                if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                    self.load_models_to_device(self.in_iteration_models_2)
                    models["dit"] = self.dit2
                if instance_mask is not None:
                    inputs_shared["latents"] = inputs_shared["latents"] * instance_mask + ori_video_ds * (1 - instance_mask)
                    if (latent_frame_mask is not None and ref_condition is None and not torch.all(latent_frame_mask).item()):
                        inputs_shared["latents"][:, :, 0:1] = first_frame_ds
                    if (ref_condition is not None):
                        instance_mask = instance_mask_pre.clone()
                        latent_frame_mask = torch.ones(21, dtype=torch.bool)
                        # latent_frame_mask[0] = False
                        latent_frame_mask = latent_frame_mask.unsqueeze(0).to(device=self.device)
                        
                        inputs_shared["hed_latent"] = hed_latent
                        # latent_frame_mask[:] = True
                        inputs_shared["latent_frame_mask"] = torch.cat([torch.zeros_like(latent_frame_mask[:, :1]), torch.ones_like(latent_frame_mask)], dim=1)
                        inputs_shared["latents"] = torch.cat([inputs_shared["hed_latent"], inputs_shared["latents"]], dim=2)
                        # instance_mask = torch.cat([torch.zeros_like(instance_mask[:, :1]), instance_mask], dim=2)
                        instance_mask_tmp = instance_mask.clone()
                        instance_mask_tmp = torch.cat([torch.zeros_like(instance_mask_tmp[:, :, : 1]), instance_mask_tmp], dim=2)
                        inputs_shared["instance_mask"] = instance_mask_tmp
                        inputs_shared["latents"] = torch.cat([inputs_shared["latents"] , instance_mask_tmp], dim = 1)
                    elif (has_ref_img is not None):
                        
                        instance_mask = instance_mask_pre.clone()
                        # latent_frame_mask = torch.ones(21, dtype=torch.bool)
                        # latent_frame_mask[0] = False
                        # latent_frame_mask = latent_frame_mask.unsqueeze(0).to(device=self.device)
                        
                        # inputs_shared["hed_latent"] = hed_latent
                        # latent_frame_mask[:] = True
                        inputs_shared["latent_frame_mask"] = torch.cat([torch.zeros_like(latent_frame_mask[:, :1]), latent_frame_mask], dim=1)
                        inputs_shared["latents"] = torch.cat([inputs_shared["hed_latent"], inputs_shared["latents"]], dim=2)
                        # instance_mask = torch.cat([torch.zeros_like(instance_mask[:, :1]), instance_mask], dim=2)
                        instance_mask_tmp = instance_mask.clone()
                        instance_mask_tmp = torch.cat([torch.zeros_like(instance_mask_tmp[:, :, : 1]), instance_mask_tmp], dim=2)
                        inputs_shared["instance_mask"] = instance_mask_tmp
                        inputs_shared["latents"] = torch.cat([inputs_shared["latents"] , instance_mask_tmp], dim = 1)
                        
                    else:
                        inputs_shared["latents"] = torch.cat([inputs_shared["latents"] , instance_mask], dim = 1)
                
                # Timestep
                timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
                
                # Inference
                # import pdb; pdb.set_trace()
                if (self.dit.predict_mask or mask_refine_net or mask_refine_net_variant or mask_refine_net_variant_with_audio or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
                    noise_pred_posi, mask_pred = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
                else:
                    noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
                # save_mask_as_binary_video(instance_mask.float(), 'tmp_pred_mask_ori_type_text11.mp4', fps=24)    
                # import pdb; pdb.set_trace()
                # instance_mask_tmp=instance_mask.clone()
                # instance_mask_tmp[:] = 1
                # if ((progress_id + 1) % 10 == 0 or progress_id == 0):
                
                
                # test for iou
                
                # if (progress_id == 0):
                #     # import pdb; pdb.set_trace()
                #     thr = mask_thr
                #     result = binarize_instance_mask(mask_pred, instance_mask, threshold=thr, postprocess_kernel=3)
                #     instance_mask = result["binary"].clone()
                #     if (not constant_precision):
                #         inputs_shared['mask_type_adain'][:] = 1
                #     inputs_shared["instance_mask"] = result["binary"].clone()
                # else:
                #     # import pdb; pdb.set_trace()
                #     thr = 0.0001
                #     # if (progress_id == 24 or progress_id == 49):
                #     # if (progress_id == 49):
                #     #     import pdb; pdb.set_trace()
                #     #     thr = 0.03
                #     result = binarize_instance_mask(mask_pred, instance_mask, threshold=thr, postprocess_kernel=3)
                #     instance_mask = result["binary"].clone()
                #     inputs_shared["instance_mask"] = result["binary"].clone()
                
                ## 
                    
                    
                # save_mask_as_binary_video(result["binary"].float(), f'./test_1116/{progress_id}_mask_24.mp4', fps=24)
                # save_mask_as_binary_video(instance_mask.float(), f'./test_1119/{progress_id}_mask.mp4', fps=24)
                
                """
                # # # Mask refine net type4 single test
                """
                # if (mask_refine_type4 and (progress_id == 0 or progress_id == 24 or progress_id == 49)):
                #     t_val = int(timestep.item())
                #     # thr_list = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
                #     # thr_list = [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4]
                #     # # thr_list = [0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4,
                #     # #             0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69, 0.7]
                #     # # out_dir = Path(f"./mask_threshold_sweeps_type4_new_train_with_gt_1111_person3_step{progress_id:05d}")
                #     # out_dir = Path(f"<DEBUG_OUTPUT_DIR>/step{progress_id:05d}")
                #     # out_dir.mkdir(parents=True, exist_ok=True)
                #     # for thr in thr_list:
                #     #     result = binarize_instance_mask(mask_pred, instance_mask, threshold=thr, postprocess_kernel=3)
                #     #     thr_tag = f"{int(thr * 100):02d}"  # 20/30/.../90
                #     #     save_path = out_dir / f"mask_step{progress_id:05d}_t{t_val}_thr{thr_tag}_kernel{3}_new_train.mp4"
                #     #     save_mask_as_binary_video(result["binary"].float(), str(save_path), fps=24)
                #     # print(out_dir)
                #     # import pdb; pdb.set_trace()
                #     # import pdb; pdb.set_trace()
                #     # print("OK")
                #     if (progress_id == 0):
                #         # import pdb; pdb.set_trace()
                #         thr = mask_thr
                #         result = binarize_instance_mask(mask_pred, instance_mask, threshold=thr, postprocess_kernel=3)
                #         instance_mask = result["binary"].clone()
                #         inputs_shared['mask_type_adain'][:] = 1
                #         inputs_shared["instance_mask"] = result["binary"].clone()
                    
                
                # t_val = int(timestep.item())
                # thr_list = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                # out_dir = Path("./mask_threshold_sweeps_type3")
                # out_dir.mkdir(parents=True, exist_ok=True)
                # for thr in thr_list:
                #     result = binarize_instance_mask(mask_pred, instance_mask, threshold=thr, postprocess_kernel=3)
                #     thr_tag = f"{int(thr * 100):02d}"  # 20/30/.../90
                #     save_path = out_dir / f"mask_step{progress_id:05d}_t{t_val}_thr{thr_tag}_kernel{3}_new_train.mp4"
                #     save_mask_as_binary_video(result["binary"].float(), str(save_path), fps=24)
                # import pdb; pdb.set_trace()
                
                # result = binarize_instance_mask(mask_pred, instance_mask, threshold=0.3)
                # save_mask_as_binary_video(result["binary"].float(), 'tmp_pred_mask_type4_step_1_0.30.mp4', fps=24)    
                # save_mask_as_binary_video(instance_mask.float(), 'tmp_pred_mask_ori_type4.mp4', fps=24)
                # predicted_probabilities = torch.sigmoid(mask_pred) * instance_mask
                # threshold = 0.3
                # binary_mask = (predicted_probabilities > threshold).float()
                # # save_mask_as_binary_video(instance_mask.float(), 'tmp_pred_mask_ori_type1.mp4', fps=24)
                # save_mask_as_binary_video(binary_mask, 'tmp_pred_mask_type1_0.30.mp4', fps=24)


                if cfg_scale != 1.0:
                    if cfg_merge:
                        noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                    else:
                        if (self.dit.predict_mask or mask_refine_net or mask_refine_net_variant or mask_refine_net_variant_with_audio or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
                            noise_pred_nega, mask_pred = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                        else:
                            noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                    noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
                else:
                    noise_pred = noise_pred_posi
                    
                if instance_mask is not None:
                    inputs_shared["latents"] = inputs_shared["latents"][:, :-1]
                # Scheduler
                inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])
                if (ref_condition is not None):
                    inputs_shared["latents"] = inputs_shared["latents"][:,:,1:]
                if (has_ref_img is not None):
                    inputs_shared["latents"] = inputs_shared["latents"][:,:,1:]
                if "first_frame_latents" in inputs_shared:
                    inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]
                    
            # import pdb; pdb.set_trace()
            # import pdb; pdb.set_trace()
            # Decode
            
            
            # if (mask_refine_type4):
            #     import pdb; pdb.set_trace()
            #     # inputs_shared["latents"][result["binary"]>0] = -1
            #     mask = (result["binary"] > 0).to(dtype=torch.bool, device=inputs_shared["latents"].device)
            #     mask = mask.expand_as(inputs_shared["latents"])
            #     # tmp = inputs_shared["latents"].clone()
            #     inputs_shared["latents"] = inputs_shared["latents"].masked_fill(mask, -1)
            
            
            self.load_models_to_device(['vae'])
            video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            
            
            
            if (len(video_out_sum) == 0):
                video_out_sum.append(video)
            else:
                video_out_sum.append(video[:, :, 1:])
            # if ("latent_frame_mask" in kwargs):
            latent_frame_mask = torch.ones(21, dtype=torch.bool)
            latent_frame_mask[0] = False
            latent_frame_mask = latent_frame_mask.unsqueeze(0).to(device=self.device)
            
            # first_frame = video[:, :, 0]
            first_frame = video[:, :, -1:]
            
            # import pdb; pdb.set_trace()
            
            if (hed_detector is not None):
                first_frame_tmp = first_frame[0, :, 0].float().cpu().permute(1,2,0).numpy()
                first_frame_tmp = (first_frame_tmp + 1.0) / 2. * 255.0
                first_frame_tmp = first_frame_tmp.astype(np.uint8)
                first_frame_tmp_1 = Image.fromarray(first_frame_tmp)
                first_frame_tmp_1 = ImageOps.grayscale(first_frame_tmp_1)
                first_frame_tmp_1 = np.array(first_frame_tmp_1, copy=True)
                first_hed = torch.from_numpy(first_frame_tmp_1).unsqueeze(0).unsqueeze(0).float().to(self.device)
            
            if (pose_detector is not None):
                # import pdb; pdb.set_trace()
                first_frame_tmp = first_frame[0, :, 0].float().cpu().permute(1,2,0).numpy()
                first_frame_tmp = (first_frame_tmp + 1.0) / 2. * 255.0
                first_frame_tmp = first_frame_tmp.astype(np.uint8)
                first_frame_tmp_1 = Image.fromarray(first_frame_tmp)
                first_pose = cv2.cvtColor(np.array(first_frame_tmp_1), cv2.COLOR_RGB2BGR)
                
                
            
            
            
            # import pdb; pdb.set_trace()
            first_frame_ds = self.vae.encode(first_frame, device=self.device, tiled=False, tile_size=False, tile_stride=False).to(dtype=self.torch_dtype, device=self.device)
            # ori_video_ds_list.append(ori_video_ds)
            
            
            
        # import pdb; pdb.set_trace()
        if (return_tensor):
            self.load_models_to_device([])
            video_1 = torch.cat(video_out_sum, dim = 2)
            if (return_pre_mask):
                return video_1, instance_mask

            return video_1
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])

        return video
    
    
    
    @torch.no_grad()
    def inf_long_video_any(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        # Video-Editing
        input_video_ori: Optional[list[Image.Image]] = None,
        instance_mask_list: Optional[list[torch.Tensor]] = None,
        instance_mask_ori_list: Optional[list[torch.Tensor]] = None,
        mask_type_adain: Optional[int] = 0,
        # wan-s2v
        audio_embed_s2v: Optional[torch.Tensor] = None,
        audio_embed_s2v_not_wav: Optional[bool] = False,
        # First-last-frame-to-video
        end_image: Optional[Image.Image] = None,
        # Video-to-video
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # ControlNet
        control_video: Optional[list[Image.Image]] = None,
        reference_image: Optional[Image.Image] = None,
        # Camera control
        camera_control_direction: Optional[Literal["Left", "Right", "Up", "Down", "LeftUp", "LeftDown", "RightUp", "RightDown"]] = None,
        camera_control_speed: Optional[float] = 1/54,
        camera_control_origin: Optional[tuple] = (0, 0.532139961, 0.946026558, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
        # VACE
        vace_video: Optional[list[Image.Image]] = None,
        vace_video_mask: Optional[Image.Image] = None,
        vace_reference_image: Optional[Image.Image] = None,
        vace_scale: Optional[float] = 1.0,
        # audio
        vocal_audio_tensor: Optional[torch.Tensor] = None,
        accm_audio_tensor: Optional[torch.Tensor] = None,
        music_audio_tensor: Optional[torch.Tensor] = None,
        return_tensor: Optional[bool] = False,
        # latent_frame_mask
        latent_frame_mask: Optional[torch.Tensor] = None,
        first_frame_ds: Optional[torch.Tensor] = None,
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        # Boundary
        switch_DiT_boundary: Optional[float] = 0.875,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Speed control
        motion_bucket_id: Optional[int] = None,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # Sliding window
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # progress_bar
        progress_bar_cmd=tqdm,
        # Masked_audio_attn
        instance_mask_audioattn: Optional[bool] = False,
        # with_mask_refine
        mask_refine_net: Optional[bool] = False,
        mask_refine_net_variant: Optional[bool] = False,
        mask_refine_net_variant_with_audio: Optional[bool] = False,
        hed_detector: Optional[torch.nn.Module] = None,
        ref_condition: Optional[Image.Image] = None,
        pose_detector: Optional[torch.nn.Module] = None,
        mask_refine_type4: Optional[bool] = False,
        mask_thr: Optional[float] = 0.2,
        return_pre_mask: Optional[bool] = False,
        constant_precision: Optional[bool] = False,
        # has_ref
        has_ref_img: Optional[Image.Image] = None,
        add_len: Optional[int] = None,
        # first_frame_keep
        keep_first_frame: Optional[bool] = False,
    ):
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)
        
        
        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        # import pdb; pdb.set_trace()
        
        
        # audio_proj_split_accm, audio_context_lens_accm = split_tensor_with_padding(fea_accm, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        # audio_proj_split_music, audio_context_lens_music = split_tensor_with_padding(fea_music, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        if (not audio_embed_s2v_not_wav):
            with torch.no_grad():
                fea_vocal = self.wav2vec(vocal_audio_tensor.to(self.device)).last_hidden_state
                # fea_accm = self.wav2vec(accm_audio_tensor.to(self.device)).last_hidden_state
                # fea_music = self.wav2vec(music_audio_tensor.to(self.device)).last_hidden_state
            pos_idx_ranges = split_audio_sequence(fea_vocal.size(1), num_frames=81)
            audio_proj_split_vocal, audio_context_lens_vocal = split_tensor_with_padding(fea_vocal, pos_idx_ranges, expand_length=4)  # [b,21,9+8,768]
        else:
            audio_proj_split_vocal = None
        
        inputs_shared = {
            "input_image": input_image,
            "end_image": end_image,
            "input_video": input_video, "denoising_strength": denoising_strength,
            "control_video": control_video, "reference_image": reference_image,
            "camera_control_direction": camera_control_direction, "camera_control_speed": camera_control_speed, "camera_control_origin": camera_control_origin,
            "vace_video": vace_video, "vace_video_mask": vace_video_mask, "vace_reference_image": vace_reference_image, "vace_scale": vace_scale,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "vocal_audio_tensor": audio_proj_split_vocal,
            # "accm_audio_tensor": audio_proj_split_accm,
            # "music_audio_tensor": audio_proj_split_music,
            "motion_bucket_id": motion_bucket_id,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size, "sliding_window_stride": sliding_window_stride,
            "instance_mask_audioattn": instance_mask_audioattn,
            # "instance_mask": instance_mask,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        # import pdb; pdb.set_trace()
        if (self.dit.masktype_adain or mask_refine_net or mask_refine_net_variant or mask_refine_net_variant_with_audio):
            mask_type_adain = torch.tensor(mask_type_adain)
            mask_type_adain = mask_type_adain.view(-1, 1).to(self.device, dtype=self.torch_dtype)
            inputs_shared['mask_type_adain'] = mask_type_adain
        
        if (hed_detector is not None):
            first_hed = ImageOps.grayscale(input_video_ori[0][0])
            first_hed = np.array(first_hed, copy=True)
            first_hed = torch.from_numpy(first_hed).unsqueeze(0).unsqueeze(0).float().to(self.device)
        if (pose_detector is not None):
            first_pose = np.array(input_video_ori[0][0]) # RGB
            first_pose = cv2.cvtColor(first_pose, cv2.COLOR_RGB2BGR) # BGR
            
        # import pdb; pdb.set_trace()
        if (ref_condition is not None):
            ref_img = self.preprocess_image(ref_condition)
            ref_img = ref_img.unsqueeze(0).permute(0,2,1,3,4)
            hed_latent = self.vae.encode(ref_img, device=self.device)
            torch.cuda.empty_cache()
            
        if (has_ref_img is not None):
            ref_img = self.preprocess_image(has_ref_img)
            ref_img = ref_img.unsqueeze(0).permute(0,2,1,3,4)
            hed_latent_ref = self.vae.encode(ref_img, device=self.device)
            torch.cuda.empty_cache()
            
            inputs_shared["hed_latent"] = hed_latent_ref
            inputs_shared["has_ref_img"] = True
            
                
        # import pdb; pdb.set_trace()
        if instance_mask_list is not None:
            self.load_models_to_device(["vae"])
            ori_video_ds_list = []
            for input_video_o in input_video_ori:
                ori_video = self.preprocess_video(input_video_o)
                ori_video_ds = self.vae.encode(ori_video, device=self.device, tiled=False, tile_size=False, tile_stride=False).to(dtype=self.torch_dtype, device=self.device)
                ori_video_ds_list.append(ori_video_ds)
            if (keep_first_frame):
                # import pdb; pdb.set_trace()
                first_frame = self.preprocess_image(input_video_ori[0][0])
                first_frame = first_frame.unsqueeze(0).permute(0,2,1,3,4)
                first_frame_ds = self.vae.encode(first_frame, device=self.device)
                latent_frame_mask[0][0] = False
                
        # import pdb; pdb.set_trace()
        inputs_shared_ori = copy.deepcopy(inputs_shared)
        inputs_posi_ori = copy.deepcopy(inputs_posi)
        inputs_nega_ori = copy.deepcopy(inputs_nega)
        
        # if (audio_embed_s2v is not None):
            # audio_embed_s2v_list = [audio_embed_s2v[:, :81].to(self.device, dtype=self.torch_dtype), audio_embed_s2v[:, 80:].to(self.device, dtype=self.torch_dtype)]
            # inputs_shared['audio_embed_s2v'] = audio_embed_s2v.to(self.device, dtype=self.torch_dtype)
        # import pdb; pdb.set_trace()    
        # Denoise
        video_out_sum = []
        # latent_frame_mask = None
        # import pdb; pdb.set_trace()
        for ii in range(len(ori_video_ds_list)):
            inputs_shared = copy.deepcopy(inputs_shared_ori)
            inputs_posi = copy.deepcopy(inputs_posi_ori)
            inputs_nega = copy.deepcopy(inputs_nega_ori)
            instance_mask = instance_mask_list[ii]
            inputs_shared["instance_mask"] = instance_mask
            inputs_shared['audio_embed_s2v'] = audio_embed_s2v[ii].to(self.device, dtype=self.torch_dtype)
            inputs_shared['mask_type_adain'] = mask_type_adain
            
            if (instance_mask_ori_list is not None):
                instance_mask_ori = instance_mask_ori_list[ii]
            
            
            if (hed_detector is not None):
                first_hed_1 = hed_detector(first_hed)
                first_hed_1 = first_hed_1 * instance_mask_ori[:,:,0]
                # first_hed_1 = first_hed_1 * instance_mask[:,:,0]
                first_hed_1 = first_hed_1.unsqueeze(2)
                first_hed_1 = (first_hed_1 / 255.0) * 2.0 - 1.0
                hed_latent = self.vae.encode(first_hed_1, device=self.device)
                inputs_shared["hed_latent"] = hed_latent
            if (pose_detector is not None):
                first_frame_pose = pose_detector(first_pose)
                
                
                first_frame_mask = instance_mask_ori[0][0][0].clone()
                first_frame_mask = first_frame_mask.cpu().float().numpy()
                
                first_frame_pose = first_frame_pose * first_frame_mask[..., None]
                
                first_frame_pose = torch.from_numpy(first_frame_pose).permute(2,0,1).to(self.device, dtype=self.torch_dtype)
                first_frame_pose = first_frame_pose.unsqueeze(0).unsqueeze(0).permute(0,2,1,3,4)
                first_frame_pose = (first_frame_pose / 255.0) * 2.0 - 1.0
                
                hed_latent = self.vae.encode(first_frame_pose, device=self.device)
                
                inputs_shared["hed_latent"] = hed_latent
                
                
                

            ori_video_ds = ori_video_ds_list[ii]
            # import pdb; pdb.set_trace()
            if latent_frame_mask is not None and ref_condition is None and (not torch.all(latent_frame_mask).item()):
                inputs_shared["latent_frame_mask"] = latent_frame_mask
                ori_video_ds[:,:, 0:1] = first_frame_ds
                
                # inputs["latents"] = torch.cat([inputs["latents"], instance_mask_tmp], dim = 1)
                
            
                
            
            self.load_models_to_device(self.in_iteration_models)
            
            models = {name: getattr(self, name) for name in self.in_iteration_models}
            # import pdb; pdb.set_trace()
            instance_mask_pre = instance_mask.clone()
            
            for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
                # Switch DiT if necessary
                if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                    self.load_models_to_device(self.in_iteration_models_2)
                    models["dit"] = self.dit2
                if instance_mask is not None:
                    inputs_shared["latents"] = inputs_shared["latents"] * instance_mask + ori_video_ds * (1 - instance_mask)
                    if (latent_frame_mask is not None and ref_condition is None and not torch.all(latent_frame_mask).item()):
                        inputs_shared["latents"][:, :, 0:1] = first_frame_ds
                    if (ref_condition is not None):
                        instance_mask = instance_mask_pre.clone()
                        if (latent_frame_mask is None):
                            latent_frame_mask = torch.ones(21, dtype=torch.bool)
                        # latent_frame_mask[0] = False
                            latent_frame_mask = latent_frame_mask.unsqueeze(0).to(device=self.device)
                        
                        inputs_shared["hed_latent"] = hed_latent
                        # latent_frame_mask[:] = True
                        inputs_shared["latent_frame_mask"] = torch.cat([torch.zeros_like(latent_frame_mask[:, :1]), latent_frame_mask], dim=1)
                        inputs_shared["latents"] = torch.cat([inputs_shared["hed_latent"], inputs_shared["latents"]], dim=2)
                        # instance_mask = torch.cat([torch.zeros_like(instance_mask[:, :1]), instance_mask], dim=2)
                        instance_mask_tmp = instance_mask.clone()
                        instance_mask_tmp = torch.cat([torch.zeros_like(instance_mask_tmp[:, :, : 1]), instance_mask_tmp], dim=2)
                        inputs_shared["instance_mask"] = instance_mask_tmp
                        inputs_shared["latents"] = torch.cat([inputs_shared["latents"] , instance_mask_tmp], dim = 1)
                    elif (has_ref_img is not None):
                        # import pdb; pdb.set_trace()
                        # instance_mask = instance_mask_pre.clone()
                        # latent_frame_mask = torch.ones(21, dtype=torch.bool)
                        # latent_frame_mask[0] = False
                        # latent_frame_mask = latent_frame_mask.unsqueeze(0).to(device=self.device)
                        
                        # inputs_shared["hed_latent"] = hed_latent
                        # latent_frame_mask[:] = True
                        inputs_shared["latent_frame_mask"] = torch.cat([torch.zeros_like(latent_frame_mask[:, :1]), latent_frame_mask], dim=1)
                        inputs_shared["latents"] = torch.cat([inputs_shared["hed_latent"], inputs_shared["latents"]], dim=2)

                        instance_mask_tmp = instance_mask.clone()
                        instance_mask_tmp = torch.cat([torch.zeros_like(instance_mask_tmp[:, :, : 1]), instance_mask_tmp], dim=2)
                        inputs_shared["instance_mask"] = instance_mask_tmp
                        inputs_shared["latents"] = torch.cat([inputs_shared["latents"] , instance_mask_tmp], dim = 1)
                        
                    else:
                        inputs_shared["latents"] = torch.cat([inputs_shared["latents"] , instance_mask], dim = 1)
                
                # Timestep
                timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
                
                # Inference
                if (self.dit.predict_mask or mask_refine_net or mask_refine_net_variant or mask_refine_net_variant_with_audio or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
                    noise_pred_posi, mask_pred = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
                else:
                    noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)

                
                # mask_pred_cfg = mask_pred.clone()

                if cfg_scale != 1.0:
                    if cfg_merge:
                        noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                    else:
                        if (self.dit.predict_mask or mask_refine_net or mask_refine_net_variant or mask_refine_net_variant_with_audio or self.dit.mask_refine_net_variant_with_audio_inject_multi_layers):
                            noise_pred_nega, mask_pred = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                        else:
                            noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                    noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
                else:
                    noise_pred = noise_pred_posi
                    
                if instance_mask is not None:
                    inputs_shared["latents"] = inputs_shared["latents"][:, :-1]
                # Scheduler
                inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])
                if (ref_condition is not None):
                    inputs_shared["latents"] = inputs_shared["latents"][:,:,1:]
                if (has_ref_img is not None):
                    inputs_shared["latents"] = inputs_shared["latents"][:,:,1:]
                if "first_frame_latents" in inputs_shared:
                    inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]
                    
                    
                # if (progress_id == 0):
                #     thr = mask_thr
                #     result = binarize_instance_mask(mask_pred_cfg, instance_mask, threshold=thr, postprocess_kernel=3)
                #     instance_mask = result["binary"].clone()
                #     if (not constant_precision):
                #         inputs_shared['mask_type_adain'][:] = 1
                #     inputs_shared["instance_mask"] = result["binary"].clone()
                # else:
                # import pdb; pdb.set_trace()
                # thr = 0.0001

                # result = binarize_instance_mask(mask_pred_cfg, instance_mask, threshold=thr, postprocess_kernel=3)
                # instance_mask = result["binary"].clone()
                # inputs_shared["instance_mask"] = result["binary"].clone()
                    
            
            self.load_models_to_device(['vae'])
            video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            
            # import pdb; pdb.set_trace()
            if (ii == len(ori_video_ds_list) - 2 and add_len is not None and add_len != 0):
                if (len(video_out_sum) == 0):
                    video_out_sum.append(video[:, :, : -add_len])
                else:
                    video_out_sum.append(video[:, :, 1 : -add_len])
            elif (len(video_out_sum) == 0):
                video_out_sum.append(video)
            else:
                video_out_sum.append(video[:, :, 1:])
            latent_frame_mask = torch.ones(21, dtype=torch.bool)
            latent_frame_mask[0] = False
            latent_frame_mask = latent_frame_mask.unsqueeze(0).to(device=self.device)
            # import pdb; pdb.set_trace()
            if (ii == len(ori_video_ds_list) - 2 and add_len is not None and add_len != 0):
                
                first_frame = video[:, :,[-1 - add_len]]
            else:
                first_frame = video[:, :, -1:]
            
            
            if (hed_detector is not None):
                first_frame_tmp = first_frame[0, :, 0].float().cpu().permute(1,2,0).numpy()
                first_frame_tmp = (first_frame_tmp + 1.0) / 2. * 255.0
                first_frame_tmp = first_frame_tmp.astype(np.uint8)
                first_frame_tmp_1 = Image.fromarray(first_frame_tmp)
                first_frame_tmp_1 = ImageOps.grayscale(first_frame_tmp_1)
                first_frame_tmp_1 = np.array(first_frame_tmp_1, copy=True)
                first_hed = torch.from_numpy(first_frame_tmp_1).unsqueeze(0).unsqueeze(0).float().to(self.device)
            
            if (pose_detector is not None):
                first_frame_tmp = first_frame[0, :, 0].float().cpu().permute(1,2,0).numpy()
                first_frame_tmp = (first_frame_tmp + 1.0) / 2. * 255.0
                first_frame_tmp = first_frame_tmp.astype(np.uint8)
                first_frame_tmp_1 = Image.fromarray(first_frame_tmp)
                first_pose = cv2.cvtColor(np.array(first_frame_tmp_1), cv2.COLOR_RGB2BGR)
                
                

            first_frame_ds = self.vae.encode(first_frame, device=self.device, tiled=False, tile_size=False, tile_stride=False).to(dtype=self.torch_dtype, device=self.device)
            

        if (return_tensor):
            self.load_models_to_device([])
            video_1 = torch.cat(video_out_sum, dim = 2)
            if (return_pre_mask):
                return video_1, instance_mask

            return video_1
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])

        return video
    
    



class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}



class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames", "seed", "rand_device", "vace_reference_image"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device, vace_reference_image):
        length = (num_frames - 1) // 4 + 1
        if vace_reference_image is not None:
            length += 1
        shape = (1, pipe.vae.model.z_dim, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        if vace_reference_image is not None:
            noise = torch.concat((noise[:, :, -1:], noise[:, :, :-1]), dim=2)
        return {"noise": noise}
    


class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_video", "noise", "tiled", "tile_size", "tile_stride", "vace_reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_video, noise, tiled, tile_size, tile_stride, vace_reference_image):
        if input_video is None:
            return {"latents": noise}
        # start_time = time.time()
        pipe.load_models_to_device(["vae"])
        input_video = pipe.preprocess_video(input_video)
        input_latents = pipe.vae.encode(input_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        if vace_reference_image is not None:
            vace_reference_image = pipe.preprocess_video([vace_reference_image])
            vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
            input_latents = torch.concat([vace_reference_latents, input_latents], dim=2)
        # end_time = time.time()
        # print(f"Input video embedding time: {end_time - start_time:.2f} seconds")
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
            # return {"input_video_tensor": input_video, "latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents}
            # return {"input_video_tensor": input_video, "latents": latents}
        
# class WanVideoUnit_InputMaskEmbedder(PipelineUnit):
#     def __init__(self):
#         super().__init__(
#             input_params=("instance_mask", )
#         )

#     def process(self, pipe: WanVideoPipeline, instance_mask):

#         instance_mask = pipe.preprocess_video(instance_mask)
        
#         return {"instance_mask": instance_mask}



class WanVideoUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt", "positive": "positive"},
            input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
            onload_model_names=("text_encoder",)
        )

    def process(self, pipe: WanVideoPipeline, prompt, positive) -> dict:
        # start_time = time.time()
        pipe.load_models_to_device(self.onload_model_names)
        prompt_emb = pipe.prompter.encode_prompt(prompt, positive=positive, device=pipe.device)
        # end_time = time.time()
        # print(f"Prompt embedding time: {end_time - start_time:.2f} seconds")
        return {"context": prompt_emb}



class WanVideoUnit_ImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("image_encoder", "vae")
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or pipe.image_encoder is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        clip_context = pipe.image_encoder.encode_image([image])
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            if pipe.dit.has_image_pos_emb:
                clip_context = torch.concat([clip_context, pipe.image_encoder.encode_image([end_image])], dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]
        
        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context, "y": y}


class WanVideoUnit_ImageEmbedderCLIP(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "height", "width"),
            onload_model_names=("image_encoder",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, height, width):
        if input_image is None or pipe.image_encoder is None or not pipe.dit.require_clip_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        clip_context = pipe.image_encoder.encode_image([image])
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            if pipe.dit.has_image_pos_emb:
                clip_context = torch.concat([clip_context, pipe.image_encoder.encode_image([end_image])], dim=1)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context}
    


class WanVideoUnit_ImageEmbedderVAE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.require_vae_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]
        
        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"y": y}



class WanVideoUnit_ImageEmbedderFused(PipelineUnit):
    """
    Encode input image to latents using VAE. This unit is for Wan-AI/Wan2.2-TI2V-5B.
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "latents", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, latents, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.fuse_vae_embedding_in_latents:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).transpose(0, 1)
        z = pipe.vae.encode([image], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        latents[:, :, 0: 1] = z
        return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z}




 
class WanVideoUnit_FunControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("control_video", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride", "clip_feature", "y", "latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, control_video, num_frames, height, width, tiled, tile_size, tile_stride, clip_feature, y, latents):
        if control_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        control_video = pipe.preprocess_video(control_video)
        control_latents = pipe.vae.encode(control_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        control_latents = control_latents.to(dtype=pipe.torch_dtype, device=pipe.device)
        y_dim = pipe.dit.in_dim-control_latents.shape[1]-latents.shape[1]
        if clip_feature is None or y is None:
            clip_feature = torch.zeros((1, 257, 1280), dtype=pipe.torch_dtype, device=pipe.device)
            y = torch.zeros((1, y_dim, (num_frames - 1) // 4 + 1, height//8, width//8), dtype=pipe.torch_dtype, device=pipe.device)
        else:
            y = y[:, -y_dim:]
        y = torch.concat([control_latents, y], dim=1)
        return {"clip_feature": clip_feature, "y": y}
    


class WanVideoUnit_FunReference(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("reference_image", "height", "width", "reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, reference_image, height, width):
        if reference_image is None:
            return {}
        pipe.load_models_to_device(["vae"])
        reference_image = reference_image.resize((width, height))
        reference_latents = pipe.preprocess_video([reference_image])
        reference_latents = pipe.vae.encode(reference_latents, device=pipe.device)
        if pipe.image_encoder is None:
            return {"reference_latents": reference_latents}
        clip_feature = pipe.preprocess_image(reference_image)
        clip_feature = pipe.image_encoder.encode_image([clip_feature])
        return {"reference_latents": reference_latents, "clip_feature": clip_feature}



class WanVideoUnit_FunCameraControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames", "camera_control_direction", "camera_control_speed", "camera_control_origin", "latents", "input_image", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, camera_control_direction, camera_control_speed, camera_control_origin, latents, input_image, tiled, tile_size, tile_stride):
        if camera_control_direction is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        camera_control_plucker_embedding = pipe.dit.control_adapter.process_camera_coordinates(
            camera_control_direction, num_frames, height, width, camera_control_speed, camera_control_origin)
        
        control_camera_video = camera_control_plucker_embedding[:num_frames].permute([3, 0, 1, 2]).unsqueeze(0)
        control_camera_latents = torch.concat(
            [
                torch.repeat_interleave(control_camera_video[:, :, 0:1], repeats=4, dim=2),
                control_camera_video[:, :, 1:]
            ], dim=2
        ).transpose(1, 2)
        b, f, c, h, w = control_camera_latents.shape
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, 4, c, h, w).transpose(2, 3)
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, c * 4, h, w).transpose(1, 2)
        control_camera_latents_input = control_camera_latents.to(device=pipe.device, dtype=pipe.torch_dtype)
        
        input_image = input_image.resize((width, height))
        input_latents = pipe.preprocess_video([input_image])
        input_latents = pipe.vae.encode(input_latents, device=pipe.device)
        y = torch.zeros_like(latents).to(pipe.device)
        y[:, :, :1] = input_latents
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)

        if y.shape[1] != pipe.dit.in_dim - latents.shape[1]:
            image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)
            y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
            msk[:, 1:] = 0
            msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
            msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
            msk = msk.transpose(1, 2)[0]
            y = torch.cat([msk,y])
            y = y.unsqueeze(0)
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"control_camera_latents_input": control_camera_latents_input, "y": y}



class WanVideoUnit_SpeedControl(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("motion_bucket_id",))

    def process(self, pipe: WanVideoPipeline, motion_bucket_id):
        if motion_bucket_id is None:
            return {}
        motion_bucket_id = torch.Tensor((motion_bucket_id,)).to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"motion_bucket_id": motion_bucket_id}



class WanVideoUnit_VACE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("vace_video", "vace_video_mask", "vace_reference_image", "vace_scale", "height", "width", "num_frames", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(
        self,
        pipe: WanVideoPipeline,
        vace_video, vace_video_mask, vace_reference_image, vace_scale,
        height, width, num_frames,
        tiled, tile_size, tile_stride
    ):
        if vace_video is not None or vace_video_mask is not None or vace_reference_image is not None:
            pipe.load_models_to_device(["vae"])
            if vace_video is None:
                vace_video = torch.zeros((1, 3, num_frames, height, width), dtype=pipe.torch_dtype, device=pipe.device)
            else:
                vace_video = pipe.preprocess_video(vace_video)
            
            if vace_video_mask is None:
                vace_video_mask = torch.ones_like(vace_video)
            else:
                vace_video_mask = pipe.preprocess_video(vace_video_mask, min_value=0, max_value=1)
            # import pdb; pdb.set_trace()
            vace_video[vace_video_mask > 0.0001] = 0.
            vace_video_mask[vace_video_mask > 0.0001] = 1
            # import pdb; pdb.set_trace()
            inactive = vace_video * (1 - vace_video_mask) + 0 * vace_video_mask
            reactive = vace_video * vace_video_mask + 0 * (1 - vace_video_mask)
            inactive = pipe.vae.encode(inactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            reactive = pipe.vae.encode(reactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            vace_video_latents = torch.concat((inactive, reactive), dim=1)
            
            vace_mask_latents = rearrange(vace_video_mask[0,0], "T (H P) (W Q) -> 1 (P Q) T H W", P=8, Q=8)
            vace_mask_latents = torch.nn.functional.interpolate(vace_mask_latents, size=((vace_mask_latents.shape[2] + 3) // 4, vace_mask_latents.shape[3], vace_mask_latents.shape[4]), mode='nearest-exact')
            
            if vace_reference_image is None:
                pass
            else:
                vace_reference_image = pipe.preprocess_video([vace_reference_image])
                vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
                vace_reference_latents = torch.concat((vace_reference_latents, torch.zeros_like(vace_reference_latents)), dim=1)
                vace_video_latents = torch.concat((vace_reference_latents, vace_video_latents), dim=2)
                vace_mask_latents = torch.concat((torch.zeros_like(vace_mask_latents[:, :, :1]), vace_mask_latents), dim=2)
            
            vace_context = torch.concat((vace_video_latents, vace_mask_latents), dim=1)
            return {"vace_context": vace_context, "vace_scale": vace_scale}
        else:
            return {"vace_context": None, "vace_scale": vace_scale}



class WanVideoUnit_UnifiedSequenceParallel(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=())

    def process(self, pipe: WanVideoPipeline):
        if hasattr(pipe, "use_unified_sequence_parallel"):
            if pipe.use_unified_sequence_parallel:
                return {"use_unified_sequence_parallel": True}
        return {}



class WanVideoUnit_TeaCache(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
            input_params_nega={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
        )

    def process(self, pipe: WanVideoPipeline, num_inference_steps, tea_cache_l1_thresh, tea_cache_model_id):
        if tea_cache_l1_thresh is None:
            return {}
        return {"tea_cache": TeaCache(num_inference_steps, rel_l1_thresh=tea_cache_l1_thresh, model_id=tea_cache_model_id)}



class WanVideoUnit_CfgMerger(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)
        self.concat_tensor_names = ["context", "clip_feature", "y", "reference_latents"]

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if not inputs_shared["cfg_merge"]:
            return inputs_shared, inputs_posi, inputs_nega
        for name in self.concat_tensor_names:
            tensor_posi = inputs_posi.get(name)
            tensor_nega = inputs_nega.get(name)
            tensor_shared = inputs_shared.get(name)
            if tensor_posi is not None and tensor_nega is not None:
                inputs_shared[name] = torch.concat((tensor_posi, tensor_nega), dim=0)
            elif tensor_shared is not None:
                inputs_shared[name] = torch.concat((tensor_shared, tensor_shared), dim=0)
        inputs_posi.clear()
        inputs_nega.clear()
        return inputs_shared, inputs_posi, inputs_nega



class TeaCache:
    def __init__(self, num_inference_steps, rel_l1_thresh, model_id):
        self.num_inference_steps = num_inference_steps
        self.step = 0
        self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = None
        self.rel_l1_thresh = rel_l1_thresh
        self.previous_residual = None
        self.previous_hidden_states = None
        
        self.coefficients_dict = {
            "Wan2.1-T2V-1.3B": [-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02],
            "Wan2.1-T2V-14B": [-3.03318725e+05, 4.90537029e+04, -2.65530556e+03, 5.87365115e+01, -3.15583525e-01],
            "Wan2.1-I2V-14B-480P": [2.57151496e+05, -3.54229917e+04,  1.40286849e+03, -1.35890334e+01, 1.32517977e-01],
            "Wan2.1-I2V-14B-720P": [ 8.10705460e+03,  2.13393892e+03, -3.72934672e+02,  1.66203073e+01, -4.17769401e-02],
        }
        if model_id not in self.coefficients_dict:
            supported_model_ids = ", ".join([i for i in self.coefficients_dict])
            raise ValueError(f"{model_id} is not a supported TeaCache model id. Please choose a valid model id in ({supported_model_ids}).")
        self.coefficients = self.coefficients_dict[model_id]

    def check(self, dit: WanModel, x, t_mod):
        modulated_inp = t_mod.clone()
        if self.step == 0 or self.step == self.num_inference_steps - 1:
            should_calc = True
            self.accumulated_rel_l1_distance = 0
        else:
            coefficients = self.coefficients
            rescale_func = np.poly1d(coefficients)
            self.accumulated_rel_l1_distance += rescale_func(((modulated_inp-self.previous_modulated_input).abs().mean() / self.previous_modulated_input.abs().mean()).cpu().item())
            if self.accumulated_rel_l1_distance < self.rel_l1_thresh:
                should_calc = False
            else:
                should_calc = True
                self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = modulated_inp
        self.step += 1
        if self.step == self.num_inference_steps:
            self.step = 0
        if should_calc:
            self.previous_hidden_states = x.clone()
        return not should_calc

    def store(self, hidden_states):
        self.previous_residual = hidden_states - self.previous_hidden_states
        self.previous_hidden_states = None

    def update(self, hidden_states):
        hidden_states = hidden_states + self.previous_residual
        return hidden_states



class TemporalTiler_BCTHW:
    def __init__(self):
        pass

    def build_1d_mask(self, length, left_bound, right_bound, border_width):
        x = torch.ones((length,))
        if border_width == 0:
            return x
        
        shift = 0.5
        if not left_bound:
            x[:border_width] = (torch.arange(border_width) + shift) / border_width
        if not right_bound:
            x[-border_width:] = torch.flip((torch.arange(border_width) + shift) / border_width, dims=(0,))
        return x

    def build_mask(self, data, is_bound, border_width):
        _, _, T, _, _ = data.shape
        t = self.build_1d_mask(T, is_bound[0], is_bound[1], border_width[0])
        mask = repeat(t, "T -> 1 1 T 1 1")
        return mask
    
    def run(self, model_fn, sliding_window_size, sliding_window_stride, computation_device, computation_dtype, model_kwargs, tensor_names, batch_size=None):
        tensor_names = [tensor_name for tensor_name in tensor_names if model_kwargs.get(tensor_name) is not None]
        tensor_dict = {tensor_name: model_kwargs[tensor_name] for tensor_name in tensor_names}
        B, C, T, H, W = tensor_dict[tensor_names[0]].shape
        if batch_size is not None:
            B *= batch_size
        data_device, data_dtype = tensor_dict[tensor_names[0]].device, tensor_dict[tensor_names[0]].dtype
        value = torch.zeros((B, C, T, H, W), device=data_device, dtype=data_dtype)
        weight = torch.zeros((1, 1, T, 1, 1), device=data_device, dtype=data_dtype)
        for t in range(0, T, sliding_window_stride):
            if t - sliding_window_stride >= 0 and t - sliding_window_stride + sliding_window_size >= T:
                continue
            t_ = min(t + sliding_window_size, T)
            model_kwargs.update({
                tensor_name: tensor_dict[tensor_name][:, :, t: t_:, :].to(device=computation_device, dtype=computation_dtype) \
                    for tensor_name in tensor_names
            })
            model_output = model_fn(**model_kwargs).to(device=data_device, dtype=data_dtype)
            mask = self.build_mask(
                model_output,
                is_bound=(t == 0, t_ == T),
                border_width=(sliding_window_size - sliding_window_stride,)
            ).to(device=data_device, dtype=data_dtype)
            value[:, :, t: t_, :, :] += model_output * mask
            weight[:, :, t: t_, :, :] += mask
        value /= weight
        model_kwargs.update(tensor_dict)
        return value



def focal_loss_with_logits(inputs, targets, alpha=0.25, gamma=2.0, reduction="mean", mask_loss = None):
    """
    Focal Loss, 适用于 mask 预测 (二分类)
    inputs: [B, ...], logits (未经过sigmoid)
    targets: [B, ...], 0/1
    """
    bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    prob = torch.sigmoid(inputs)
    pt = prob * targets + (1 - prob) * (1 - targets)
    
    focal_weight = (alpha * targets + (1 - alpha) * (1 - targets)) * (1 - pt) ** gamma
    loss = focal_weight * bce_loss
    
    if (mask_loss is not None):
        loss = loss * mask_loss
    
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        return loss
    
# ---------------------------
# 1. Binary Cross Entropy Loss (with logits)
# ---------------------------
def bce_loss_with_logits(inputs, targets, reduction="mean"):
    """
    Binary Cross Entropy Loss with logits (stable version)
    inputs: [B, ...] raw logits
    targets: [B, ...] binary {0,1}
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction=reduction)
    return loss

# ---------------------------
# 2. Dice Loss (soft version)
# ---------------------------
def dice_loss_with_logits(inputs, targets, smooth=1.0, reduction="mean", mode="vanilla"):
    """
    Dice Loss with different variants: vanilla / log / log-cosh.
    
    Args:
        inputs: [B, ...] raw logits
        targets: [B, ...] binary {0,1}
        smooth: smoothing factor for stability
        reduction: "mean" | "sum" | "none"
        mode: "vanilla" | "log" | "log-cosh"
    """
    probs = torch.sigmoid(inputs)
    dims = tuple(range(1, targets.dim()))  # reduce over all dims except batch
    
    intersection = (probs * targets).sum(dim=dims)
    union = probs.sum(dim=dims) + targets.sum(dim=dims)
    
    dice = (2.0 * intersection + smooth) / (union + smooth)  # [B]
    # dice = dice.clamp(min=1e-6, max=1.0)  # 防止 log 出 nan
    
    if mode == "vanilla":
        # 最经典的形式，收敛速度快。
        # 适合：数据量大、batch 正常（>16）、想要快速收敛的情况。
        loss = 1.0 - dice
    elif mode == "log":
        # 会放大小差异（Dice=0.9 时 loss 还比较大），推动模型优化到更高精度。
        # 适合：后期精细优化，或者你特别在意 mask 边界和细节。
        dice = dice.clamp(min=1e-6, max=1.0)  # 防止 log 出 nan
        loss = -torch.log(dice)
    elif mode == "log-cosh":
        # 相当于给 vanilla 版做了一个平滑，梯度在低/高 Dice 区域更温和。
        # 适合：batch 小（甚至 1-4）、mask 类别复杂（人/车/动物/小物体混合）、训练不稳定的情况。
        loss = torch.log(torch.cosh(1.0 - dice))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        return loss

def model_fn_wan_video(
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None,
    vace: VaceWanModel = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    reference_latents = None,
    vace_context = None,
    vace_scale = 1.0,
    tea_cache: TeaCache = None,
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None,
    vocal_audio_tensor: Optional[torch.Tensor] = None,
    accm_audio_tensor: Optional[torch.Tensor] = None,
    music_audio_tensor: Optional[torch.Tensor] = None,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None,
    fuse_vae_embedding_in_latents: bool = False,
    **kwargs,
):
    if sliding_window_size is not None and sliding_window_stride is not None:
        model_kwargs = dict(
            dit=dit,
            motion_controller=motion_controller,
            vace=vace,
            latents=latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            vace_context=vace_context,
            vace_scale=vace_scale,
            tea_cache=tea_cache,
            use_unified_sequence_parallel=use_unified_sequence_parallel,
            motion_bucket_id=motion_bucket_id,
        )
        return TemporalTiler_BCTHW().run(
            model_fn_wan_video,
            sliding_window_size, sliding_window_stride,
            latents.device, latents.dtype,
            model_kwargs=model_kwargs,
            tensor_names=["latents", "y"],
            batch_size=2 if cfg_merge else 1
        )
        
    # import pdb; pdb.set_trace()
    if ("audio_embed_s2v" in kwargs):
        return model_fn_wans2v(
            dit=dit,
            latents=latents,
            timestep=timestep,
            context=context,
            # audio_embeds=audio_embeds,
            # motion_latents=motion_latents,
            # s2v_pose_latents=s2v_pose_latents,
            # drop_motion_frames=drop_motion_frames,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_unified_sequence_parallel=use_unified_sequence_parallel,
            **kwargs,
        )
        
    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)
    # import pdb; pdb.set_trace()
    
    # audio_emb_vocal = dit.audio_proj(vocal_audio_tensor.to(latents.dtype))
    audio_emb_vocal = None
    
    
    # audio_emb_accm = dit.audio_proj_effect(accm_audio_tensor.to(latents.dtype))
    # audio_emb_music = dit.audio_proj_music(music_audio_tensor.to(latents.dtype))
    # audio_emb_music = None
    # import pdb; pdb.set_trace()
    # Timestep
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        timestep = torch.concat([
            torch.zeros((1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device),
            torch.ones((latents.shape[2] - 1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device) * timestep
        ]).flatten()
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in t_chunks]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    
    # Motion Controller
    if motion_bucket_id is not None and motion_controller is not None:
        t_mod = t_mod + motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))
    # import pdb; pdb.set_trace()
    if (dit.masktype_adain):
        if dit.seperated_timestep and fuse_vae_embedding_in_latents:
            exit(0)
        mask_type_adain = kwargs["mask_type_adain"]
        mask_type_adain = dit.masktype_embedding(mask_type_adain)
        mask_type_adain = dit.masktype_embedding_projection(mask_type_adain).unflatten(1, (6, dit.dim))
        t_mod = t_mod + mask_type_adain
    if (dit.mask_refine_net):
        mask_type_adain_reine = kwargs["mask_type_adain"]
        mask_type_adain_reine_1 = dit.masktype_embedding_refine(mask_type_adain_reine)
        mask_type_adain_reine = dit.masktype_embedding_projection_refine(mask_type_adain_reine_1).unflatten(1, (6, dit.out_dim))

    context = dit.text_embedding(context)

    x = latents
    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    # Image Embedding
    if y is not None and dit.require_vae_embedding:
        x = torch.cat([x, y], dim=1)
    if clip_feature is not None and dit.require_clip_embedding:
        clip_embdding = dit.img_emb(clip_feature)
        context = torch.cat([clip_embdding, context], dim=1)
    
    # Add camera control
    x, (f, h, w) = dit.patchify(x, control_camera_latents_input)

    
    # Reference image
    if reference_latents is not None:
        if len(reference_latents.shape) == 5:
            reference_latents = reference_latents[:, :, 0]
        reference_latents = dit.ref_conv(reference_latents).flatten(2).transpose(1, 2)
        x = torch.concat([reference_latents, x], dim=1)
        f += 1
    
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
    
    # TeaCache
    if tea_cache is not None:
        tea_cache_update = tea_cache.check(dit, x, t_mod)
    else:
        tea_cache_update = False
        
    if vace_context is not None:
        vace_hints = vace(x, vace_context, context, t_mod, freqs)
    
    # import pdb; pdb.set_trace()
    if ("instance_mask_audioattn" in kwargs and kwargs["instance_mask_audioattn"]):
        audio_attn_mask = kwargs["instance_mask"]
    else:
        audio_attn_mask = None
        
    # blocks
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in chunks]
            x = chunks[get_sequence_parallel_rank()]
    if tea_cache_update:
        x = tea_cache.update(x)
    else:
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward
        
        for block_id, block in enumerate(dit.blocks):
            if use_gradient_checkpointing_offload:
                with torch.autograd.graph.save_on_cpu():
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, context, t_mod, freqs, audio_emb_vocal, audio_attn_mask,
                        use_reentrant=False,
                        
                    )
            elif use_gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, context, t_mod, freqs, audio_emb_vocal, audio_attn_mask,
                    use_reentrant=False,
                )
            else:
                x = block(x, context, t_mod, freqs, audio_emb_vocal=audio_emb_vocal, audio_attn_mask=audio_attn_mask)
            if vace_context is not None and block_id in vace.vace_layers_mapping:
                current_vace_hint = vace_hints[vace.vace_layers_mapping[block_id]]
                if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
                    current_vace_hint = torch.chunk(current_vace_hint, get_sequence_parallel_world_size(), dim=1)[get_sequence_parallel_rank()]
                    current_vace_hint = torch.nn.functional.pad(current_vace_hint, (0, 0, 0, chunks[0].shape[1] - current_vace_hint.shape[1]), value=0)
                x = x + current_vace_hint * vace_scale
        if tea_cache is not None:
            tea_cache.store(x)
    # import pdb; pdb.set_trace()
    
    if (dit.mask_refine_net_variant):
        mask_type_adain_reine = kwargs["mask_type_adain"]
        mask_type_adain_reine_1 = dit.masktype_embedding_refine(mask_type_adain_reine)
        mask_type_adain_reine = dit.masktype_embedding_projection_refine(mask_type_adain_reine_1).unflatten(1, (6, dit.dim))
        instance_mask = kwargs["instance_mask"]
        ff, hh, ww = instance_mask.shape[2] // dit.mask_refine.patch_size[0], instance_mask.shape[3] // dit.mask_refine.patch_size[1], instance_mask.shape[4]  // dit.mask_refine.patch_size[2]
        freqs_mask = torch.cat([
            dit.freqs_mask[0][:ff].view(ff, 1, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[1][:hh].view(1, hh, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[2][:ww].view(1, 1, ww, -1).expand(ff, hh, ww, -1)
        ], dim=-1).reshape(ff * hh * ww, 1, -1).to(x.device)

        input_x = x.clone()
        mask_pre = dit.mask_refine(instance_mask, input_x, mask_type_adain_reine, mask_type_adain_reine_1, freqs_mask)
    
    x = dit.head(x, t)
    
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
            x = x[:, :-pad_shape] if pad_shape > 0 else x
    # Remove reference latents
    if reference_latents is not None:
        x = x[:, reference_latents.shape[1]:]
        f -= 1
    x = dit.unpatchify(x, (f, h, w))
    # import pdb; pdb.set_trace()
    if (dit.mask_refine_net_variant):
        return x, mask_pre
    
    if (dit.predict_mask and not dit.predict_mask_latent):
        mask_pre = x[:, -1]
        sum_frames = mask_pre.shape[1]
        mask_pre_first = mask_pre[:, :1]
        mask_pre_first = rearrange(mask_pre_first, 'b t h w -> b (t h w) 1')
        mask_pre_res = mask_pre[:, 1:]
        mask_pre_res = rearrange(mask_pre_res, 'b t h w -> b (t h w) 1')
        
        mask_pre_first = dit.head_mask_first(mask_pre_first)
        mask_pre_res = dit.head_mask_res(mask_pre_res)
        
        mask_pre_first = rearrange(
            mask_pre_first, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=1, h=h*dit.patch_size[1], w=w*dit.patch_size[2], 
            x=1, y=16, z=16
        )
        
        mask_pre_res = rearrange(
            mask_pre_res, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=sum_frames - 1, h=h*dit.patch_size[1], w=w*dit.patch_size[2], 
            x=4, y=16, z=16
        )

        mask_pre_final = torch.cat((mask_pre_first, mask_pre_res), dim=2)
        # import pdb; pdb.set_trace()
        x = x[:, :-1]
        return x, mask_pre_final
    elif (dit.predict_mask_latent):
        mask_pre = x[:, -1:]
        x = x[:, :-1]
        return x, mask_pre
    elif (dit.mask_refine_net):
        # import pdb; pdb.set_trace()
        instance_mask = kwargs["instance_mask"]
        ff, hh, ww = x.shape[2], x.shape[3], x.shape[4]
        freqs_mask = torch.cat([
            dit.freqs_mask[0][:ff].view(ff, 1, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[1][:hh].view(1, hh, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[2][:ww].view(1, 1, ww, -1).expand(ff, hh, ww, -1)
        ], dim=-1).reshape(ff * hh * ww, 1, -1).to(x.device)

        input_x = rearrange(x, 'b c f h w -> b (f h w) c')
        mask_pre = dit.mask_refine(instance_mask, input_x, mask_type_adain_reine, mask_type_adain_reine_1, freqs_mask)
        # import pdb; pdb.set_trace()
        # print(1)
        
        return x, mask_pre
        
        
    
    return x


def model_fn_wans2v(
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None,
    vace: VaceWanModel = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    reference_latents = None,
    vace_context = None,
    vace_scale = 1.0,
    tea_cache: TeaCache = None,
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None,
    vocal_audio_tensor: Optional[torch.Tensor] = None,
    accm_audio_tensor: Optional[torch.Tensor] = None,
    music_audio_tensor: Optional[torch.Tensor] = None,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None,
    fuse_vae_embedding_in_latents: bool = False,
    **kwargs,
):
    
    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)
    # import pdb; pdb.set_trace()
    # audio encode
    audio_emb_global, merged_audio_emb = dit.casual_audio_encoder(kwargs['audio_embed_s2v'].permute(0, 2, 3, 1))
    if ("latent_frame_mask" in kwargs):
        latent_frame_mask = kwargs['latent_frame_mask']
    else:
        latent_frame_mask = None
        t0_mod = None
        mask_type_adain_reine_t0 = None
    # import pdb; pdb.set_trace()
    # Timestep
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        timestep = torch.concat([
            torch.zeros((1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device),
            torch.ones((latents.shape[2] - 1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device) * timestep
        ]).flatten()
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in t_chunks]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
        # import pdb; pdb.set_trace()
        if (latent_frame_mask is not None):
            timestep_0 = torch.zeros_like(timestep)
            t0 = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep_0))
            t0_mod = dit.time_projection(t0).unflatten(1, (6, dit.dim))
            
    if ("has_ref_img" in kwargs and kwargs["has_ref_img"]):
        has_ref_img = True
    else:
        has_ref_img = False
        
        
    if (dit.mask_refine_net_variant_with_audio_inject_multi_layers):
            mask_type_adain_reine = kwargs["mask_type_adain"]
            mask_type_adain_reine_1 = dit.masktype_embedding_refine(mask_type_adain_reine)
            mask_type_adain_reine = dit.masktype_embedding_projection_refine(mask_type_adain_reine_1).unflatten(1, (6, dit.dim))
            mask_type_adain_reine_t = mask_type_adain_reine + t_mod
            # mask_type_adain_reine_t = mask_type_adain_reine_t[:, :3]
            if (latent_frame_mask is not None):
                mask_type_adain_reine_t0 = mask_type_adain_reine + t0_mod
                # mask_type_adain_reine_t0 = mask_type_adain_reine_t0[:, :3]
            instance_mask = kwargs["instance_mask"]
            if (has_ref_img):
                instance_mask_pre_tmp = instance_mask[:, :, 1:].clone()
            else:
                instance_mask_pre_tmp = instance_mask.clone()
                
            ff, hh, ww = instance_mask_pre_tmp.shape[2] // dit.mask_refine_wan.patch_size[0], instance_mask_pre_tmp.shape[3] // dit.mask_refine_wan.patch_size[1], instance_mask_pre_tmp.shape[4]  // dit.mask_refine_wan.patch_size[2]
            freqs_mask = torch.cat([
                dit.freqs_mask[0][:ff].view(ff, 1, 1, -1).expand(ff, hh, ww, -1),
                dit.freqs_mask[1][:hh].view(1, hh, 1, -1).expand(ff, hh, ww, -1),
                dit.freqs_mask[2][:ww].view(1, 1, ww, -1).expand(ff, hh, ww, -1)
            ], dim=-1).reshape(ff * hh * ww, 1, -1).to(latents.device)
            
            mask_pre, (mask_f, mask_h, mask_w) = dit.mask_refine_wan.patchify(instance_mask_pre_tmp)
            
    # Motion Controller
    if motion_bucket_id is not None and motion_controller is not None:
        t_mod = t_mod + motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))
    # import pdb; pdb.set_trace()
    if (dit.masktype_adain):
        if dit.seperated_timestep and fuse_vae_embedding_in_latents:
            exit(0)
        mask_type_adain = kwargs["mask_type_adain"]
        mask_type_adain = dit.masktype_embedding(mask_type_adain)
        mask_type_adain = dit.masktype_embedding_projection(mask_type_adain).unflatten(1, (6, dit.dim))
        t_mod = t_mod + mask_type_adain
        if (latent_frame_mask is not None):
            t0_mod = t0_mod + mask_type_adain

    context = dit.text_embedding(context)

    x = latents
    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    # Image Embedding
    if y is not None and dit.require_vae_embedding:
        x = torch.cat([x, y], dim=1)
    if clip_feature is not None and dit.require_clip_embedding:
        clip_embdding = dit.img_emb(clip_feature)
        context = torch.cat([clip_embdding, context], dim=1)
    # import pdb; pdb.set_trace()
    # Add camera control
    
    x, (f, h, w) = dit.patchify(x, control_camera_latents_input)
    # import pdb; pdb.set_trace()
    
    if (dit.inject_control_condition and not dit.condition_ref):
        x = rearrange(x, 'b (f h w) c -> b c f h w', f=f,h=h,w=w).contiguous()
        hed_features = dit.control_patch_embedding(kwargs["hed_latent"])
        x[:,:,0:1] += hed_features
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
    elif (dit.inject_control_condition and dit.condition_ref):
        ref_features = dit.control_patch_embedding(kwargs["hed_latent"])
        ref_features = rearrange(ref_features, 'b c f h w -> b (f h w) c').contiguous()
        
    
    # if (dit.inject_control_condition)
    # x = dit.control_patch_embedding(x)
    # x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
    
    # Reference image
    if reference_latents is not None:
        if len(reference_latents.shape) == 5:
            reference_latents = reference_latents[:, :, 0]
        reference_latents = dit.ref_conv(reference_latents).flatten(2).transpose(1, 2)
        x = torch.concat([reference_latents, x], dim=1)
        f += 1
    
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
    
    # TeaCache
    if tea_cache is not None:
        tea_cache_update = tea_cache.check(dit, x, t_mod)
    else:
        tea_cache_update = False
        
    if vace_context is not None:
        vace_hints = vace(x, vace_context, context, t_mod, freqs)
    
    if (dit.condition_ref):
        audio_attn_mask = kwargs["instance_mask"]
        audio_emb_vocal = ref_features
    else:
        audio_attn_mask = None
        audio_emb_vocal = None
    # audio_attn_mask = None
    # audio_emb_vocal = None
    
    
    
    
    # blocks
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in chunks]
            x = chunks[get_sequence_parallel_rank()]
    if tea_cache_update:
        x = tea_cache.update(x)
    else:
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward
        # import pdb; pdb.set_trace()
        

        # import pdb; pdb.set_trace()
        for block_id, block in enumerate(dit.blocks):
            if use_gradient_checkpointing_offload:
                with torch.autograd.graph.save_on_cpu():
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, context, t_mod, freqs, audio_emb_vocal, audio_attn_mask, latent_frame_mask, t0_mod,
                        use_reentrant=False,
                        
                    )
                    x = dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb, has_ref_img = has_ref_img)
                    if (dit.mask_refine_net_variant_with_audio_inject_multi_layers):
                        # input_x = x.clone()
                        mask_pre = dit.after_transformer_block_mask_refine(block_id, mask_pre, x, mask_type_adain_reine, mask_type_adain_reine_1, freqs_mask, merged_audio_emb, latent_frame_mask, mask_type_adain_reine_t, mask_type_adain_reine_t0, has_ref_img = has_ref_img)
                    # to test
                    # if block_idx in dit.audio_injector.injected_block_id.keys():
                        # x = torch.utils.checkpoint.checkpoint(
                        #     create_custom_forward(lambda x: dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb)),
                        #     x,
                        #     use_reentrant=False,
                        # )
                        
                    # x = torch.utils.checkpoint.checkpoint(
                    #     create_custom_forward(lambda x: dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb)),
                    #     x,
                    #     use_reentrant=False,
                    # )
            elif use_gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, context, t_mod, freqs, audio_emb_vocal, audio_attn_mask, latent_frame_mask, t0_mod,
                    use_reentrant=False,
                )
                x = dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb, has_ref_img = has_ref_img)
                if (dit.mask_refine_net_variant_with_audio_inject_multi_layers):
                    # input_x = x.clone()
                    mask_pre = dit.after_transformer_block_mask_refine(block_id, mask_pre, x, mask_type_adain_reine, mask_type_adain_reine_1, freqs_mask, merged_audio_emb, latent_frame_mask, mask_type_adain_reine_t, mask_type_adain_reine_t0, has_ref_img = has_ref_img)
                # x = torch.utils.checkpoint.checkpoint(
                #     create_custom_forward(lambda x: dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb)),
                #     x,
                #     use_reentrant=False,
                # )
            else:
                x = block(x, context, t_mod, freqs, audio_emb_vocal=audio_emb_vocal, audio_attn_mask=audio_attn_mask, latent_frame_mask=latent_frame_mask, t0_mod=t0_mod)
                x = dit.after_transformer_block(block_id, x, audio_emb_global, merged_audio_emb, use_unified_sequence_parallel, has_ref_img = has_ref_img)
                if (dit.mask_refine_net_variant_with_audio_inject_multi_layers):
                    # input_x = x.clone()
                    mask_pre = dit.after_transformer_block_mask_refine(block_id, mask_pre, x, mask_type_adain_reine, mask_type_adain_reine_1, freqs_mask, merged_audio_emb, latent_frame_mask, mask_type_adain_reine_t, mask_type_adain_reine_t0, has_ref_img = has_ref_img)
            if vace_context is not None and block_id in vace.vace_layers_mapping:
                current_vace_hint = vace_hints[vace.vace_layers_mapping[block_id]]
                if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
                    current_vace_hint = torch.chunk(current_vace_hint, get_sequence_parallel_world_size(), dim=1)[get_sequence_parallel_rank()]
                    current_vace_hint = torch.nn.functional.pad(current_vace_hint, (0, 0, 0, chunks[0].shape[1] - current_vace_hint.shape[1]), value=0)
                x = x + current_vace_hint * vace_scale
        if tea_cache is not None:
            tea_cache.store(x)
    # import pdb; pdb.set_trace()
    
    if (dit.mask_refine_net_variant):
        mask_type_adain_reine = kwargs["mask_type_adain"]
        mask_type_adain_reine_1 = dit.masktype_embedding_refine(mask_type_adain_reine)
        mask_type_adain_reine = dit.masktype_embedding_projection_refine(mask_type_adain_reine_1).unflatten(1, (6, dit.dim))
        instance_mask = kwargs["instance_mask"]
        ff, hh, ww = instance_mask.shape[2] // dit.mask_refine.patch_size[0], instance_mask.shape[3] // dit.mask_refine.patch_size[1], instance_mask.shape[4]  // dit.mask_refine.patch_size[2]
        freqs_mask = torch.cat([
            dit.freqs_mask[0][:ff].view(ff, 1, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[1][:hh].view(1, hh, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[2][:ww].view(1, 1, ww, -1).expand(ff, hh, ww, -1)
        ], dim=-1).reshape(ff * hh * ww, 1, -1).to(x.device)

        input_x = x.clone()
        mask_pre = dit.mask_refine(instance_mask, input_x, mask_type_adain_reine, mask_type_adain_reine_1, freqs_mask)
    elif (dit.mask_refine_net_variant_with_audio):
        mask_type_adain_reine = kwargs["mask_type_adain"]
        mask_type_adain_reine_1 = dit.masktype_embedding_refine(mask_type_adain_reine)
        mask_type_adain_reine = dit.masktype_embedding_projection_refine(mask_type_adain_reine_1).unflatten(1, (6, dit.dim))
        instance_mask = kwargs["instance_mask"]
        ff, hh, ww = instance_mask.shape[2] // dit.mask_refine.patch_size[0], instance_mask.shape[3] // dit.mask_refine.patch_size[1], instance_mask.shape[4]  // dit.mask_refine.patch_size[2]
        freqs_mask = torch.cat([
            dit.freqs_mask[0][:ff].view(ff, 1, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[1][:hh].view(1, hh, 1, -1).expand(ff, hh, ww, -1),
            dit.freqs_mask[2][:ww].view(1, 1, ww, -1).expand(ff, hh, ww, -1)
        ], dim=-1).reshape(ff * hh * ww, 1, -1).to(x.device)

        input_x = x.clone()
        mask_pre = dit.mask_refine(instance_mask, input_x, mask_type_adain_reine, mask_type_adain_reine_1, freqs_mask, merged_audio_emb)
    # import pdb; pdb.set_trace()
    x = dit.head(x, t)
    
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
            x = x[:, :-pad_shape] if pad_shape > 0 else x
    # Remove reference latents
    if reference_latents is not None:
        x = x[:, reference_latents.shape[1]:]
        f -= 1
    x = dit.unpatchify(x, (f, h, w))
    
    if (dit.mask_refine_net_variant_with_audio_inject_multi_layers):
        mask_pre = dit.mask_refine_wan.head(mask_pre, mask_type_adain_reine_1)
        mask_pre = dit.mask_refine_wan.unpatchify(mask_pre, (mask_f, mask_h, mask_w))
        
        return x, mask_pre
    
    if (dit.mask_refine_net_variant or dit.mask_refine_net_variant_with_audio):
        return x, mask_pre
    
    
    return x
