import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torchvision
from einops import rearrange, repeat
from moviepy.editor import AudioFileClip, VideoFileClip
from PIL import Image
from pycocotools import mask as mask_util


TARGET_HEIGHT = 704
TARGET_WIDTH = 1280
MODEL_NUM_FRAMES = 81


@dataclass
class PreparedClip:
    video_path: Path
    frames: list[Image.Image]
    masks: list[Image.Image]
    fps: float
    start_frame: int
    num_frames: int

    @property
    def normalized_video_tensor(self) -> torch.Tensor:
        frames = [preprocess_image(frame, dtype=torch.float32, device="cpu") for frame in self.frames]
        tensor = torch.stack(frames, dim=2) / 255.0
        return tensor.permute(0, 2, 1, 3, 4).cpu()

    @property
    def masked_video_for_separation(self) -> torch.Tensor:
        frames = [preprocess_image(frame, dtype=torch.float32, device="cpu") for frame in self.frames]
        masks = [preprocess_image(mask, dtype=torch.float32, device="cpu") for mask in self.masks]
        video = torch.stack(frames, dim=2)
        mask = torch.stack(masks, dim=2)
        return (video[0] * mask[0].eq(0)).permute(1, 0, 2, 3)


def parse_good_interval(raw) -> tuple[int, int]:
    interval = json.loads(raw) if isinstance(raw, str) else raw
    if interval and isinstance(interval[0], (list, tuple)):
        interval = interval[0]
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError(f"Unexpected good_interval format: {raw}")
    start, end = int(interval[0]), int(interval[1])
    if end <= start:
        raise ValueError(f"Invalid good_interval: {raw}")
    return start, end


def select_num_frames(interval: tuple[int, int]) -> int:
    available = interval[1] - interval[0] + 1
    if available < MODEL_NUM_FRAMES:
        raise ValueError(
            f"good_interval contains {available} frames, but the Wan-S2V model requires "
            f"at least {MODEL_NUM_FRAMES}"
        )
    return MODEL_NUM_FRAMES


def preprocess_image(image: Image.Image, dtype, device) -> torch.Tensor:
    tensor = torch.tensor(np.asarray(image, dtype=np.float32), dtype=dtype, device=device)
    return repeat(tensor, "h w c -> b c h w", b=1)


def crop_and_resize(image: Image.Image, is_mask: bool) -> Image.Image:
    width, height = image.size
    scale = max(TARGET_WIDTH / width, TARGET_HEIGHT / height)
    interpolation = (
        torchvision.transforms.InterpolationMode.NEAREST
        if is_mask
        else torchvision.transforms.InterpolationMode.BILINEAR
    )
    image = torchvision.transforms.functional.resize(
        image,
        (round(height * scale), round(width * scale)),
        interpolation=interpolation,
    )
    return torchvision.transforms.functional.center_crop(image, (TARGET_HEIGHT, TARGET_WIDTH))


def _decode_mask_sequence(json_path: Path, start_frame: int, num_frames: int):
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    source = data["mask"]
    masks = []
    detected = data.get("is_detect", [])[start_frame : start_frame + num_frames]
    confidences = data.get("confidences", [])[start_frame : start_frame + num_frames]
    for frame_id in range(start_frame, start_frame + num_frames):
        frame_masks = source[str(frame_id)] if isinstance(source, dict) else source[frame_id]
        if not frame_masks:
            raise ValueError(f"No mask found at frame {frame_id} in {json_path}")
        rle = dict(frame_masks[0])
        if isinstance(rle.get("counts"), str):
            rle["counts"] = rle["counts"].encode("utf-8")
        masks.append(mask_util.decode(rle))
    return np.asarray(masks), detected, confidences


def prepare_clip(video_path: str | Path, good_interval) -> PreparedClip:
    original_video = Path(video_path).expanduser().resolve()
    if not original_video.is_file():
        raise FileNotFoundError(f"Video not found: {original_video}")

    json_path = original_video.with_suffix(".json")
    cropped = original_video.with_name(f"{original_video.stem}_cropped.mp4")
    actual_video = cropped if cropped.is_file() else original_video
    if not json_path.is_file():
        raise FileNotFoundError(f"Mask metadata not found: {json_path}")

    interval = parse_good_interval(good_interval)
    num_frames = select_num_frames(interval)
    start_frame = interval[0]
    decoded_masks, _, _ = _decode_mask_sequence(json_path, start_frame, num_frames)

    reader = imageio.get_reader(str(actual_video))
    try:
        total_frames = reader.count_frames()
        if start_frame + num_frames > total_frames:
            raise ValueError(
                f"Requested frames [{start_frame}, {start_frame + num_frames}) exceed "
                f"video length {total_frames}: {actual_video}"
            )
        frames = []
        masks = []
        for offset, frame_id in enumerate(range(start_frame, start_frame + num_frames)):
            frames.append(crop_and_resize(Image.fromarray(reader.get_data(frame_id)), is_mask=False))
            mask = np.repeat(decoded_masks[offset][..., None], 3, axis=-1).astype(np.uint8)
            masks.append(crop_and_resize(Image.fromarray(mask), is_mask=True))
    finally:
        reader.close()

    capture = cv2.VideoCapture(str(actual_video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if fps <= 0:
        raise ValueError(f"Unable to read FPS from {actual_video}")
    return PreparedClip(
        video_path=actual_video,
        frames=frames,
        masks=masks,
        fps=fps,
        start_frame=start_frame,
        num_frames=num_frames,
    )


def save_mask_video(images: list[Image.Image], output_path: str | Path, fps: float) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output_path), fps=fps, codec="libx264") as writer:
        for image in images:
            array = np.asarray(image)
            if array.max() <= 1:
                array = array * 255
            writer.append_data(array.astype(np.uint8))


def extract_audio_segment(clip: PreparedClip, output_path: str | Path) -> None:
    start_time = clip.start_frame / clip.fps
    end_time = (clip.start_frame + clip.num_frames) / clip.fps
    audio = AudioFileClip(str(clip.video_path))
    segment = audio.subclip(start_time, end_time)
    try:
        segment.write_audiofile(str(output_path), logger=None)
    finally:
        segment.close()
        audio.close()


def save_tensor_video_with_audio(
    video_batch: torch.Tensor,
    audio_path: str | Path,
    output_path: str | Path,
    fps: float,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.stem}.video-only.tmp.mp4")
    frames = []
    for frame in video_batch[0]:
        array = rearrange(frame, "c h w -> h w c")
        frames.append((255.0 * array).clamp(0, 255).cpu().numpy().astype(np.uint8))
    with imageio.get_writer(str(temporary_path), fps=fps, codec="libx264") as writer:
        for frame in frames:
            writer.append_data(frame)

    video = VideoFileClip(str(temporary_path))
    audio = AudioFileClip(str(audio_path))
    if audio.duration > video.duration:
        audio = audio.subclip(0, video.duration)
    result = video.set_audio(audio)
    try:
        result.write_videofile(str(output_path), fps=fps, logger=None)
    finally:
        result.close()
        audio.close()
        video.close()
        temporary_path.unlink(missing_ok=True)
    return output_path


def downsample_mask(images: list[Image.Image], device: str) -> torch.Tensor:
    masks = [preprocess_image(image, dtype=torch.bfloat16, device=device) for image in images]
    mask = torch.stack(masks, dim=2)[:, :1]
    first = torch.nn.functional.interpolate(
        mask[:, :, 0],
        size=(mask.shape[3] // 16, mask.shape[4] // 16),
        mode="bilinear",
        align_corners=False,
    ).unsqueeze(2)
    rest = torch.nn.functional.interpolate(
        mask[:, :, 1:],
        size=((mask.shape[2] - 1) // 4, mask.shape[3] // 16, mask.shape[4] // 16),
        mode="trilinear",
        align_corners=False,
    )
    return (torch.cat([first, rest], dim=2) > 0).to(device=device, dtype=torch.bfloat16)
