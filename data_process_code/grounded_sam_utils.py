"""Shared Grounding DINO and SAM 2 video-segmentation utilities."""

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util
from torchvision.ops import box_convert

import grounding_dino.groundingdino.datasets.transforms as grounding_transforms
from grounding_dino.groundingdino.util.inference import load_model, predict
from sam2.build_sam import build_sam2_video_predictor


BoxFilter = Callable[[np.ndarray, list[float], int, int], tuple[np.ndarray, list[float]]]


def load_models(
    grounding_config: str,
    grounding_checkpoint: str,
    sam2_config: str,
    sam2_checkpoint: str,
    device: str,
):
    grounding_model = load_model(
        model_config_path=grounding_config,
        model_checkpoint_path=grounding_checkpoint,
        device=device,
    )
    video_predictor = build_sam2_video_predictor(sam2_config, sam2_checkpoint)
    return grounding_model, video_predictor


def count_frames(video_path: str) -> int:
    capture = cv2.VideoCapture(video_path)
    count = 0
    while capture.isOpened():
        success, _frame = capture.read()
        if not success:
            break
        count += 1
    capture.release()
    return count


def encode_masks(masks: np.ndarray) -> list[list[dict]]:
    encoded_frames = []
    for frame_mask in masks:
        encoded = mask_util.encode(np.asfortranarray(frame_mask))
        if isinstance(encoded["counts"], bytes):
            encoded["counts"] = encoded["counts"].decode("utf-8")
        encoded_frames.append([encoded])
    return encoded_frames


def propagation_context(device: str):
    if device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def segment_video(
    video_predictor,
    grounding_model,
    video_path: str,
    label: str,
    output_path: str,
    device: str,
    frame_interval: int = 50,
    max_frames: int = 700,
    box_threshold: float = 0.35,
    text_threshold: float = 0.25,
    require_single_object: bool = True,
    box_filter: BoxFilter | None = None,
) -> str:
    total_frames = count_frames(video_path)
    if total_frames == 0:
        return "empty_video"
    if total_frames > max_frames:
        return "too_long"

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise OSError(f"Cannot open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    inference_state = video_predictor.init_state(video_path=video_path)
    video_predictor.reset_state(inference_state)
    transform = grounding_transforms.Compose(
        [
            grounding_transforms.RandomResize([800], max_size=1333),
            grounding_transforms.ToTensor(),
            grounding_transforms.Normalize(
                [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            ),
        ]
    )

    confidences_by_frame: list[float] = []
    detections_by_frame: list[int] = []
    original_confidences: list[list[float]] = []
    found_object = False
    saw_multiple = False

    for annotation_frame in range(0, total_frames, frame_interval):
        end_frame = min(total_frames, annotation_frame + frame_interval)
        capture.set(cv2.CAP_PROP_POS_FRAMES, annotation_frame)
        success, image_bgr = capture.read()
        if not success:
            confidences_by_frame.extend([0.0] * (end_frame - annotation_frame))
            detections_by_frame.extend([0] * (end_frame - annotation_frame))
            original_confidences.extend([[0.0]] * (end_frame - annotation_frame))
            continue

        image_source = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        image, _target = transform(image_source, None)
        boxes, confidences, labels = predict(
            model=grounding_model,
            image=image,
            caption=label.rstrip(".") + ".",
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        if len(boxes) > 1:
            saw_multiple = True
        if len(boxes) == 0 or (require_single_object and len(boxes) != 1):
            confidences_by_frame.extend([0.0] * (end_frame - annotation_frame))
            detections_by_frame.extend([0] * (end_frame - annotation_frame))
            original_confidences.extend([[0.0]] * (end_frame - annotation_frame))
            continue

        image_width, image_height = image_source.size
        scale = torch.tensor([image_width, image_height, image_width, image_height])
        absolute_boxes = box_convert(
            boxes=boxes * scale, in_fmt="cxcywh", out_fmt="xyxy"
        ).cpu().numpy()
        confidence_values = confidences.cpu().tolist()
        if box_filter is not None:
            absolute_boxes, confidence_values = box_filter(
                absolute_boxes, confidence_values, annotation_frame, end_frame
            )
        if len(absolute_boxes) == 0:
            confidences_by_frame.extend([0.0] * (end_frame - annotation_frame))
            detections_by_frame.extend([0] * (end_frame - annotation_frame))
            original_confidences.extend([[0.0]] * (end_frame - annotation_frame))
            continue

        mean_confidence = float(np.mean(confidence_values))
        detection_count = len(absolute_boxes)
        confidences_by_frame.extend([mean_confidence] * (end_frame - annotation_frame))
        detections_by_frame.extend([detection_count] * (end_frame - annotation_frame))
        original_confidences.extend(
            [list(confidence_values) for _ in range(end_frame - annotation_frame)]
        )

        found_object = True
        for object_id, box in enumerate(absolute_boxes, start=1):
            video_predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=annotation_frame,
                obj_id=object_id,
                box=box,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not found_object:
        capture.release()
        return "multi_object" if saw_multiple and require_single_object else "no_object"

    if device.startswith("cuda") and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    masks = np.zeros((total_frames, height, width), dtype=np.uint8)
    with propagation_context(device):
        for frame_index, object_ids, mask_logits in video_predictor.propagate_in_video(
            inference_state
        ):
            if frame_index >= total_frames:
                break
            frame_masks = [
                (mask_logits[index] > 0.0).cpu().numpy()
                for index, _object_id in enumerate(object_ids)
            ]
            if frame_masks:
                masks[frame_index] = np.logical_or.reduce(
                    np.concatenate(frame_masks, axis=0), axis=0
                ).astype(np.uint8)
    capture.release()

    output = {
        "video_path": video_path,
        "mask": encode_masks(masks),
        "confidences": confidences_by_frame,
        "is_detect": detections_by_frame,
    }
    if box_filter is not None:
        output["original_confidences"] = original_confidences
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "success"


def prefer_cropped_video(video_path: str, enabled: bool) -> str:
    path = Path(video_path)
    candidate = path.with_name(path.stem + "_cropped.mp4")
    return str(candidate) if enabled and candidate.is_file() else str(path)
