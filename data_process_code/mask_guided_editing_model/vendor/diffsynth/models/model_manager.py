"""Minimal local-file model loader derived from DiffSynth-Studio."""

import os

import torch

from ..configs.model_config import model_loader_configs
from .utils import hash_state_dict_keys, load_state_dict, split_state_dict_with_prefix


def _load_detected_models(state_dict, metadata, torch_dtype, device):
    model_names, model_classes, model_resource = metadata
    loaded = []
    for model_name, model_class in zip(model_names, model_classes):
        converter = model_class.state_dict_converter()
        if model_resource == "diffusers":
            converted = converter.from_diffusers(state_dict)
        else:
            converted = converter.from_civitai(state_dict)
        if isinstance(converted, tuple):
            model_state_dict, extra_kwargs = converted
        else:
            model_state_dict, extra_kwargs = converted, {}
        dtype = torch.float32 if extra_kwargs.get("upcast_to_float32", False) else torch_dtype
        model = model_class(**extra_kwargs).eval()
        missing, unexpected = model.load_state_dict(model_state_dict, strict=False, assign=True)
        if missing:
            print(f"[model] {model_name}: {len(missing)} missing keys")
        if unexpected:
            print(f"[model] {model_name}: {len(unexpected)} unexpected keys")
        loaded.append((model_name, model.to(dtype=dtype, device=device)))
    return loaded


class ModelManager:
    """Load only registered Wan checkpoints from explicit local paths."""

    def __init__(self, torch_dtype=torch.float16, device="cuda"):
        self.torch_dtype = torch_dtype
        self.device = device
        self.model = []
        self.model_path = []
        self.model_name = []
        self._by_shape = {
            shape_hash: (names, classes, resource)
            for _, shape_hash, names, classes, resource in model_loader_configs
        }

    def _match(self, state_dict):
        return self._by_shape.get(hash_state_dict_keys(state_dict, with_shape=True))

    def load_model(self, file_path, model_names=None, device=None, torch_dtype=None):
        device = device or self.device
        torch_dtype = torch_dtype or self.torch_dtype
        paths = file_path if isinstance(file_path, list) else [file_path]
        for path in paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Model checkpoint not found: {path}")

        if isinstance(file_path, list):
            state_dict = {}
            for path in file_path:
                state_dict.update(load_state_dict(path))
        else:
            state_dict = load_state_dict(file_path)

        candidates = [(state_dict, self._match(state_dict))]
        if candidates[0][1] is None:
            candidates = [
                (part, self._match(part))
                for part in split_state_dict_with_prefix(state_dict)
            ]

        loaded_any = False
        for candidate, metadata in candidates:
            if metadata is None:
                continue
            for name, model in _load_detected_models(candidate, metadata, torch_dtype, device):
                if model_names is not None and name not in model_names:
                    continue
                self.model_name.append(name)
                self.model_path.append(file_path)
                self.model.append(model)
                loaded_any = True

        if not loaded_any:
            digest = hash_state_dict_keys(state_dict, with_shape=True)
            raise ValueError(
                f"Unsupported Wan checkpoint signature {digest} for {file_path}. "
                "Add its mapping to vendor/diffsynth/configs/model_config.py."
            )

    def fetch_model(self, model_name, file_path=None, require_model_path=False, index=None):
        matches = [
            (model, path)
            for model, path, name in zip(self.model, self.model_path, self.model_name)
            if name == model_name and (file_path is None or path == file_path)
        ]
        if not matches:
            return (None, None) if require_model_path else None
        if index is None or len(matches) == 1:
            result = matches[0]
        else:
            selected = matches[:index]
            result = ([item[0] for item in selected], [item[1] for item in selected])
        return result if require_model_path else result[0]

    def to(self, device):
        for model in self.model:
            model.to(device)
