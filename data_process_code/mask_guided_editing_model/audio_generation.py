import base64
import os
import re
from pathlib import Path

from elevenlabs import ElevenLabs, save
from openai import OpenAI
from pydub import AudioSegment


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def require_environment(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Environment variable {name} is required")
    return value


def build_multimodal_client(base_url: str = DEFAULT_BASE_URL) -> OpenAI:
    return OpenAI(api_key=require_environment("DASHSCOPE_API_KEY"), base_url=base_url)


def _as_data_url(path: str | Path, media_type: str) -> str:
    with Path(path).open("rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("utf-8")
    return f"data:{media_type};base64,{encoded}"


def _parse_edit_response(content: str) -> dict[str, str]:
    fields = {
        "original_object": "unknown",
        "new_object": "unknown",
        "change_type": "other",
        "edit_caption": "",
    }
    for line in content.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        normalized = key.strip().lower()
        if normalized in fields:
            fields[normalized] = value.strip()
    fields["change_type"] = "music" if "music" in fields["change_type"].lower() else "other"
    if not fields["edit_caption"]:
        raise ValueError(f"Multimodal response did not contain Edit_Caption: {content}")
    return fields


def generate_edit_plan(
    client: OpenAI,
    video_path: str | Path,
    mask_path: str | Path,
    original_caption: str,
    model: str = "qwen3-vl-plus",
) -> dict[str, str]:
    instruction = f"""
The first video is the original clip and the second video is the target-object mask.
Original description: {original_caption!r}

Identify the masked object. If it performs music, preserve its appearance and change
the performance genre. Otherwise replace it with a different object that has a
similar silhouette, pose and size. Update color, material and object-specific details
to suit the new object while preserving the background, lighting and camera.

Return exactly four lines:
Original_Object: <original object>
New_Object: <replacement object or music style>
Change_Type: <music or other>
Edit_Caption: <complete edited-video prompt>
""".strip()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a professional multimodal video editing assistant.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": _as_data_url(video_path, "video/mp4"), "fps": 1},
                    },
                    {
                        "type": "video_url",
                        "video_url": {"url": _as_data_url(mask_path, "video/mp4"), "fps": 1},
                    },
                    {"type": "text", "text": instruction},
                ],
            },
        ],
    )
    return _parse_edit_response(response.choices[0].message.content.strip())


def generate_sound_prompt(
    client: OpenAI,
    edit_caption: str,
    object_name: str,
    change_type: str,
    model: str = "qwen-max",
) -> str:
    category = "music" if change_type == "music" else "sound effects"
    prompt = f"""
Describe only the {category} produced by the specified object in under 20 words.
Do not include visual or scene descriptions.

Video prompt: {edit_caption}
Object: {object_name}
""".strip()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You write concise audio-generation prompts."},
            {"role": "user", "content": prompt},
        ],
    )
    return re.sub(r"\s+", " ", response.choices[0].message.content).strip()


def synthesize_sound_effect(prompt: str, duration_seconds: float, output_path: str | Path) -> None:
    elevenlabs = ElevenLabs(api_key=require_environment("ELEVEN_API_KEY"))
    audio = elevenlabs.text_to_sound_effects.convert(
        text=prompt,
        duration_seconds=duration_seconds,
    )
    save(audio, str(output_path))


def _normalize(audio: AudioSegment, target_dbfs: float) -> AudioSegment:
    if audio.max_dBFS == float("-inf"):
        return audio
    return audio.apply_gain(target_dbfs - audio.max_dBFS)


def mix_generated_audio(
    residual_path: str | Path,
    generated_path: str | Path,
    output_path: str | Path,
) -> None:
    background = _normalize(AudioSegment.from_file(residual_path), -20.0)
    generated = _normalize(AudioSegment.from_file(generated_path), -10.0)
    mixed = AudioSegment.silent(duration=len(background)).overlay(background).overlay(generated)
    mixed.export(output_path, format="wav")
