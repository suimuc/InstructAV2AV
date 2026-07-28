from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ItemArtifacts:
    workdir: Path
    mask_video: Path
    original_audio: Path
    separated_audio: Path
    target_audio: Path
    generated_audio: Path
    edited_audio: Path
    ground_truth_video: Path
    edited_video: Path

    @classmethod
    def build(
        cls,
        output_root: str | Path,
        video_path: str | Path,
        item_index: int,
        subdir_limit: int = 1000,
    ) -> "ItemArtifacts":
        item_index = int(item_index)
        subdir = f"{item_index // subdir_limit + 1:05d}"
        workdir = Path(output_root).expanduser().resolve() / subdir
        stem = Path(video_path).stem
        prefix = f"{stem}_{item_index:05d}"
        return cls(
            workdir=workdir,
            mask_video=workdir / f"{prefix}_mask.mp4",
            original_audio=workdir / f"{prefix}_ori_audio.wav",
            separated_audio=workdir / f"{prefix}_sep.wav",
            target_audio=workdir / f"{prefix}_target.wav",
            generated_audio=workdir / f"{prefix}_gen.wav",
            edited_audio=workdir / f"{prefix}_edited_audio.wav",
            ground_truth_video=workdir / f"{prefix}_gt_video.mp4",
            edited_video=workdir / f"{prefix}_resulted_video.mp4",
        )

    def create_workdir(self) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)

    def require_separation_outputs(self) -> None:
        required = [
            self.mask_video,
            self.original_audio,
            self.separated_audio,
            self.ground_truth_video,
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing separation-stage artifacts. Run separate_audio.py first:\n- "
                + "\n- ".join(missing)
            )
