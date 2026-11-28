"""Paired RGB/layout crops and frame-grouped batches; assembles the complete 22-channel model input."""

from __future__ import annotations
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from picsynth.model.features import (
    DIE_CHANNEL_NAMES,
    GRATING_CHANNEL_NAMES,
    render_die_channels,
    render_edge_channels,
    render_grating_param_channels,
)
from picsynth.model.tensor import DATASET_SCHEMA, coordinate_channels, read_layout_npz
from picsynth.model.conditioning import assemble_conditioning, POLICIES

PREPARED_SCHEMA = "picsynth.prepared_dataset.v1"


class FrameGroupedBatchSampler(Sampler[list[int]]):
    """Group crops by source frame to reuse decoded images; length is optimizer batches per epoch."""

    def __init__(
        self,
        num_frames: int,
        patches_per_frame: int,
        batch_size: int,
        frames_per_batch: int,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if min(num_frames, patches_per_frame, batch_size, frames_per_batch) <= 0:
            raise ValueError("sampler sizes must be positive")
        if frames_per_batch * patches_per_frame < batch_size:
            raise ValueError(
                f"frames_per_batch {frames_per_batch} x patches_per_frame {patches_per_frame} cannot fill a batch of {batch_size}"
            )
        self.num_frames = int(num_frames)
        self.patches_per_frame = int(patches_per_frame)
        self.batch_size = int(batch_size)
        self.frames_per_batch = int(frames_per_batch)
        self.drop_last = bool(drop_last)
        self._generator = torch.Generator().manual_seed(int(seed))

    def state_dict(self) -> dict[str, Any]:
        return {"generator_state": self._generator.get_state().clone()}

    def restore_after_epoch(
        self, completed_epochs: int, state: dict | None = None
    ) -> None:
        if state is not None:
            self._generator.set_state(state["generator_state"])
        else:
            for _ in range(completed_epochs):
                for _batch in self:
                    pass

    def __len__(self) -> int:
        groups = self.num_frames // self.frames_per_batch
        per_group = self.frames_per_batch * self.patches_per_frame
        batches_per_group = per_group // self.batch_size
        if not self.drop_last and per_group % self.batch_size:
            batches_per_group += 1
        return groups * batches_per_group

    def __iter__(self) -> Iterator[list[int]]:
        frame_order = torch.randperm(
            self.num_frames, generator=self._generator
        ).tolist()
        group_size = self.frames_per_batch
        for start in range(0, self.num_frames - group_size + 1, group_size):
            group = frame_order[start : start + group_size]
            indices = [
                frame * self.patches_per_frame + patch
                for frame in group
                for patch in range(self.patches_per_frame)
            ]
            order = torch.randperm(len(indices), generator=self._generator).tolist()
            shuffled = [indices[position] for position in order]
            for offset in range(0, len(shuffled), self.batch_size):
                batch = shuffled[offset : offset + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    yield batch


def _read_layout_fast(
    npz_path: Path, stored_channel_names: tuple[str, ...]
) -> tuple[np.ndarray, tuple[str, ...]]:
    npy_path = npz_path.with_suffix(".npy")
    meta_path = npz_path.with_suffix(".channels.json")
    if npy_path.is_file() and meta_path.is_file():
        if npy_path.stat().st_mtime >= npz_path.stat().st_mtime:
            names = tuple(json.loads(meta_path.read_text(encoding="utf-8")))
            if names == stored_channel_names:
                return (np.load(str(npy_path), mmap_mode="r"), names)
    return read_layout_npz(npz_path)


def rgb_tensor(array: np.ndarray) -> torch.Tensor:
    scaled = np.asarray(array, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.ascontiguousarray(scaled.transpose(2, 0, 1)))


class LayoutCropDataset(Dataset[dict[str, Any]]):
    """Sample paired crops and assemble 8 occupancy + 4 edge + 4 die/facet + 4 grating + 2 coordinate channels."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        crop_size: int = 256,
        patches_per_frame: int = 8,
        deterministic: bool = False,
        seed: int = 42,
        foreground_probability: float = 0.75,
        deterministic_candidates: int = 16,
        facet_probability: float = 0.0,
        cache_bytes: int = 0,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") not in {DATASET_SCHEMA, PREPARED_SCHEMA}:
            raise ValueError(
                f"Unsupported layout dataset schema: {self.manifest.get('schema')}"
            )
        self.conditioning_policy = self.manifest.get("conditioning_policy", "opaque_metal")
        if self.conditioning_policy not in POLICIES:
            raise ValueError("Unknown conditioning policy")
        self.stems = list(self.manifest["splits"][split])
        self.frames = self.manifest["frames"]
        self.channel_names = tuple(self.manifest["channels"]["order"])
        self.stored_channel_names = tuple(self.manifest["channels"]["stored"])
        self.crop_size = int(crop_size)
        self.patches_per_frame = int(patches_per_frame)
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.foreground_probability = float(foreground_probability)
        self.deterministic_candidates = int(deterministic_candidates)
        self.facet_probability = float(facet_probability)
        if not self.stems:
            raise ValueError(f"Empty layout split: {split}")
        if self.crop_size <= 0 or self.patches_per_frame <= 0:
            raise ValueError("crop_size and patches_per_frame must be positive")
        if not 0.0 <= self.foreground_probability <= 1.0:
            raise ValueError("foreground_probability must be in [0, 1]")
        if not 0.0 <= self.facet_probability <= 1.0:
            raise ValueError("facet_probability must be in [0, 1]")
        if self.deterministic_candidates <= 0:
            raise ValueError("deterministic_candidates must be positive")
        extra_names = self.channel_names[len(self.stored_channel_names) : -2]
        self.edge_channel_names = tuple(
            (name for name in extra_names if name.endswith("_edge"))
        )
        self.die_channel_names = tuple(
            (name for name in extra_names if name in DIE_CHANNEL_NAMES)
        )
        self.grating_channel_names = tuple(
            (name for name in extra_names if name in GRATING_CHANNEL_NAMES)
        )
        known = (
            set(self.edge_channel_names)
            | set(self.die_channel_names)
            | set(self.grating_channel_names)
        )
        unknown = [name for name in extra_names if name not in known]
        if unknown:
            raise ValueError(f"Unrecognized derived channel(s) in manifest: {unknown}")
        self.cache_bytes = max(0, int(cache_bytes))
        self._cache: OrderedDict[
            str, tuple[np.ndarray, tuple[str, ...], np.ndarray]
        ] = OrderedDict()
        self._cache_used = 0

    def _load_frame(
        self, stem: str, frame: dict[str, Any]
    ) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
        entry = self._cache.get(stem)
        if entry is not None:
            self._cache.move_to_end(stem)
            return entry
        layout_path = Path(frame["layout_file"])
        if not layout_path.is_absolute():
            layout_path = self.root / layout_path
        stored, stored_names = _read_layout_fast(layout_path, self.stored_channel_names)
        real_image_path = Path(frame["real_image"])
        if not real_image_path.is_absolute():
            real_image_path = self.root / real_image_path
        with Image.open(real_image_path) as image:
            real = np.asarray(image.convert("RGB"))
        entry = (stored, stored_names, real)
        if self.cache_bytes <= 0:
            return entry
        size = stored.nbytes + real.nbytes
        if size > self.cache_bytes:
            return entry
        for array in (stored, real):
            if array.base is None or not isinstance(array.base, np.memmap):
                array.flags.writeable = False
        while self._cache and self._cache_used + size > self.cache_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cache_used -= evicted[0].nbytes + evicted[2].nbytes
        self._cache[stem] = entry
        self._cache_used += size
        return entry

    def __len__(self) -> int:
        return len(self.stems) * self.patches_per_frame

    def _facet_point(
        self, frame: dict[str, Any], width: int, height: int, pick: Any
    ) -> tuple[int, int] | None:
        segments = frame.get("facet_segments_px") or []
        if not segments:
            return None
        order = pick(len(segments))
        for offset in range(len(segments)):
            segment = segments[(order + offset) % len(segments)]
            start = np.asarray(segment["start"], dtype=np.float64)
            end = np.asarray(segment["end"], dtype=np.float64)
            for _ in range(8):
                t = pick(1001) / 1000.0
                x, y = start + t * (end - start)
                if 0 <= x < width and 0 <= y < height:
                    return (int(x), int(y))
        return None

    def _origin_around(
        self, x: int, y: int, max_left: int, max_top: int, pick_range: Any
    ) -> tuple[int, int]:
        left_low = max(0, x - self.crop_size + 1)
        left_high = min(x, max_left)
        top_low = max(0, y - self.crop_size + 1)
        top_high = min(y, max_top)
        return (pick_range(left_low, left_high), pick_range(top_low, top_high))

    def _crop_origin(
        self,
        index: int,
        width: int,
        height: int,
        primary_mask: np.ndarray,
        frame: dict[str, Any] | None = None,
    ) -> tuple[int, int]:
        max_left = width - self.crop_size
        max_top = height - self.crop_size
        if max_left < 0 or max_top < 0:
            raise ValueError(
                f"Crop {self.crop_size} exceeds frame size {width}x{height}"
            )
        if not self.deterministic:
            if self.facet_probability > 0.0 and frame is not None:
                if torch.rand(()).item() < self.facet_probability:
                    point = self._facet_point(
                        frame,
                        width,
                        height,
                        lambda n: int(torch.randint(n, (1,)).item()),
                    )
                    if point is not None:
                        return self._origin_around(
                            *point,
                            max_left,
                            max_top,
                            lambda low, high: int(
                                torch.randint(low, high + 1, (1,)).item()
                            ),
                        )
            if torch.rand(()).item() < self.foreground_probability and np.any(
                primary_mask
            ):
                points = np.argwhere(primary_mask)
                point = points[int(torch.randint(len(points), (1,)).item())]
                y, x = (int(point[0]), int(point[1]))
                return self._origin_around(
                    x,
                    y,
                    max_left,
                    max_top,
                    lambda low, high: int(torch.randint(low, high + 1, (1,)).item()),
                )
            return (
                int(torch.randint(max_left + 1, (1,)).item()),
                int(torch.randint(max_top + 1, (1,)).item()),
            )
        generator = np.random.default_rng(self.seed + index)
        if self.facet_probability > 0.0 and frame is not None:
            if generator.random() < self.facet_probability:
                point = self._facet_point(
                    frame, width, height, lambda n: int(generator.integers(n))
                )
                if point is not None:
                    return self._origin_around(
                        *point,
                        max_left,
                        max_top,
                        lambda low, high: int(generator.integers(low, high + 1)),
                    )
        candidates = [
            (
                int(generator.integers(max_left + 1)),
                int(generator.integers(max_top + 1)),
            )
            for _ in range(self.deterministic_candidates)
        ]
        return max(
            candidates,
            key=lambda origin: primary_mask[
                origin[1] : origin[1] + self.crop_size,
                origin[0] : origin[0] + self.crop_size,
            ].sum(),
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        stem = self.stems[index // self.patches_per_frame]
        frame = self.frames[stem]
        width = int(frame["width"])
        height = int(frame["height"])
        stored, stored_names, real_frame = self._load_frame(stem, frame)
        if stored_names != self.stored_channel_names:
            reordered = np.zeros(
                (len(self.stored_channel_names), stored.shape[1], stored.shape[2]),
                dtype=np.uint8,
            )
            index_by_name = {name: idx for idx, name in enumerate(stored_names)}
            for target_idx, channel_name in enumerate(self.stored_channel_names):
                source_idx = index_by_name.get(channel_name)
                if source_idx is not None:
                    reordered[target_idx] = stored[source_idx]
            stored = reordered
        primary_indices = [
            self.stored_channel_names.index(name)
            for name in ("structure", "grating")
            if name in self.stored_channel_names
        ]
        if primary_indices:
            primary_mask = np.any(stored[primary_indices] != 0, axis=0)
        else:
            primary_mask = np.any(stored != 0, axis=0)
        left, top = self._crop_origin(index, width, height, primary_mask, frame)
        box = (left, top, left + self.crop_size, top + self.crop_size)
        stored_crop = stored[:, top : box[3], left : box[2]]
        layout = assemble_conditioning(
            stored_crop, self.stored_channel_names, frame, box,
            self.channel_names, self.conditioning_policy,
        )
        if layout.shape[0] != len(self.channel_names):
            raise ValueError(f"Unexpected loaded layout channel count for {stem}")
        real = rgb_tensor(real_frame[top : box[3], left : box[2]])
        numeric = frame.get("numeric") or [0.0, 0.0, 0.0]
        numeric_valid = frame.get("numeric_valid") or [0.0, 0.0, 0.0]
        return {
            "layout": torch.from_numpy(np.ascontiguousarray(layout)),
            "real": real,
            "camera_id": torch.tensor(int(frame.get("camera_id", 0)), dtype=torch.long),
            "illumination_id": torch.tensor(
                int(frame.get("illumination_id", 0)), dtype=torch.long
            ),
            "color_id": torch.tensor(int(frame.get("color_id", 0)), dtype=torch.long),
            "numeric": torch.tensor(numeric, dtype=torch.float32),
            "numeric_valid": torch.tensor(numeric_valid, dtype=torch.float32),
            "stem": stem,
            "crop_xy": torch.tensor((left, top), dtype=torch.int32),
        }
