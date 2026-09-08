"""Adapter for the processed Hypersim export used by the native Pi3 trainer."""

from __future__ import annotations

import hashlib
import json
import os.path as osp
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .augmentation import get_image_augmentation
from .ranking import compute_ranking
from .vggt_base_dataset import Vggt_BaseDataset


def _load_depth(path: Path) -> np.ndarray:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            key = "data" if "data" in loaded else loaded.files[0]
            depth = np.asarray(loaded[key], dtype=np.float32)
        finally:
            loaded.close()
    else:
        depth = np.asarray(loaded, dtype=np.float32)
    return np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)


@lru_cache(maxsize=64)
def _rectification_maps(height: int, width: int, intrinsic_key: tuple[float, ...]):
    """Build the inverse-warp map from a zero-skew canvas to the source image."""
    intrinsic = np.asarray(intrinsic_key, dtype=np.float64).reshape(3, 3)
    rectified_intrinsic = intrinsic.copy()
    rectified_intrinsic[0, 1] = 0.0
    rectified_intrinsic[1, 0] = 0.0

    rectified_to_source = intrinsic @ np.linalg.inv(rectified_intrinsic)
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=0).reshape(3, -1)
    source_h = rectified_to_source @ pixels
    source_x = (source_h[0] / source_h[2]).reshape(height, width).astype(np.float32)
    source_y = (source_h[1] / source_h[2]).reshape(height, width).astype(np.float32)
    in_bounds = (
        np.isfinite(source_x)
        & np.isfinite(source_y)
        & (source_x >= 0.0)
        & (source_x <= width - 1)
        & (source_y >= 0.0)
        & (source_y <= height - 1)
    )
    return source_x, source_y, in_bounds, rectified_intrinsic.astype(np.float32)


def rectify_skewed_intrinsics(
    image: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rectify K skew while preserving camera rays and camera-Z depth.

    RGB uses bilinear sampling. Depth and its validity mask use the identical
    coordinate map with nearest-neighbour sampling, which avoids mixing depths
    across discontinuities. Pixels mapped outside the source canvas are invalid.
    """
    if image.shape[:2] != depth.shape:
        raise ValueError("RGB and depth must have the same height and width")
    if intrinsic.shape != (3, 3):
        raise ValueError("intrinsic must have shape (3, 3)")

    clean_depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    source_valid = clean_depth > 0
    intrinsic = intrinsic.astype(np.float32, copy=True)

    # Preserve zero-skew samples byte-for-byte apart from the existing invalid
    # depth cleanup. This is both faster and a strict regression guarantee.
    if intrinsic[0, 1] == 0.0 and intrinsic[1, 0] == 0.0:
        return image, clean_depth, intrinsic, source_valid

    height, width = depth.shape
    map_x, map_y, geometric_valid, rectified_intrinsic = _rectification_maps(
        height, width, tuple(float(x) for x in intrinsic.reshape(-1))
    )
    rectified_image = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rectified_depth = cv2.remap(
        clean_depth,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rectified_source_valid = cv2.remap(
        source_valid.astype(np.uint8),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    rectified_valid = geometric_valid & rectified_source_valid
    rectified_depth[~rectified_valid] = 0.0
    rectified_image[~geometric_valid] = 0
    return rectified_image, rectified_depth, rectified_intrinsic.copy(), rectified_valid


class HypersimDataset(Vggt_BaseDataset):
    """Expose processed Hypersim through ``Vggt_BaseDataset.__getitem__``.

    The export stores metric camera-Z depth, OpenCV camera poses, and one K per
    frame.  Scene-level hashing keeps train/eval disjoint and reproducible.
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        eval_scene_count: int = 10,
        split_seed: int = 42,
        samples_per_scene: int = 1000,
        top_k: int = 64,
        common_config=None,
        aug_seed: int = 37,
        scene_id: str | None = None,
        **_,
    ):
        if common_config is None:
            raise ValueError("common_config is required")

        root = Path(data_root)
        if (root / "hypersim").is_dir():
            root = root / "hypersim"
        scenes = sorted(
            p for p in root.iterdir()
            if p.is_dir() and (p / "meta.json").is_file() and (p / "pose.npz").is_file()
        )
        if scene_id is not None:
            scenes = [p for p in scenes if p.name == scene_id]
        else:
            if not 0 < eval_scene_count < len(scenes):
                raise ValueError(
                    f"eval_scene_count must be in [1, {len(scenes) - 1}], got {eval_scene_count}"
                )
            scenes.sort(key=lambda p: hashlib.sha256(f"{split_seed}:{p.name}".encode()).digest())
            eval_scenes, train_scenes = scenes[:eval_scene_count], scenes[eval_scene_count:]
            if split.lower() == "train":
                scenes = train_scenes
            elif split.lower() in {"val", "eval", "test"}:
                scenes = eval_scenes
            else:
                raise ValueError("split must be train, val, eval, or test")
            scenes.sort()
        if not scenes:
            raise FileNotFoundError(f"no processed Hypersim scenes found in {root}")

        self.root = root
        self.scenes = scenes
        self.samples_per_scene = int(samples_per_scene)
        self.full_idxs = list(range(len(scenes) * self.samples_per_scene))
        self.dataset_label = "Hypersim"
        self.rotation = None
        self.top_k = int(top_k)
        self.random_rank = bool(common_config.random_rank)

        self.cojitter = common_config.augs.cojitter
        self.cojitter_ratio = common_config.augs.cojitter_ratio
        self.image_aug = get_image_augmentation(
            color_jitter=common_config.augs.color_jitter,
            gray_scale=common_config.augs.gray_scale,
            gau_blur=common_config.augs.gau_blur,
        )
        self.fixed_num_images = common_config.fix_img_num
        self.fixed_aspect_ratio = common_config.fix_aspect_ratio
        self.load_track = common_config.load_track
        self.track_num = common_config.track_num
        self.training = common_config.training
        self.img_size = common_config.img_size
        self.patch_size = common_config.patch_size
        self.aug_scale = common_config.augs.scales
        self.rescale = common_config.rescale
        self.rescale_aug = common_config.rescale_aug
        self.landscape_check = common_config.landscape_check
        self.debug = bool(common_config.get("debug", False))
        self.seed = aug_seed
        self._resolutions = []

    def __repr__(self) -> str:
        return (
            f"HypersimDataset(root={str(self.root)!r}, scenes={len(self.scenes)}, "
            f"samples_per_scene={self.samples_per_scene})"
        )

    @lru_cache(maxsize=8)
    def _scene_data(self, scene_path: str):
        scene = Path(scene_path)
        with open(scene / "meta.json", "r", encoding="utf-8") as handle:
            frames = json.load(handle)["frames"]
        with np.load(scene / "pose.npz", allow_pickle=False) as archive:
            intrinsics = archive["intrinsics"].astype(np.float32, copy=True)
            if "world_to_camera" in archive:
                world_to_camera = archive["world_to_camera"].astype(np.float32, copy=True)
            else:
                world_to_camera = np.linalg.inv(
                    archive["camera_to_world"].astype(np.float32, copy=True)
                ).astype(np.float32)
        if not (len(frames) == len(intrinsics) == len(world_to_camera)):
            raise ValueError(f"inconsistent frame metadata in {scene}")
        return frames, intrinsics, world_to_camera

    def _get_views(self, index: int, num: int):
        scene = self.scenes[index // self.samples_per_scene]
        frames, intrinsics, world_to_camera = self._scene_data(str(scene))
        frame_count = len(frames)
        if frame_count < 2:
            raise ValueError(f"scene {scene.name} has fewer than two frames")

        anchor = index % frame_count
        ranking = compute_ranking(world_to_camera, anchor)[0]
        top_k_max = min(frame_count, max(num, self.top_k))
        if self.random_rank and top_k_max > num:
            top_k = int(self._rng.integers(num, top_k_max + 1))
        else:
            top_k = top_k_max
        candidates = ranking[1:top_k]
        replace = len(candidates) < num - 1
        selected = [anchor]
        selected.extend(self._rng.choice(candidates, size=num - 1, replace=replace).tolist())

        views = []
        for frame_index in selected:
            frame = frames[frame_index]
            color_path = scene / frame["color"]
            depth_path = scene / frame["depth"]
            image = np.asarray(Image.open(color_path).convert("RGB")).copy()
            depth = _load_depth(depth_path)
            if image.shape[:2] != depth.shape:
                raise ValueError(f"RGB/depth size mismatch for {frame['frame_id']}")
            image, depth, intrinsic, rectified_valid = rectify_skewed_intrinsics(
                image, depth, intrinsics[frame_index]
            )
            views.append(
                dict(
                    img=image,
                    depthmap=depth,
                    camera_pose=world_to_camera[frame_index, :3],
                    camera_intrinsics=intrinsic,
                    rectified_valid_mask=rectified_valid,
                    original_size=np.asarray(depth.shape, dtype=np.int32),
                    label=osp.relpath(color_path, self.root),
                    instance=frame["frame_id"],
                    filepath=str(color_path),
                )
            )
        return views
