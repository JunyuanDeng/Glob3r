#!/usr/bin/env python3
"""Full-frame geometry and native-dataset audit for Hypersim skew rectification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_vggt.hypersim_dataset import (
    HypersimDataset,
    _load_depth,
    _rectification_maps,
    rectify_skewed_intrinsics,
)


def reprojection_error_px(original_k: np.ndarray, rectified_k: np.ndarray, height: int, width: int) -> float:
    xs = np.linspace(0, width - 1, 17)
    ys = np.linspace(0, height - 1, 17)
    xx, yy = np.meshgrid(xs, ys)
    rect_pixels = np.stack((xx.ravel(), yy.ravel(), np.ones(xx.size)))
    source_pixels = original_k.astype(np.float64) @ np.linalg.inv(rectified_k) @ rect_pixels
    source_pixels /= source_pixels[2:3]
    rect_rays = np.linalg.inv(rectified_k.astype(np.float64)) @ rect_pixels
    reprojection = original_k.astype(np.float64) @ rect_rays
    reprojection /= reprojection[2:3]
    return float(np.linalg.norm(reprojection[:2] - source_pixels[:2], axis=0).max())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="/mnt/jfs-hdd/dataset/processed/hypersim/512_center_crop",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--zero-skew-samples", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    scene_root = root / "hypersim" if (root / "hypersim").is_dir() else root
    all_scenes = sorted(p for p in scene_root.iterdir() if (p / "pose.npz").is_file())
    affected = []
    total_frames = 0
    zero_skew_frames = []
    for scene in all_scenes:
        with np.load(scene / "pose.npz", allow_pickle=False) as archive:
            intrinsics = archive["intrinsics"].astype(np.float32, copy=True)
        total_frames += len(intrinsics)
        skewed = np.flatnonzero((intrinsics[:, 0, 1] != 0) | (intrinsics[:, 1, 0] != 0))
        if len(skewed):
            affected.append((scene, skewed.tolist()))
        elif len(zero_skew_frames) < args.zero_skew_samples:
            zero_skew_frames.extend((scene, i) for i in range(len(intrinsics)))
            zero_skew_frames = zero_skew_frames[: args.zero_skew_samples]

    report = {
        "dataset_scenes": len(all_scenes),
        "dataset_frames": total_frames,
        "affected_scenes": len(affected),
        "affected_frames": sum(len(indices) for _, indices in affected),
        "skew_source": "stored intrinsics in processed pose.npz (adapter input)",
        "zero_skew_regression_samples": 0,
        "zero_skew_regression_failures": 0,
        "scenes": {},
    }

    for scene, frame_index in zero_skew_frames:
        meta = json.loads((scene / "meta.json").read_text())
        frame = meta["frames"][frame_index]
        image = np.asarray(Image.open(scene / frame["color"]).convert("RGB")).copy()
        depth = _load_depth(scene / frame["depth"])
        with np.load(scene / "pose.npz", allow_pickle=False) as archive:
            intrinsic = archive["intrinsics"][frame_index].astype(np.float32, copy=True)
        out_image, out_depth, out_k, _ = rectify_skewed_intrinsics(image, depth, intrinsic)
        report["zero_skew_regression_samples"] += 1
        if not (
            np.array_equal(out_image, image)
            and np.array_equal(out_depth, depth)
            and np.array_equal(out_k, intrinsic)
        ):
            report["zero_skew_regression_failures"] += 1

    for scene, indices in affected:
        meta = json.loads((scene / "meta.json").read_text())
        with np.load(scene / "pose.npz", allow_pickle=False) as archive:
            intrinsics = archive["intrinsics"].astype(np.float32, copy=True)
        scene_report = {
            "frames": len(indices),
            "exceptions": 0,
            "post_rectification_nonzero_skew": 0,
            "max_reprojection_error_px": 0.0,
            "out_of_bounds_pixels": 0,
            "out_of_bounds_mask_violations": 0,
            "validity_mismatches": 0,
            "depth_boundary_interpolation_violations": 0,
            "min_positive_depth_m": float("inf"),
            "max_depth_m": 0.0,
        }
        for frame_index in indices:
            frame = meta["frames"][frame_index]
            try:
                image = np.asarray(Image.open(scene / frame["color"]).convert("RGB")).copy()
                depth = _load_depth(scene / frame["depth"])
                out_image, out_depth, out_k, valid = rectify_skewed_intrinsics(
                    image, depth, intrinsics[frame_index]
                )
                _, _, geometric_valid, _ = _rectification_maps(
                    depth.shape[0],
                    depth.shape[1],
                    tuple(float(x) for x in intrinsics[frame_index].reshape(-1)),
                )
                scene_report["post_rectification_nonzero_skew"] += int(
                    out_k[0, 1] != 0 or out_k[1, 0] != 0
                )
                scene_report["max_reprojection_error_px"] = max(
                    scene_report["max_reprojection_error_px"],
                    reprojection_error_px(intrinsics[frame_index], out_k, *depth.shape),
                )
                scene_report["out_of_bounds_pixels"] += int((~geometric_valid).sum())
                scene_report["out_of_bounds_mask_violations"] += int(
                    np.count_nonzero(valid[~geometric_valid])
                    + np.count_nonzero(out_depth[~geometric_valid])
                )
                scene_report["validity_mismatches"] += int(
                    np.count_nonzero(valid != (out_depth > 0))
                )
                unique_source = np.unique(depth[depth > 0])
                unique_output = np.unique(out_depth[valid])
                scene_report["depth_boundary_interpolation_violations"] += int(
                    np.count_nonzero(~np.isin(unique_output, unique_source, assume_unique=True))
                )
                if valid.any():
                    scene_report["min_positive_depth_m"] = min(
                        scene_report["min_positive_depth_m"], float(out_depth[valid].min())
                    )
                    scene_report["max_depth_m"] = max(
                        scene_report["max_depth_m"], float(out_depth[valid].max())
                    )
            except Exception:
                scene_report["exceptions"] += 1

        # Exercise the complete native Vggt_BaseDataset path once per anchor.
        common = OmegaConf.load("configs/data/hypersim.yaml").data.test.common_config
        dataset = HypersimDataset(
            data_root=str(root),
            split="train",
            scene_id=scene.name,
            samples_per_scene=len(indices),
            top_k=64,
            common_config=common,
            aug_seed=666,
        )
        interface_exceptions = 0
        for anchor in range(len(indices)):
            try:
                sample = dataset[(anchor, 1.0, 2)]
                if sample["camera_intrinsics"][:, 0, 1].abs().max().item() != 0:
                    interface_exceptions += 1
            except Exception:
                interface_exceptions += 1
        scene_report["native_interface_anchors"] = len(indices)
        scene_report["native_interface_exceptions"] = interface_exceptions
        report["scenes"][scene.name] = scene_report

    report["max_reprojection_error_px"] = max(
        item["max_reprojection_error_px"] for item in report["scenes"].values()
    )
    report["total_exceptions"] = sum(
        item["exceptions"] + item["native_interface_exceptions"]
        for item in report["scenes"].values()
    )
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
