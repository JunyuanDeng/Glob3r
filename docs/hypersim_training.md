## Native Pi3X training on Hypersim

The entry point remains `scripts/train_pi3.py`; Hydra instantiates
`Pi3Trainer`, `Pi3X`, and `Pi3Loss`. The Hypersim adapter subclasses the
existing `Vggt_BaseDataset`, so resizing, intrinsic updates, point-map
construction, warp supervision, dynamic batching, and collation stay on the
repository's original path.

The processed dataset contains OpenCV camera-Z depth in metres, camera-to-world
and world-to-camera transforms with metric translations, and a per-frame
intrinsic matrix. Invalid depth means non-finite, non-positive, or removed by
the original resize/crop path. The split is scene-disjoint: SHA256 of
`42:<scene-id>` chooses 10 evaluation scenes and the remaining 447 training
scenes.

Seven processed scenes store a non-zero intrinsic skew directly in
`pose.npz`. The adapter rectifies these frames onto a zero-skew canvas with
the inverse map `p_source ~ K_source @ inv(K_rectified) @ p_rectified`. RGB is
sampled bilinearly; camera-Z depth and its validity mask use the same map with
nearest-neighbour sampling so depth discontinuities are not blended. Pixels
mapping outside the source canvas are invalid and have zero depth. Frames
whose stored intrinsics already have zero skew take a strict identity path.

Audit the rectification and persisted optimizer update count with:

```bash
python scripts/audit_hypersim_skew.py --output skew-audit.json
python scripts/audit_optimizer_steps.py /path/to/checkpoint --expected 100000
```

`coarse_epe_px` is an evaluation-only endpoint error for the native
`coarse_matching_AB.warp_AB` output. Prediction and ground truth are compared
directly in normalized target-image coordinates (no scale, pose, or similarity
alignment), converted to pixels with `dx*(W-1)/2` and `dy*(H-1)/2`, then
Euclidean distance is averaged. Its valid mask is exactly the native coarse
warp-regression mask: downsampled `warp_conf > 0.999` and interpolated
`warp_mask > 0.999`. `coarse_epe_valid` records the globally reduced point
count. The metric does not contribute to `total_loss`.

Formal four-GPU launch (100,000 optimizer steps):

```bash
docker build -f Dockerfile.train -t glob3r-pi3x-train:$(git rev-parse --short HEAD) .
RUN_NAME=pi3x-hypersim-100k bash scripts/train_pi3x_hypersim_4gpu.sh
```

For a smoke run, append overrides such as
`train.iters_per_epoch=2 test.iters_per_test=1 name=pi3x-hypersim-smoke`.
