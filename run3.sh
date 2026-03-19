#!/bin/bash
set -euo pipefail

data_root="/mnt/bt/dengjunyuan/datasets/waymo/dataset"
save_root_base="/mnt/bt/dengjunyuan/experiments/pix_roma_newlp_20window2an0.5dc0.85tc/waymo"

# 逆序遍历 data_root 下的一级子目录
while IFS= read -r scene_dir; do
    [[ -d "$scene_dir" ]] || continue

    scene="$(basename "$scene_dir")"

    echo "==================== Running ${scene} ===================="
    echo "==================== save_path = ${save_root_base}/${scene} ===================="

    CUDA_VISIBLE_DEVICES=1 python example_roma.py \
        --data_path "${data_root}/${scene}/image" \
        --save_path "${save_root_base}/${scene}" \
        --running_keyframe \
        --window_size 20 \
        --anchor_imgs_per_window 2 \
        --coarse_loop \
        --depth_conf 0.5 \
        --tracking_conf 0.85
done < <(find "$data_root" -mindepth 1 -maxdepth 1 -type d -printf '%p\n' | sed -n '1,3p')
