#!/bin/bash
set -euo pipefail

data_root="/mnt/bt/dengjunyuan/datasets/mipnerf"
save_root_base="/mnt/bt/dengjunyuan/experiments/pix_roma_newlp_5window1an/mipnerf"

# 逆序遍历 data_root 下的一级子目录
while IFS= read -r scene_dir; do
    [[ -d "$scene_dir" ]] || continue

    scene="$(basename "$scene_dir")"

    echo "==================== Running ${scene} ===================="
    echo "==================== save_path = ${save_root_base}/${scene} ===================="

    CUDA_VISIBLE_DEVICES=0 python example_roma.py \
        --data_path "${data_root}/${scene}/images_8" \
        --save_path "${save_root_base}/${scene}" \
        --running_keyframe \
        --window_size 5 \
        --anchor_imgs_per_window 3 \
        --coarse_loop 
done < <(find "$data_root" -mindepth 1 -maxdepth 1 -type d -printf '%p\n' | sort -r | sed -n '1,2p')
