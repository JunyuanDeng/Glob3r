#!/bin/bash
set -euo pipefail

Device=0
num_pts=512
window_size=60
tracking_conf=0.5
min_overlap=0.2

data_root="/mnt/bt/dengjunyuan/datasets/mipnerf"
save_root_base="/mnt/bt/dengjunyuan/experiments/pix_dynamic_${window_size}windows_${min_overlap}op_${num_pts}pts_${tracking_conf}tf/mipnerf"

# 逆序遍历 data_root 下的一级子目录
while IFS= read -r scene_dir; do
    [[ -d "$scene_dir" ]] || continue

    scene="$(basename "$scene_dir")"

    echo "==================== Running ${scene} ===================="
    echo "==================== save_path = ${save_root_base}/${scene} ===================="

    CUDA_VISIBLE_DEVICES=${Device} python example_roma_dynamic.py \
        --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin" \
        --data_path "${data_root}/${scene}/images_4" \
        --save_path "${save_root_base}/${scene}" \
        --running_keyframe \
        --window_size ${window_size} \
        --min_overlap ${min_overlap} \
        --num_points ${num_pts} \
        --tracking_conf ${tracking_conf} \
        --loop_conf 0.5
done < <(find "$data_root" -mindepth 1 -maxdepth 1 -type d -printf '%p\n' | sort -r | sed -n '1,100p')
