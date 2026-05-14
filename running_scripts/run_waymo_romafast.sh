#!/bin/bash
set -euo pipefail

Device=6
num_pts=512
window_size=20
tracking_conf=0.7
anchor_imgs_per_window=2
loop_conf=0.5
pgo_noise=0.1

data_root="/mnt/bt/dengjunyuan/datasets/waymo/dataset"
save_root_base="/mnt/bt/dengjunyuan/experiments/pix_romafast_nodynamic_${window_size}windows_${anchor_imgs_per_window}an_${num_pts}pts_${tracking_conf}tf_${loop_conf}lp_${pgo_noise}noise/waymo"

# 逆序遍历 data_root 下的一级子目录
while IFS= read -r scene_dir; do
    [[ -d "$scene_dir" ]] || continue

    scene="$(basename "$scene_dir")"

    echo "==================== Running ${scene} on device ${Device} ===================="
    echo "==================== save_path = ${save_root_base}/${scene} ===================="

    CUDA_VISIBLE_DEVICES=${Device} python example_roma_romafast_mathing.py \
        --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin"  \
        --data_path "${data_root}/${scene}/image" \
        --save_path "${save_root_base}/${scene}" \
        --running_keyframe \
        --window_size ${window_size}  \
        --anchor_imgs_per_window ${anchor_imgs_per_window} \
        --coarse_loop \
        --num_points ${num_pts} \
        --tracking_conf ${tracking_conf} \
        --loop_conf ${loop_conf} \
        --pgo_noise ${pgo_noise}
done < <(find "$data_root" -mindepth 1 -maxdepth 1 -type d -printf '%p\n'| sed -n '1,9p')
