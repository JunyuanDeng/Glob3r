#!/bin/bash

Device=0
num_pts=256
window_size=10
tracking_conf=0.5
anchor_imgs_per_window=1
loop_conf=0.5
pgo_noise=0.1

data_root="/mnt/bt/dengjunyuan/datasets/kitti/dataset/sequences"
save_root_base="/mnt/bt/dengjunyuan/experiments/pix_romafast_nodynamic_${window_size}windows_${anchor_imgs_per_window}an_${num_pts}pts_${tracking_conf}tf_${loop_conf}lp_${pgo_noise}noise/kitti"

# 遍历序列 00 到 10
for i in $(seq 00 10); do
    scene=$(printf "%02d" "$i")
    # if [ "$i" -eq 1 ]; then
    # CUDA_VISIBLE_DEVICES=${Device} python example_roma.py \
    #     --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin"  \
    #     --data_path "${data_root}/${scene}/image_2" \
    #     --save_path "${save_root_base}/${scene}" \
    #     --running_keyframe \
    #     --window_size 3 \
    #     --anchor_imgs_per_window 1 \
    #     --coarse_loop \
    #     --num_points ${num_pts} \
    #     --loop_conf 0.5 \
    #     --tracking_conf ${tracking_conf}
    #     continue
    # fi
    # 格式化为两位数，例如 0 -> "00", 5 -> "05", 10 -> "10"
    
    
    echo "==================== Running ${scene} on device ${Device} ===================="
    echo "==================== Saving to ${save_root_base}/${scene} ===================="
    CUDA_VISIBLE_DEVICES=${Device} python example_roma_romafast_mathing.py \
        --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin"  \
        --data_path "${data_root}/${scene}/image_2" \
        --save_path "${save_root_base}/${scene}" \
        --running_keyframe \
        --window_size ${window_size}  \
        --anchor_imgs_per_window ${anchor_imgs_per_window} \
        --coarse_loop \
        --num_points ${num_pts} \
        --loop_conf ${loop_conf} \
        --tracking_conf ${tracking_conf} \
        --pgo_noise ${pgo_noise}
done