#!/bin/bash

data_root="/mnt/bt/dengjunyuan/datasets/kitti/dataset/sequences"
save_root_base="/mnt/bt/dengjunyuan/experiments/pi3x_roma_newlp_20window1an/kitti"

# 遍历序列 00 到 10
for i in $(seq 02 02); do
    if [ "$i" -eq 1 ]; then
        continue
    fi
    # 格式化为两位数，例如 0 -> "00", 5 -> "05", 10 -> "10"
    scene=$(printf "%02d" "$i")
    
    echo "==================== Running ${scene} ===================="
    
    CUDA_VISIBLE_DEVICES=0 python example_roma.py \
        --data_path "${data_root}/${scene}/image_2" \
        --save_path "${save_root_base}/${scene}" \
        --running_keyframe \
        --window_size 20 \
        --anchor_imgs_per_window 1 \
        --coarse_loop 
done

