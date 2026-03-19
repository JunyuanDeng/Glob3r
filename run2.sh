#!/bin/bash

data_root="/mnt/bt/dengjunyuan/datasets/kitti/dataset/sequences"
save_root_base="/mnt/bt/dengjunyuan/experiments/pix_roma_newlp_10window1an0.4dc0.8tc/kitti"

# 遍历序列 00 到 10
for i in $(seq 00 10); do
    if [ "$i" -eq 1 ]; then
        continue
    fi
    # 格式化为两位数，例如 0 -> "00", 5 -> "05", 10 -> "10"
    scene=$(printf "%02d" "$i")
    
    echo "==================== Running ${scene} ===================="
    
    CUDA_VISIBLE_DEVICES=1 python example_roma.py \
        --data_path "${data_root}/${scene}/image_2" \
        --save_path "${save_root_base}/${scene}" \
        --running_keyframe \
        --window_size 10 \
        --anchor_imgs_per_window 1 \
        --coarse_loop \
        --depth_conf 0.4 \
        --tracking_conf 0.8
done

