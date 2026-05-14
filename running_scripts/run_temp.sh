#!/bin/bash

# TNT Advanced / Intermediate 场景列表（按需调整）
scenes=(
# Common extended scenes (from "TNT Advanced" or custom captures)
"Barn" "Caterpillar" "Church" "Courthouse" "Ignatius" "Meetingroom"

# Original Intermediate (9)
"Family" "Francis" "Horse" "Lighthouse" "M60" "Panther" "Playground" "Temple" "Train"

# Original Advanced (7) — 注意：有些系统把 Barn/Courthouse 归为 Advanced-like
"Auditorium" "Ballroom" "Courtroom" "Museum" "Palace" "Truck"


)




data_root="/mnt/bt/dengjunyuan/datasets/tanks_and_temples/image_set"
save_root="/mnt/bt/dengjunyuan/experiments/pix_dyna_interval_10windows/tnt"

for scene in "${scenes[@]}"; do
    echo "==================== Running ${scene} ===================="
    CUDA_VISIBLE_DEVICES=0 python example_roma_sfm.py \
        --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin" \
        --data_path "${data_root}/${scene}" \
        --save_path "${save_root}/${scene}" \
        --window_size 10 \
        --anchor_imgs_per_window 1 \
        --loop_conf 0.5 \
        --num_points 512 \
        --tracking_conf 0.5

done