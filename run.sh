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
save_root="/mnt/bt/dengjunyuan/experiments/pi3x_nodis_10window1an0.05dc/tnt"

for scene in "${scenes[@]}"; do
    echo "==================== Running ${scene} ===================="
    CUDA_VISIBLE_DEVICES=1 python example_roma.py \
        --data_path "${data_root}/${scene}" \
        --save_path "${save_root}/${scene}" \
        --running_keyframe \
        --window_size 10 \
        --anchor_imgs_per_window 1 \
        --loop_conf 0.5 \
        --depth_conf 0.05
done