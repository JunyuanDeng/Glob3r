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


# scenes=(
# "Barn"
# )

Device=0
num_pts=512
window_size=10
tracking_conf=0.5
min_overlap=0.2


data_root="/mnt/bt/dengjunyuan/datasets/tanks_and_temples/image_set"
save_root="/mnt/bt/dengjunyuan/experiments/pix_romabase_dynamic_${window_size}windows_${min_overlap}op_${num_pts}pts_${tracking_conf}tf/tnt"





for scene in "${scenes[@]}"; do
    echo "==================== Running ${scene} ===================="
    echo "==================== Saving to ${save_root}/${scene} ===================="
    CUDA_VISIBLE_DEVICES=${Device} python example_roma_dynamic_romabase_matching.py \
        --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin" \
        --data_path "${data_root}/${scene}" \
        --save_path "${save_root}/${scene}" \
        --running_keyframe \
        --window_size ${window_size} \
        --min_overlap ${min_overlap} \
        --loop_conf 0.5 \
        --num_points ${num_pts} \
        --tracking_conf ${tracking_conf}

done