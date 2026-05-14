#!/bin/bash

# TNT Advanced / Intermediate 场景列表（按需调整）
scenes=(
# Common extended scenes (from "TNT Advanced" or custom captures)
"rgbd_dataset_freiburg1_360"
"rgbd_dataset_freiburg1_desk"
"rgbd_dataset_freiburg1_desk2"
"rgbd_dataset_freiburg1_floor"
"rgbd_dataset_freiburg1_plant"
"rgbd_dataset_freiburg1_room"
"rgbd_dataset_freiburg1_rpy"
"rgbd_dataset_freiburg1_xyz"
"rgbd_dataset_freiburg1_teddy"

)


# scenes=(
# "Barn"
# )

Device=4
num_pts=512
window_size=10
tracking_conf=0.7
min_overlap=0.2
loop_conf=0.5

data_root="/mnt/bt/dengjunyuan/datasets/tunb"
save_root="/mnt/bt/dengjunyuan/experiments/pix_vggt_dynamic_${window_size}windows_${min_overlap}op_${num_pts}pts_${tracking_conf}tf_${loop_conf}lp/tum"





for ((i=${#scenes[@]}-1; i>=0; i--)); do
    scene="${scenes[$i]}"
    echo "==================== Running ${scene} ===================="
    echo "==================== Saving to ${save_root}/${scene} ===================="
    CUDA_VISIBLE_DEVICES=${Device} python example_roma_dynamic_vggt_matching.py \
        --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin" \
        --data_path "${data_root}/${scene}/rgb" \
        --save_path "${save_root}/${scene}" \
        --running_keyframe \
        --window_size ${window_size} \
        --min_overlap ${min_overlap} \
        --loop_conf ${loop_conf} \
        --num_points ${num_pts} \
        --tracking_conf ${tracking_conf} \
        --save_tum_pose

done