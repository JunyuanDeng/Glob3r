#!/bin/bash

# TNT Advanced / Intermediate 场景列表（按需调整）
scenes=(
"courtyard" "delivery_area" "electro" "facade" "kicker" "meadow"
"office" "pipes" "playground" "relief" "relief_2" "terrace" "terrains"
)


Device=1
num_pts=512
window_size=60
tracking_conf=0.5
min_overlap=0.2


data_root="/mnt/bt/dengjunyuan/datasets/eth3d"
save_root="/mnt/bt/dengjunyuan/experiments/pix_dynamic_${window_size}windows_${min_overlap}op_${num_pts}pts_${tracking_conf}tf_${loop_conf}lp_coarse/eth3d"

export QT_QPA_PLATFORM=offscreen



for scene in "${scenes[@]}"; do
    mkdir -p /mnt/bt/dengjunyuan/Programmes/Pi3X/glomap_workspace_pinhole/colmap_eth/${scene}
    colmap automatic_reconstructor \
        --image_path "${data_root}/${scene}/images/dslr_images_undistorted" \
        --workspace_path /mnt/bt/dengjunyuan/Programmes/Pi3X/glomap_workspace_pinhole/colmap_eth/${scene} \
        --use_gpu 0 \
        --camera_model SIMPLE_PINHOLE

done