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
export QT_QPA_PLATFORM=offscreen



for scene in "${scenes[@]}"; do
    mkdir -p /mnt/bt/dengjunyuan/Programmes/Pi3X/glomap_workspace_pinhole2/tnt/${scene}
    colmap automatic_reconstructor \
        --image_path "${data_root}/${scene}" \
        --workspace_path /mnt/bt/dengjunyuan/Programmes/Pi3X/glomap_workspace_pinhole2/tnt/${scene} \
        --use_gpu 1 \
        --mapper global \
        --single_camera 1 \
        --camera_model SIMPLE_PINHOLE

done