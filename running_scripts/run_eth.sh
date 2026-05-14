#!/bin/bash
set -euo pipefail

Device=3
num_pts=1024
window_size=20
tracking_conf=0.3
min_overlap=0.2
loop_conf=0.2

data_root="/mnt/bt/dengjunyuan/datasets/eth3d"
save_root="/mnt/bt/dengjunyuan/experiments/pix_dynamic_${window_size}windows_${min_overlap}op_${num_pts}pts_${tracking_conf}tf_${loop_conf}lp/eth3d"

scenes=(
"courtyard" "delivery_area" "electro" "facade" "kicker" "meadow"
"office" "pipes" "playground" "relief" "relief_2" "terrace" "terrains"
)




for scene in "${scenes[@]}"; do
    echo "==================== Running ${scene} ===================="
    echo "==================== Saving to ${save_root}/${scene} ===================="

    if CUDA_VISIBLE_DEVICES=${Device} python example_roma_dynamic_sfm.py \
        --ckpt "/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine_v2/ckpts/best_model/pytorch_model.bin" \
        --data_path "${data_root}/${scene}/images/dslr_images_undistorted" \
        --save_path "${save_root}/${scene}" \
        --running_keyframe \
        --window_size ${window_size} \
        --min_overlap ${min_overlap} \
        --loop_conf ${loop_conf} \
        --num_points ${num_pts} \
        --tracking_conf ${tracking_conf} \
        --save_dense \
        --plot_matching
    then
        echo "[OK] ${scene}"
    else
        echo "[FAIL] ${scene}, continue..."
        # 可选：继续跑前清理/记录日志等
    fi
done
