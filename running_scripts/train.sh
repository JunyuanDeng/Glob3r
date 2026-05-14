#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export TORCH_HOME=/mnt/bt/dengjunyuan/weight/
export HF_HOME=/mnt/bt/dengjunyuan/weight/huggingface 
export HF_TOKEN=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
# export PATH="$PATH:/mnt/bt/dengjunyuan/cuda/cuda-11.8/bin"
# export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/mnt/bt/dengjunyuan/cuda/cuda-11.8/lib64"
export HYDRA_FULL_ERROR=1

source /mnt/bt/dengjunyuan/miniconda/etc/profile.d/conda.sh
conda activate VGGT

echo “Num of Machines:${WORLD_SIZE}”  
echo “Total GPU Nums:${NUM_PROCESS}”  


# Launch Training
# accelerate launch --config_file configs/accelerate/ddp.yaml \
#     --num_processes 8 \
#     --num_machines 1 \
#     scripts/train_pi3.py \
#     train=train_pi3_continue_finetune\
#     name=pi3_continue_finetune \
#     train.max_img_per_gpu=24



# accelerate launch --config_file configs/accelerate/ddp.yaml \
#     --num_processes 24 \
#     --num_machines 3 \
#     --machine_rank=$RANK \
#     --main_process_ip=$MASTER_ADDR \
#     --main_process_port=$MASTER_PORT \
#     scripts/train_pi3.py \
#     train=train_pi3_geo_matching_refinev2\
#     name=pi3_geo_matching_refinev2\
#     train.max_img_per_gpu=24

# accelerate launch --config_file configs/accelerate/ddp.yaml \
#     --num_processes 32 \
#     --num_machines 4 \
#     --machine_rank=$RANK \
#     --main_process_ip=$MASTER_ADDR \
#     --main_process_port=$MASTER_PORT \
#     scripts/train_pi3.py \
#     train=train_pi3x_matching_coarse \
#     name=pi3x_matching_coarse_v2 \
#     train.max_img_per_gpu=24


accelerate launch --config_file configs/accelerate/ddp.yaml \
    --num_processes 16 \
    --num_machines 2 \
    --machine_rank=$RANK \
    --main_process_ip=$MASTER_ADDR \
    --main_process_port=$MASTER_PORT \
    scripts/train_pi3.py \
    train=train_pi3x_matching_refine \
    name=pi3x_matching_refine_v2 \
    train.max_img_per_gpu=24