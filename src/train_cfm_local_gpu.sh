#!/bin/bash
#设置SLURM伪环境变量
export SLURM_PROCID=0
export SLURM_LOCALID=0
export SLURM_NTASKS=1
export SLURM_JOB_ID=12345
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500

export CUDA_VISIBLE_DEVICES=4,5,6,7

# GPU debugging version with minimal resources
torchrun --standalone --nnodes=1 --nproc_per_node=4 --master_port=29501 main_pretrain.py \
--data_mode webdataset \
--trainshards /mnt/ht2-nas2/00-model/00-ds/Copernicus-FM/datasets/example-{000000..000004}.tar \
--dataset_size 500 \
--shuffle 20 \
--output_dir ./checkpoints \
--log_dir ./checkpoints/log \
--model mae_vit_base_patch16 \
--norm_pix_loss \
--mask_ratio 0.7 \
--num_workers 2 \
--batch_size 8 \
--epochs 2 \
--warmup_epochs 1 \
--blr 1.5e-4 \
--weight_decay 0.05 \
--distill_size base \
# --dist_url $dist_url \
# --dist_backend 'nccl' \
