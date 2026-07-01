#!/bin/bash

set -e
# set -x

CUDA_VISIBLE_DEVICES=0 python train.py \
    --dataset_name 'cifar100' \
    --batch_size 128 \
    --grad_from_block 11 \
    --epochs 160 \
    --num_workers 8 \
    --use_ssb_splits \
    --sup_weight 0.35 \
    --weight_decay 5e-5 \
    --transform 'imagenet' \
    --lr 0.001 \
    --eval_funcs 'v2' \
    --warmup_teacher_temp 0.07 \
    --teacher_temp 0.04 \
    --warmup_teacher_temp_epochs 30 \
    --memax_weight 4 \
    --exp_name cifar100_simgcd \
    --exp_comment cifar100_cluster_loss_0.7_lr_0.001_LASTViT
    # --checkpoint_path '/home/dell/ltl/SimGCD/dev_outputs/simgcd/log/cifar100_cluster_loss_0.7_K_150/checkpoints/model.pt' \
    
    # 原参数：
    # --lr 0.1 用LASTViT时