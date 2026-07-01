set -e

CUDA_VISIBLE_DEVICES=0 python visual_feature.py \
  --checkpoint_path dev_outputs/simgcd/log/cifar100_cluster_loss_0.7/checkpoints/model.pt \
  --dataset_name cifar100 \
  --split test \
  --num_samples 10000 \
  --num_classes 100 \
  --perplexity 100 \
  --n_iter 2500

# --perplexity < samples / 3 is recommended