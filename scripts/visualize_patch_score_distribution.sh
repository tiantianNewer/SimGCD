set -e

python visualize_patch_score_distribution.py \
    --dataset "cub" \
    --checkpoint "/home/dell/ltl/SimGCD/dev_outputs/simgcd/log/ep50_cub_cluster_loss_0.7/checkpoints/model.pt" \
    --num-classes 200 \
    --cub-root "/home/dell/ltl/Data/dataset/CUB" \
    --batch-size 32 \
    --mask-cache-dir "/home/dell/ltl/SimGCD/dev_outputs/simgcd/cache" \
    --output-plot "/home/dell/ltl/SimGCD/dev_outputs/simgcd/log/visualize_patch_score_distribution/ep50_baseline_LASTViT_cub_dist.png" \
    --output-json "/home/dell/ltl/SimGCD/dev_outputs/simgcd/log/visualize_patch_score_distribution/ep50_baseline_LASTViT_cub_dist.json" \
    # --baseline \
    # --write-mask-cache \