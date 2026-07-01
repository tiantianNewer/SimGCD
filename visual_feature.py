import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import exp_root
from data.augmentations import get_transform
from data.get_datasets import get_class_splits, get_datasets
from SimGCD.model.model import DINOHead


def parse_args():
    parser = argparse.ArgumentParser(
        description='t-SNE visualization from a trained SimGCD checkpoint',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to model checkpoint (model.pt).')
    parser.add_argument('--dataset_name', type=str, default='scars',
                        help='options: cifar10, cifar100, imagenet_100, imagenet_1k, cub, scars, aircraft, herbarium_19')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', action='store_true', default=True)
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--split', type=str, default='test', choices=['test', 'unlabelled_train'],
                        help='Which split to visualize.')
    parser.add_argument('--num_samples', type=int, default=3000, help='Maximum number of samples for t-SNE.')
    parser.add_argument('--num_classes', type=int, default=10,
                        help='Randomly sample this many classes before t-SNE. Set <=0 to use all classes.')
    parser.add_argument('--max_per_class', type=int, default=300,
                        help='Maximum samples per selected class. Set <=0 for no cap.')
    parser.add_argument('--perplexity', type=float, default=30.0)
    parser.add_argument('--n_iter', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output_path', type=str, default='/home/dell/ltl/SimGCD/cluster_feature.png', help='Output figure path (.png).')
    parser.add_argument('--exp_root', type=str, default=exp_root)
    args = parser.parse_args()

    args = get_class_splits(args)
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.interpolation = 3
    args.crop_pct = 0.875
    return args


def build_model(args, device):
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.feat_dim = 768
    args.num_mlp_layers = 3
    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes

    backbone = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
    projector = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    model = nn.Sequential(backbone, projector).to(device)
    return model


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get('model', checkpoint)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        stripped_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('module.'):
                stripped_state_dict[key[len('module.'):]] = value
            else:
                stripped_state_dict[key] = value
        model.load_state_dict(stripped_state_dict, strict=True)


def get_loader(args):
    _, test_transform = get_transform(args.transform, image_size=224, args=args)
    _, test_dataset, unlabelled_train_examples_test, _ = get_datasets(
        args.dataset_name,
        train_transform=test_transform,
        test_transform=test_transform,
        args=args,
    )
    if args.split == 'test':
        dataset = test_dataset
    else:
        dataset = unlabelled_train_examples_test
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.num_workers, pin_memory=False)


def collect_features(model, loader, device, num_samples):
    model.eval()
    features, labels = [], []
    collected = 0

    with torch.no_grad():
        for images, label, _ in tqdm(loader, desc='Extracting features'):
            images = images.to(device, non_blocking=True)
            _, logits = model(images)
            features.append(logits.cpu().numpy())
            labels.append(label.cpu().numpy())
            collected += label.size(0)
            if num_samples > 0 and collected >= num_samples:
                break

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    if num_samples > 0 and features.shape[0] > num_samples:
        features = features[:num_samples]
        labels = labels[:num_samples]
    return features, labels


def sample_by_class(features, labels, num_classes, max_per_class, seed):
    rng = np.random.default_rng(seed)
    unique_classes = np.unique(labels)

    if num_classes > 0 and len(unique_classes) > num_classes:
        selected_classes = rng.choice(unique_classes, size=num_classes, replace=False)
        selected_classes = np.sort(selected_classes)
    else:
        selected_classes = unique_classes

    selected_indices = []
    for class_id in selected_classes:
        class_indices = np.where(labels == class_id)[0]
        if max_per_class > 0 and len(class_indices) > max_per_class:
            class_indices = rng.choice(class_indices, size=max_per_class, replace=False)
        selected_indices.append(class_indices)

    if len(selected_indices) == 0:
        raise ValueError('No samples selected for t-SNE. Please check dataset split and class settings.')

    selected_indices = np.concatenate(selected_indices)
    rng.shuffle(selected_indices)
    return features[selected_indices], labels[selected_indices], selected_classes


def run_tsne(features, perplexity, n_iter, seed):
    num_points = features.shape[0]
    actual_perplexity = min(perplexity, num_points - 1)

    tsne = TSNE(
        n_components=2,
        perplexity=actual_perplexity,
        init='pca',
        max_iter=n_iter,
        random_state=seed,
    )

    embedding = tsne.fit_transform(features)
    return embedding, actual_perplexity


def save_plot(embedding, labels, train_classes, output_path, split_name, perplexity, selected_classes):
    old_mask = labels < len(train_classes)
    colors = np.where(old_mask, 'tab:blue', 'tab:orange')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].scatter(embedding[:, 0], embedding[:, 1], c=colors, s=8, alpha=0.75, linewidth=0)
    axes[0].set_title(f'{split_name}: old/new split')
    axes[0].set_xlabel('t-SNE dim 1')
    axes[0].set_ylabel('t-SNE dim 2')
    axes[0].grid(alpha=0.2)
    legend_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='tab:blue', markersize=8, label='Old classes'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='tab:orange', markersize=8, label='New classes'),
    ]
    axes[0].legend(handles=legend_handles, loc='best')

    scatter = axes[1].scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='tab20', s=8, alpha=0.75, linewidth=0)
    axes[1].set_title(f'{split_name}: class IDs')
    axes[1].set_xlabel('t-SNE dim 1')
    axes[1].set_ylabel('t-SNE dim 2')
    axes[1].grid(alpha=0.2)
    fig.colorbar(scatter, ax=axes[1], label='Class ID')

    fig.suptitle(
        f't-SNE ({split_name}) | classes={len(selected_classes)} | samples={len(labels)} | perplexity={perplexity}'
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    model = build_model(args, device)
    load_checkpoint(model, args.checkpoint_path, device)

    loader = get_loader(args)
    features, labels = collect_features(model, loader, device, args.num_samples)
    
    features, labels, selected_classes = sample_by_class(
        features=features,
        labels=labels,
        num_classes=args.num_classes,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    # selected_classes = np.unique(labels)

    embedding, actual_perplexity = run_tsne(features, args.perplexity, args.n_iter, args.seed)

    ckpt_stem = os.path.splitext(os.path.basename(args.checkpoint_path))[0]
    ckpt_dir = os.path.dirname(args.checkpoint_path)
    args.output_path = os.path.join(
        ckpt_dir,
        f'tsne_{args.dataset_name}_{args.split}_{ckpt_stem}_{len(selected_classes)}cls.png',
    ) if args.output_path is None else args.output_path
    save_plot(
        embedding,
        labels,
        args.train_classes,
        args.output_path,
        args.split,
        actual_perplexity,
        selected_classes,
    )
    print(f't-SNE figure saved to: {args.output_path}')


if __name__ == '__main__':
    main()
