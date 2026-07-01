#!/usr/bin/env python
"""
Visualize Figure 2a style patch-score distributions with SAM2-refined masks for SimGCD.

Supports CUB-200-2011 and FGVC-Aircraft datasets.

The script:
1. Loads validation/test images with single-object bbox annotations.
2. Uses cached SAM2 masks or bbox-prompted SAM2 refinement as the foreground proxy.
3. Marks a patch as foreground only when most of the patch lies inside the mask.
4. Plots foreground/background patch-score distributions for SimGCD models.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from model.last_vit import Add_LASTViT
from data.augmentations import get_transform


class Sam2Refiner:
    """Thin SAM2 wrapper for bbox-prompted mask refinement (official sam2 repo)."""

    def __init__(self, model_id: str, device: str) -> None:
        from sam2.build_sam import build_sam2_hf
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2_hf(model_id=model_id, device=device)
        self.predictor = SAM2ImagePredictor(model)
        self.device = device

    @torch.inference_mode()
    def predict(self, image: Image.Image, bbox: tuple[float, float, float, float]) -> np.ndarray:
        """Predict the best SAM2 mask for a single bbox prompt."""
        image_np = np.array(image.convert("RGB"))
        self.predictor.set_image(image_np)
        box_np = np.array(bbox, dtype=np.float32)
        masks, scores, _ = self.predictor.predict(
            box=box_np,
            multimask_output=False,
        )
        return (masks[0] > 0).astype(np.uint8)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Visualize Figure 2a style foreground/background patch-score distributions with SAM2 masks."
    )
    parser.add_argument("--dataset", type=str, choices=["cub", "fgvc"], default="cub")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to SimGCD checkpoint.")
    parser.add_argument("--num-classes", type=int, required=True,
                        help="Number of classes in the dataset.")
    parser.add_argument("--cub-root", type=str, default="",
                        help="Required when dataset=cub: root dir of CUB_200_2011.")
    parser.add_argument("--fgvc-root", type=str, default="",
                        help="Required when dataset=fgvc: root dir of FGVC-Aircraft.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--baseline", action="store_true", help="Use original cls_token instead of LAST-ViT.")
    parser.add_argument("--mask-cache-dir", type=str, required=True,
                        help="Directory to cache SAM2-generated .npy mask files.")
    parser.add_argument("--sam-model-id", type=str, default="facebook/sam2.1-hiera-small",
                        help="HuggingFace model ID for SAM 2.1.")
    parser.add_argument("--skip-sam2", action="store_true")
    parser.add_argument("--force-sam2", action="store_true")
    parser.add_argument("--write-mask-cache", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bins", type=int, default=120)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--majority-ratio", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--output-plot", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    return parser.parse_args()


def normalize_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap checkpoint keys to match the Add_LASTViT model structure.

    SimGCD saves checkpoints from ``nn.Sequential(backbone, projector)``, so
    backbone weights have the ``0.`` prefix and projector weights have ``1.``.
    This function maps ``0.`` → ``backbone.`` and drops the ``1.*`` projector
    keys (not needed for visualization).  It also strips ``module.`` /
    ``model.`` prefixes that DDP or custom savers may add.
    """
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key
        # Strip DDP / saver prefixes first
        for prefix in ("module.", "model."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        # nn.Sequential(backbone, projector) → 0.* / 1.*
        if new_key.startswith("0."):
            new_key = "backbone." + new_key[2:]
        elif new_key.startswith("1."):
            # Projector head (DINOHead) — not needed for visualization
            continue
        normalized[new_key] = value
    return normalized


def build_model(checkpoint_path: str, patch_size: int, num_classes: int, device: str, baseline: bool, return_patch_scores_distribution: bool) -> Add_LASTViT:
    """Build the SimGCD model from a checkpoint."""
    backbone = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')

    # Initialize SimGCD model
    model = Add_LASTViT(
        backbone=backbone,
        image_size=224,
        patch_size=patch_size,
        hidden_dim=768,
        num_classes=num_classes,
        baseline=baseline,
        return_patch_scores_distribution=return_patch_scores_distribution
    )
    # It's not used for patch score visualization; this avoids size mismatch on load.
    model.backbone.heads = torch.nn.Identity()

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(state_dict)!r}")

    # Load state dict
    state_dict = normalize_state_dict_keys(state_dict)
    load_result = model.load_state_dict(state_dict, strict=False)
    print(f"Missing keys: {len(load_result.missing_keys)}, Unexpected keys: {len(load_result.unexpected_keys)}")

    return model.to(device).eval()


def normalize_per_image(scores: torch.Tensor) -> torch.Tensor:
    """Normalize patch scores independently for each image to [0, 1]."""
    min_values = scores.min(dim=1, keepdim=True).values
    max_values = scores.max(dim=1, keepdim=True).values
    denom = (max_values - min_values).clamp_min(1e-8)
    return (scores - min_values) / denom


def resize_center_crop_mask(mask: np.ndarray) -> torch.Tensor:
    """Apply the same resize and crop pipeline to a binary mask."""
    mask_image = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    mask_image = TF.resize(mask_image, 256, interpolation=InterpolationMode.NEAREST)
    mask_image = TF.center_crop(mask_image, [224, 224])
    mask_array = np.array(mask_image, dtype=np.uint8)
    return torch.from_numpy(mask_array > 0)


def mask_to_foreground_mask(mask: torch.Tensor, patch_size: int, majority_ratio: float) -> torch.Tensor:
    """Convert a binary mask into a per-patch 1-D boolean foreground mask."""
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape={tuple(mask.shape)}")
    height, width = mask.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"Mask shape {height}x{width} is not divisible by patch size {patch_size}.")
    grid_h = height // patch_size
    grid_w = width // patch_size
    patches = mask.view(grid_h, patch_size, grid_w, patch_size)
    covered = patches.sum(dim=(1, 3)).float() / float(patch_size * patch_size)
    active = (covered > majority_ratio).reshape(-1)  # (num_patches,)
    return active.cpu()


def smooth_density(hist: np.ndarray) -> np.ndarray:
    """Apply light smoothing so the plotted curves are easier to read."""
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    kernel = kernel / kernel.sum()
    return np.convolve(hist, kernel, mode="same")


def summarize_distribution(fg_scores: np.ndarray, bg_scores: np.ndarray, bins: int) -> dict[str, Any]:
    """Aggregate the raw patch scores into a plot-ready density summary."""
    hist_fg, edges = np.histogram(fg_scores, bins=bins, range=(0.0, 1.0), density=True)
    hist_bg, _ = np.histogram(bg_scores, bins=bins, range=(0.0, 1.0), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return {
        "num_foreground_scores": int(fg_scores.size),
        "num_background_scores": int(bg_scores.size),
        "foreground_mean": float(fg_scores.mean()) if fg_scores.size else None,
        "background_mean": float(bg_scores.mean()) if bg_scores.size else None,
        "foreground_q50": float(np.quantile(fg_scores, 0.5)) if fg_scores.size else None,
        "background_q50": float(np.quantile(bg_scores, 0.5)) if bg_scores.size else None,
        "foreground_q90": float(np.quantile(fg_scores, 0.9)) if fg_scores.size else None,
        "background_q90": float(np.quantile(bg_scores, 0.9)) if bg_scores.size else None,
        "hist_bin_centers": centers.tolist(),
        "foreground_density": smooth_density(hist_fg).tolist(),
        "background_density": smooth_density(hist_bg).tolist(),
    }


def make_plot(summary: dict[str, Any], out_path: Path, title: str) -> None:
    """Render the final foreground/background distribution plot."""
    centers = np.array(summary["hist_bin_centers"], dtype=np.float64)
    foreground = np.array(summary["foreground_density"], dtype=np.float64)
    background = np.array(summary["background_density"], dtype=np.float64)

    fig, ax = plt.subplots(1, 1, figsize=(5.6, 4.3))
    ax.plot(centers, foreground, color="#1b7f5a", linewidth=2.2, label="On Object")
    ax.plot(centers, background, color="#c75b39", linewidth=2.2, label="On Background")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Normalized Patch Score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def resolve_mask(
    image_path: str,
    image_name: str,
    bbox: tuple[float, float, float, float],
    mask_cache_dir: Path | None,
    use_cache: bool,
    allow_sam2: bool,
    write_mask_cache: bool,
    refiner_holder: dict[str, Any],
    sam_model_id: str,
    device: str,
) -> tuple[np.ndarray | None, str]:
    """Load a cached mask when available, otherwise refine it with SAM2."""
    cache_path = None
    if mask_cache_dir is not None:
        cache_path = mask_cache_dir / f"{Path(image_name).stem}.npy"
        if use_cache and cache_path.exists():
            return np.load(cache_path), "cache"

    if not allow_sam2:
        return None, "missing"

    if "refiner" not in refiner_holder:
        refiner_holder["refiner"] = Sam2Refiner(
            model_id=sam_model_id,
            device=device,
        )

    image = Image.open(image_path).convert("RGB")
    mask = refiner_holder["refiner"].predict(image=image, bbox=bbox)
    if cache_path is not None and write_mask_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, mask.astype(np.uint8))
    return mask, "sam2"


@torch.inference_mode()
def collect_distributions(
    patch_size: int,
    model: Add_LASTViT,
    dataloader: DataLoader,
    mask_cache_dir: Path | None,
    force_sam2: bool,
    skip_sam2: bool,
    write_mask_cache: bool,
    sam_model_id: str,
    device: str,
    majority_ratio: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Collect normalized foreground/background patch scores over the dataset."""

    foreground_scores: list[np.ndarray] = []
    background_scores: list[np.ndarray] = []
    num_images_used = 0
    num_images_skipped = 0
    mask_sources = Counter()
    refiner_holder: dict[str, Any] = {}

    for batch_idx, batch in enumerate(dataloader):
        # Default collate returns a tuple of batched items:
        #   (images, targets, uq_idxs, bboxes, image_names, image_paths)
        images = batch[0].to(device, non_blocking=True)
        scores = normalize_per_image(model(images)["patch_scores"]).cpu()
        bboxes = batch[3]
        image_names = batch[4]
        image_paths = batch[5]

        for sample_idx in range(images.shape[0]):
            mask, mask_source = resolve_mask(
                image_path=image_paths[sample_idx],
                image_name=image_names[sample_idx],
                bbox=tuple(bboxes[sample_idx]),
                mask_cache_dir=mask_cache_dir,
                use_cache=not force_sam2,
                allow_sam2=not skip_sam2,
                write_mask_cache=write_mask_cache,
                refiner_holder=refiner_holder,
                sam_model_id=sam_model_id,
                device=device,
            )
            mask_sources[mask_source] += 1
            if mask is None:
                num_images_skipped += 1
                continue

            fg_mask = mask_to_foreground_mask(
                mask=resize_center_crop_mask(mask),
                patch_size=patch_size,
                majority_ratio=majority_ratio,
            )
            if not fg_mask.any() or fg_mask.all():
                num_images_skipped += 1
                continue

            foreground_scores.append(scores[sample_idx, fg_mask])
            background_scores.append(scores[sample_idx, ~fg_mask])
            num_images_used += 1

        if (batch_idx + 1) % 20 == 0:
            print(
                f"processed_batches={batch_idx + 1}/{len(dataloader)} "
                f"used={num_images_used} skipped={num_images_skipped} "
                f"cache={mask_sources['cache']} sam2={mask_sources['sam2']}"
            )

    if not foreground_scores or not background_scores:
        raise RuntimeError("No valid foreground/background patch scores were collected.")

    diagnostics = {
        "num_images_used": num_images_used,
        "num_images_skipped": num_images_skipped,
        "mask_sources": dict(mask_sources),
    }
    return (
        np.concatenate(foreground_scores).astype(np.float32),
        np.concatenate(background_scores).astype(np.float32),
        diagnostics,
    )


def main() -> None:
    """Run the full visualization pipeline and save the outputs."""
    args = parse_args()

    mask_cache_dir = Path(args.mask_cache_dir)
    dataset_type = args.dataset
    args.interpolation = 3
    args.crop_pct = 0.875
    test_transform=get_transform(transform_type="imagenet", image_size=224, args=args)[1]
    
    # ------------------------------------------------------------------
    #  Dataset-specific setup
    # ------------------------------------------------------------------
    if dataset_type == "cub":
        from data.cub import CustomCub2011

        dataset = CustomCub2011(
            root=args.cub_root,
            transform=test_transform,
            train=False,
            download=False,
            return_bbox=True,
            return_image_path=True,
        )
        if args.limit > 0:
            dataset.data = dataset.data.head(args.limit)
        dataset_name = "CUB-200-2011"

    elif dataset_type == "fgvc":
        from data.fgvc_aircraft import FGVCAircraft

        dataset = FGVCAircraft(
            root=args.fgvc_root,
            split="test",
            transform=test_transform,
            download=False,
            return_bbox=True,
            return_image_path=True,
        )
        if args.limit > 0:
            dataset.samples = dataset.samples[:args.limit]
        dataset_name = "FGVC-Aircraft"

    else:
        raise ValueError(f"Unsupported dataset: {dataset_type}")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )

    # ------------------------------------------------------------------
    #  Model & evaluation (dataset-agnostic)
    # ------------------------------------------------------------------
    print("Building model...")
    args.patch_size = 16  # Hardcoded for ViT
    model = build_model(
        checkpoint_path=args.checkpoint,
        patch_size=args.patch_size,
        num_classes=args.num_classes,
        device=args.device,
        baseline=args.baseline,
        return_patch_scores_distribution=True,
    )

    title = args.title
    if not title:
        title = f"SimGCD on {dataset_name}"

    print("Collecting foreground/background patch-score distributions...")
    fg_scores, bg_scores, diagnostics = collect_distributions(
        patch_size=args.patch_size,
        model=model,
        dataloader=dataloader,
        mask_cache_dir=mask_cache_dir,
        force_sam2=args.force_sam2,
        skip_sam2=args.skip_sam2,
        write_mask_cache=args.write_mask_cache,
        sam_model_id=args.sam_model_id,
        device=args.device,
        majority_ratio=args.majority_ratio,
    )

    summary = summarize_distribution(fg_scores=fg_scores, bg_scores=bg_scores, bins=args.bins)
    output_plot = Path(args.output_plot)
    output_json = Path(args.output_json)
    make_plot(summary=summary, out_path=output_plot, title=title)

    # ------------------------------------------------------------------
    #  Payload
    # ------------------------------------------------------------------
    payload = {
        "dataset": dataset_type,
        "mask_cache_dir": str(mask_cache_dir),
        "foreground_proxy": "sam2_mask_majority",
        "majority_ratio": args.majority_ratio,
        "model": {
            "checkpoint": args.checkpoint,
            "num_classes": args.num_classes,
        },
        "diagnostics": diagnostics,
        "summary": summary,
        "plot_path": str(output_plot),
    }
    if dataset_type == "cub":
        payload["cub_root"] = str(args.cub_root)
    elif dataset_type == "fgvc":
        payload["fgvc_root"] = str(args.fgvc_root)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
