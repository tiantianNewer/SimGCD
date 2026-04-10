import torch
import torchvision
import numpy as np

import os
from typing import List, Tuple, Dict, Optional

from copy import deepcopy
from data.data_utils import subsample_instances
from config import imagenet_root


class ImagePathDataset(torch.utils.data.Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform=None,
                 loader=torchvision.datasets.folder.default_loader, classes=None):
        self.samples = samples
        self.imgs = list(samples)
        self.transform = transform
        self.loader = loader
        self.classes = classes or []
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.targets = [target for _, target in self.samples]
        self.target_transform = None
        self.uq_idxs = np.array(range(len(self.samples)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        uq_idx = self.uq_idxs[index]
        return image, target, uq_idx


def _build_split_imagenet100_dataset(
    data_path: str, transform, is_train=True
) -> Optional[ImagePathDataset]:
    if not os.path.isdir(data_path):
        return None

    if is_train:
        split_dirs = sorted(
            d for d in os.listdir(data_path)
            if d.startswith("train") and os.path.isdir(os.path.join(data_path, d))
        )
    else:
        split_dirs = sorted(
            d for d in os.listdir(data_path)
            if d.startswith("val") and os.path.isdir(os.path.join(data_path, d))
        )
    if not split_dirs:
        return None

    wnids = set()
    split_to_wnids: Dict[str, List[str]] = {}
    for split in split_dirs:
        split_path = os.path.join(data_path, split)
        class_dirs = sorted(
            d for d in os.listdir(split_path)
            if os.path.isdir(os.path.join(split_path, d))
        )
        if not class_dirs:
            continue
        split_to_wnids[split] = class_dirs
        wnids.update(class_dirs)

    if not split_to_wnids:
        return None

    classes = sorted(wnids)
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    valid_exts = tuple(ext.lower() for ext in torchvision.datasets.folder.IMG_EXTENSIONS)

    samples: List[Tuple[str, int]] = []
    for split in split_dirs:
        if split not in split_to_wnids:
            continue
        split_path = os.path.join(data_path, split)
        for wnid in split_to_wnids[split]:
            class_path = os.path.join(split_path, wnid)
            target = class_to_idx[wnid]
            for root, _, files in os.walk(class_path):
                for file_name in sorted(files):
                    if file_name.lower().endswith(valid_exts):
                        samples.append((os.path.join(root, file_name), target))

    if not samples:
        raise RuntimeError(f"No image files found under split layout at {data_path}")

    print(
        f"Detected split layout ({', '.join(split_dirs)}): "
        f"{len(classes)} classes, {len(samples)} images."
    )
    return ImagePathDataset(samples=samples, transform=transform, classes=classes)


def _load_imagenet_dataset(transform, is_train=True):
    # Prefer split-aware loader to support train*/val* shard layouts.
    split_dataset = _build_split_imagenet100_dataset(
        data_path=imagenet_root,
        transform=transform,
        is_train=is_train,
    )
    if split_dataset is not None:
        return split_dataset

    split_name = 'train' if is_train else 'val'
    split_root = os.path.join(imagenet_root, split_name)
    if not os.path.isdir(split_root):
        raise FileNotFoundError(
            f"Cannot find ImageNet split directory: {split_root}. "
            f"Expected either train/val or train*/val* layout under {imagenet_root}."
        )
    return ImageNetBase(root=split_root, transform=transform)


def _filter_and_reindex_by_class_names(dataset, include_class_names: List[str]):
    include_class_names = list(include_class_names)
    include_class_set = set(include_class_names)
    missing = [cls_name for cls_name in include_class_names if cls_name not in set(dataset.classes)]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} classes in split: {missing[:5]}"
        )

    class_to_new_idx = {cls_name: idx for idx, cls_name in enumerate(include_class_names)}
    filtered_samples = []
    for path, old_target in dataset.samples:
        class_name = dataset.classes[old_target]
        if class_name in include_class_set:
            filtered_samples.append((path, class_to_new_idx[class_name]))

    if not filtered_samples:
        raise RuntimeError("No samples left after class filtering and reindexing.")

    dataset.samples = filtered_samples
    dataset.imgs = list(filtered_samples)
    dataset.targets = [target for _, target in filtered_samples]
    dataset.classes = include_class_names
    dataset.class_to_idx = class_to_new_idx
    dataset.target_transform = None
    dataset.uq_idxs = np.array(range(len(filtered_samples)))
    return dataset

class ImageNetBase(torchvision.datasets.ImageFolder):

    def __init__(self, root, transform):
        super(ImageNetBase, self).__init__(root, transform)

        self.uq_idxs = np.array(range(len(self)))

    def __getitem__(self, item):  # type: ignore[override]

        img, label = super().__getitem__(item)
        uq_idx = self.uq_idxs[item]

        return img, label, uq_idx


def subsample_dataset(dataset, idxs):

    imgs_ = []
    for i in idxs:
        imgs_.append(dataset.imgs[i])
    dataset.imgs = imgs_

    samples_ = []
    for i in idxs:
        samples_.append(dataset.samples[i])
    dataset.samples = samples_

    # dataset.imgs = [x for i, x in enumerate(dataset.imgs) if i in idxs]
    # dataset.samples = [x for i, x in enumerate(dataset.samples) if i in idxs]

    dataset.targets = np.array(dataset.targets)[idxs].tolist()
    dataset.uq_idxs = dataset.uq_idxs[idxs]

    return dataset


def subsample_classes(dataset, include_classes=list(range(1000))):

    cls_idxs = [x for x, t in enumerate(dataset.targets) if t in include_classes]

    target_xform_dict = {}
    for i, k in enumerate(include_classes):
        target_xform_dict[k] = i

    dataset = subsample_dataset(dataset, cls_idxs)
    dataset.target_transform = lambda x: target_xform_dict[x]

    return dataset


def get_train_val_indices(train_dataset, val_split=0.2):

    train_classes = list(set(train_dataset.targets))

    # Get train/test indices
    train_idxs = []
    val_idxs = []
    for cls in train_classes:

        cls_idxs = np.where(np.array(train_dataset.targets) == cls)[0]

        v_ = np.random.choice(cls_idxs, replace=False, size=((int(val_split * len(cls_idxs))),))
        t_ = [x for x in cls_idxs if x not in v_]

        train_idxs.extend(t_)
        val_idxs.extend(v_)

    return train_idxs, val_idxs


def get_imagenet_100_datasets(train_transform, test_transform, train_classes=range(80),
                           prop_train_labels=0.8, split_train_val=False, seed=0):

    np.random.seed(seed)

    # Init entire training set; support both train/val and train*/val* layouts.
    source_training_set = _load_imagenet_dataset(transform=train_transform, is_train=True)

    if len(source_training_set.classes) > 100:
        subsampled_100_classes = np.random.choice(range(len(source_training_set.classes)), size=(100,), replace=False)
        subsampled_100_classes = np.sort(subsampled_100_classes)
        selected_class_names = [source_training_set.classes[i] for i in subsampled_100_classes]
        print(
            f'Constructing ImageNet-100 dataset from ImageNet-{len(source_training_set.classes)} '
            f'using class indices: {subsampled_100_classes.tolist()}'
        )
    else:
        selected_class_names = list(source_training_set.classes)
        print(
            f'Detected ImageNet-100 style source under {imagenet_root}: '
            f'{len(selected_class_names)} classes.'
        )

    whole_training_set = _filter_and_reindex_by_class_names(
        dataset=deepcopy(source_training_set),
        include_class_names=selected_class_names,
    )

    # Get labelled training set which has subsampled classes, then subsample some indices from that
    train_dataset_labelled = subsample_classes(deepcopy(whole_training_set), include_classes=train_classes)
    subsample_indices = subsample_instances(train_dataset_labelled, prop_indices_to_subsample=prop_train_labels)
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, subsample_indices)

    # Split into training and validation sets
    train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
    train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), train_idxs)
    val_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
    val_dataset_labelled_split.transform = test_transform

    # Get unlabelled data
    unlabelled_indices = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), np.array(list(unlabelled_indices)))

    # Get test set for all selected classes with consistent class index mapping.
    source_test_set = _load_imagenet_dataset(transform=test_transform, is_train=False)
    test_dataset = _filter_and_reindex_by_class_names(
        dataset=deepcopy(source_test_set),
        include_class_names=selected_class_names,
    )

    # Either split train into train and val or use test set as val
    train_dataset_labelled = train_dataset_labelled_split if split_train_val else train_dataset_labelled
    val_dataset_labelled = val_dataset_labelled_split if split_train_val else None

    all_datasets = {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': val_dataset_labelled,
        'test': test_dataset,
    }

    return all_datasets


def get_imagenet_1k_datasets(train_transform, test_transform, train_classes=range(500),
                           prop_train_labels=0.5, split_train_val=False, seed=0):

    np.random.seed(seed)

    # Init entire training set
    whole_training_set = ImageNetBase(root=os.path.join(imagenet_root, 'train'), transform=train_transform)
    # Get labelled training set which has subsampled classes, then subsample some indices from that
    train_dataset_labelled = subsample_classes(deepcopy(whole_training_set), include_classes=train_classes)
    subsample_indices = subsample_instances(train_dataset_labelled, prop_indices_to_subsample=prop_train_labels)
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, subsample_indices)

    # Split into training and validation sets
    train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
    train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), train_idxs)
    val_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
    val_dataset_labelled_split.transform = test_transform

    # Get unlabelled data
    unlabelled_indices = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), np.array(list(unlabelled_indices)))

    # Get test set for all classes
    test_dataset = ImageNetBase(root=os.path.join(imagenet_root, 'val'), transform=test_transform)

    # Either split train into train and val or use test set as val
    train_dataset_labelled = train_dataset_labelled_split if split_train_val else train_dataset_labelled
    val_dataset_labelled = val_dataset_labelled_split if split_train_val else None

    all_datasets = {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': val_dataset_labelled,
        'test': test_dataset,
    }

    return all_datasets



if __name__ == '__main__':

    x = get_imagenet_100_datasets(None, None, split_train_val=False,
                               train_classes=range(50), prop_train_labels=0.5)

    print('Printing lens...')
    for k, v in x.items():
        if v is not None:
            print(f'{k}: {len(v)}')

    print('Printing labelled and unlabelled overlap...')
    print(set.intersection(set(x['train_labelled'].uq_idxs), set(x['train_unlabelled'].uq_idxs)))
    print('Printing total instances in train...')
    print(len(set(x['train_labelled'].uq_idxs)) + len(set(x['train_unlabelled'].uq_idxs)))

    print(f'Num Labelled Classes: {len(set(x["train_labelled"].targets))}')
    print(f'Num Unabelled Classes: {len(set(x["train_unlabelled"].targets))}')
    print(f'Len labelled set: {len(x["train_labelled"])}')
    print(f'Len unlabelled set: {len(x["train_unlabelled"])}')