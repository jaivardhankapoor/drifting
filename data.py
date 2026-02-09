"""CIFAR-10 loading with per-class indexing for positive sampling."""

import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class CIFAR10WithIndex(Dataset):
    """CIFAR-10 that also builds per-class indices for fast positive sampling."""

    def __init__(self, root="data", train=True):
        self.transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),  # -> [-1, 1]
            ]
        )
        self.ds = datasets.CIFAR10(root=root, train=train, download=True)
        self.targets = np.array(self.ds.targets)
        # per-class index: class_id -> list of dataset indices
        self.class_indices = {}
        for c in range(10):
            self.class_indices[c] = np.where(self.targets == c)[0]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        img = self.transform(img)
        return img, label

    def sample_from_class(self, class_id, n):
        """Sample n random images from a given class. Returns (n, 3, 32, 32) tensor."""
        indices = np.random.choice(
            self.class_indices[class_id],
            size=n,
            replace=n > len(self.class_indices[class_id]),
        )
        imgs = torch.stack([self[i][0] for i in indices])
        return imgs


def get_loader(root="data", train=True, batch_size=256, num_workers=4):
    ds = CIFAR10WithIndex(root=root, train=train)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train,
    )
    return loader, ds


if __name__ == "__main__":
    loader, ds = get_loader(batch_size=64)
    print(f"dataset size: {len(ds)}")
    print(f"classes: {list(ds.class_indices.keys())}")
    print(f"samples per class: {[len(v) for v in ds.class_indices.values()]}")

    # test batch
    imgs, labels = next(iter(loader))
    print(f"batch shape: {imgs.shape}, labels shape: {labels.shape}")
    print(f"pixel range: [{imgs.min():.2f}, {imgs.max():.2f}]")

    # test class sampling
    pos = ds.sample_from_class(3, n=16)
    print(f"positive sample shape (class 3, n=16): {pos.shape}")
