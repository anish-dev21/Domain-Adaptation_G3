import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate

ANGLE = int(os.environ.get("ANGLE", "45"))
SPLIT_SEED = 0


def dataset(train):
    root = Path(os.environ.get("MNIST_ROOT", "~/cluster-course/data/mnist")).expanduser()
    return MNIST(root=root, train=train, download=False)


def images(raw, rotated=False):
    x = raw.unsqueeze(1).float()
    if rotated:
        x = rotate(x, ANGLE, interpolation=InterpolationMode.NEAREST, fill=0)
    return x / 255.0


def training_sets(method):
    data = dataset(train=True)
    ids = torch.randperm(60000, generator=torch.Generator().manual_seed(SPLIT_SEED))
    s, v, t, r = ids.split([30000, 5000, 20000, 5000])

    def labelled(indices, rotated=False):
        return TensorDataset(images(data.data[indices], rotated), data.targets[indices])

    if method == "reference":
        return labelled(t, True), labelled(r, True), None
    target = TensorDataset(images(data.data[t], True)) if method == "coral" else None
    return labelled(s), labelled(v), target


def loader(data, batch, shuffle=False, seed=0):
    return DataLoader(data, batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))