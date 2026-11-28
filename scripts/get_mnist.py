#!/usr/bin/env python3
# # Adapted from the Trustworthy AI course material (Guides/IAI-cluster)

"""Download MNIST using ONLY the Python standard library (no torch needed).

Why this exists: the login node has internet but does NOT have PyTorch, and the
GPU nodes have PyTorch but may NOT have internet. So we fetch the data here, on
the login node, with plain urllib, into the layout torchvision expects. Your job
then reads it offline (train_mnist.py, without --download).

    python3 get_mnist.py --data-dir ~/cluster-course/data/mnist

Run this on the LOGIN NODE, once.
"""

import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

# torchvision's current MNIST mirror (reachable from the login node).
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MNIST (stdlib only).")
    parser.add_argument("--data-dir", default="~/cluster-course/data/mnist")
    args = parser.parse_args()

    raw = Path(args.data_dir).expanduser() / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        dest = raw / name
        # torchvision looks for the DECOMPRESSED file (name without .gz).
        decompressed = raw / name[:-3]
        if decompressed.exists() and decompressed.stat().st_size > 0:
            print(f"[skip] already have {decompressed.name}")
            continue
        url = MIRROR + name
        print(f"[get ] {url}")
        urllib.request.urlretrieve(url, dest)
        temporary = decompressed.with_suffix(".tmp")
        with gzip.open(dest, "rb") as fin, open(temporary, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        temporary.replace(decompressed)

    print(f"[done] MNIST is in {raw.parent}")

if __name__ == "__main__":
    main()
