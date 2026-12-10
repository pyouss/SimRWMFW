"""Build the preprocessed datasets used by the experiments.

The original preprocessed CSVs are no longer hosted, so this script rebuilds
them from the raw training sets:

    dataset/sorted_mnist.csv    60000 rows x (1 label + 784 pixels)
    dataset/sorted_cifar10.csv  50000 rows x (1 label + 3072 pixels)

Each row is `label, pixel_1, ..., pixel_f` with pixels scaled to [0, 1], and the
rows are sorted by label (stable, so the original order is kept within a class).
"""

import gzip
import os
import sys
import tarfile
import urllib.request

import numpy as np

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"


def fetch(url, dest):
    """Download `url` to `dest` unless it is already there."""
    if os.path.exists(dest):
        print(f"Using cached {dest}")
        return dest
    print(f"Downloading {url} ...")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def read_idx(path):
    """Read a gzipped IDX file (MNIST format) into a numpy array."""
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    ndim = data[3]
    shape = tuple(int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_mnist(raw_dir):
    images, labels = (read_idx(fetch(MNIST_URL + f, os.path.join(raw_dir, f))) for f in MNIST_FILES)
    return images.reshape(images.shape[0], -1), labels


def load_cifar10(raw_dir):
    archive = fetch(CIFAR10_URL, os.path.join(raw_dir, "cifar-10-binary.tar.gz"))
    records = []
    with tarfile.open(archive, "r:gz") as tar:
        for i in range(1, 6):
            member = tar.getmember(f"cifar-10-batches-bin/data_batch_{i}.bin")
            records.append(np.frombuffer(tar.extractfile(member).read(), dtype=np.uint8).reshape(-1, 3073))
    records = np.concatenate(records)
    return records[:, 1:], records[:, 0]


def write_sorted_csv(images, labels, out_path):
    order = np.argsort(labels, kind="stable")
    rows = np.column_stack([labels[order].astype(np.float64), images[order] / 255.0])
    print(f"Writing {out_path} ({rows.shape[0]} rows, {rows.shape[1] - 1} features) ...")
    with open(out_path, "w", newline="\n") as fh:
        np.savetxt(fh, rows, delimiter=",", fmt="%.6g")
    print(f"You can find the dataset in : `{out_path}`")


DATASETS = {"MNIST": (load_mnist, "sorted_mnist.csv"), "CIFAR10": (load_cifar10, "sorted_cifar10.csv")}

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].upper() not in DATASETS:
        print("Usage: ./download_dataset.py [mnist|cifar10]")
        sys.exit(1)
    name = argv[0].upper()
    loader, filename = DATASETS[name]
    images, labels = loader(os.path.join("dataset", "raw_" + name.lower()))
    write_sorted_csv(images, labels, os.path.join("dataset", filename))
