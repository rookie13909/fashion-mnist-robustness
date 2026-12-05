"""Shared data, model, and scoring code for the Fashion-MNIST notebooks."""

import gzip
import struct

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn
from torchvision.datasets import FashionMNIST
from torchvision.datasets.utils import download_url


CLASS_NAMES = FashionMNIST.classes
CLASS_IDS = list(range(len(CLASS_NAMES)))
DATASET_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/"
    "fashion-mnist/master/data/fashion/"
)
SPLITS = {"train": ("train", 60_000), "test": ("t10k", 10_000)}
ARCHIVE_CHECKSUMS = dict(FashionMNIST.resources)


def load_fashion_mnist(data_dir, split):
    """Load the requested official split from verified IDX archives."""
    prefix, count = SPLITS[split]
    image_file = f"{prefix}-images-idx3-ubyte.gz"
    label_file = f"{prefix}-labels-idx1-ubyte.gz"
    for filename in (image_file, label_file):
        download_url(
            DATASET_URL + filename, data_dir, filename=filename, md5=ARCHIVE_CHECKSUMS[filename],
        )

    with gzip.open(data_dir / image_file, "rb") as archive:
        image_header = struct.unpack(">4I", archive.read(16))
        image_bytes = archive.read()
    with gzip.open(data_dir / label_file, "rb") as archive:
        label_header = struct.unpack(">2I", archive.read(8))
        label_bytes = archive.read()

    if image_header != (2051, count, 28, 28) or label_header != (2049, count):
        raise ValueError(f"Unexpected Fashion-MNIST {split} header.")
    if len(image_bytes) != count * 28 * 28 or len(label_bytes) != count:
        raise ValueError(f"Incomplete Fashion-MNIST {split} archive.")

    images = np.frombuffer(image_bytes, dtype=np.uint8).reshape(count, 1, 28, 28)
    labels = np.frombuffer(label_bytes, dtype=np.uint8)
    return images, labels


def rotate_images(inputs, angles):
    radians = torch.deg2rad(angles)
    cosine, sine = radians.cos(), radians.sin()
    zero = torch.zeros_like(angles)
    matrices = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    grid = F.affine_grid(matrices.reshape(-1, 2, 3), inputs.shape, align_corners=False)
    return F.grid_sample(inputs, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def make_evaluation_views(images, noise_std, max_rotation_degrees, seed):
    """Create four paired CPU image batches with a fixed noise and angle per image."""
    generator = torch.Generator().manual_seed(seed)
    angles = torch.empty(len(images), dtype=images.dtype).uniform_(
        -max_rotation_degrees, max_rotation_degrees, generator=generator,
    )
    noise = torch.randn(images.shape, dtype=images.dtype, generator=generator) * noise_std
    rotated = rotate_images(images, angles)
    return {
        "clean": images,
        "gaussian_noise": (images + noise).clamp_(0, 1),
        "rotation": rotated,
        "rotation_plus_noise": (rotated + noise).clamp_(0, 1),
    }, angles


def build_baseline():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 64),
        nn.ReLU(),
        nn.Linear(64, len(CLASS_NAMES)),
    )


@torch.inference_mode()
def predict(model, images, batch_size):
    model.eval()
    device = next(model.parameters()).device
    predictions = [model(batch.to(device)).argmax(dim=1).cpu() for batch in images.split(batch_size)]
    return torch.cat(predictions).numpy()


def evaluate_model(model, views, image_ids, labels, angles, batch_size):
    """Return split-level scores, class-level recall, and paired predictions."""
    metric_rows = []
    recall_by_condition = {}
    prediction_frames = []

    for condition, inputs in views.items():
        predictions = predict(model, inputs, batch_size)
        metric_rows.append({
            "condition": condition,
            "n_images": len(predictions),
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, labels=CLASS_IDS, average="macro", zero_division=0),
        })
        recall_by_condition[condition] = recall_score(
            labels, predictions, labels=CLASS_IDS, average=None, zero_division=0,
        )
        rotation_degrees = angles.numpy() if condition in ("rotation", "rotation_plus_noise") else 0.0
        prediction_frames.append(pd.DataFrame({
            "condition": condition,
            "image_id": image_ids,
            "true_label": labels,
            "predicted_label": predictions,
            "rotation_degrees": rotation_degrees,
        }))

    metrics = pd.DataFrame(metric_rows).set_index("condition")
    recalls = pd.DataFrame(recall_by_condition, index=pd.Index(CLASS_NAMES, name="class"))
    return metrics, recalls, pd.concat(prediction_frames, ignore_index=True)
