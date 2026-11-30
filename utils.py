from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import matplotlib as plt
import textwrap
import hashlib
from PIL import Image
import imagehash
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import imagehash

from PIL import Image
from scipy.fft import dctn
from pathlib import Path
import random
from typing import Any
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

# 2. paths

DATA_DIR = Path("data")
IMAGES_DIR  = DATA_DIR / "images"
LABELS_PATH = DATA_DIR / "labels.csv"

def inspect_image(filename, imgs_dir):
    """
    Inspect an individual image file.

    Checks file existence, size, readability and format.
    """

    filepath = Path(imgs_dir) / str(filename)

    result = {
        "filename": str(filename),
        "exists": filepath.is_file(),
        "file_bytes": None,
        "readable": False,
        "file_format": None,
        "error": None
    }

    try:
        if not result["exists"]:
            result["error"] = "File not found"
            return result

        result["file_bytes"] = filepath.stat().st_size

        if result["file_bytes"] == 0:
            result["error"] = "Empty file (0 bytes)"
            return result

        # Verifies the file structure
        with Image.open(filepath) as img: # only identifies the file structure and reads its metadata
            result["file_format"] = img.format
            img.verify()

        # Reopens and forces full image decoding -- because Pillow uses lazy loading
        with Image.open(filepath) as img:
            img.load()

        result["readable"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def check_image_integrity(
    filenames,
    imgs_dir,
    expected_format = "JPEG",
    workers = 16
):
    """
    Check the integrity of a collection of image files.

    Returns
    -------
    integrity : pd.DataFrame
        Individual image inspection results.
    summary : pd.DataFrame
        Counts of images failing each integrity check.
    """

    filenames = list(filenames)

    print(f"Inspecting {len(filenames):,} images...")

    with ThreadPoolExecutor(max_workers = workers) as pool:
        integrity = pd.DataFrame(
            pool.map(lambda filename: inspect_image(filename, imgs_dir), filenames)) # calls the inspect_image function

    # Integrity checks
    found = integrity["exists"]
    non_empty = found & integrity["file_bytes"].gt(0)
    readable = integrity["readable"]

    checks = {
        "File not found": ~found,
        "Empty file (0 bytes)": found & ~non_empty,
        "Corrupted (cannot be decoded)": non_empty & ~readable,
        f"Not a {expected_format} file": (
            readable & integrity["file_format"].ne(expected_format)
        )
    }

    integrity["valid"] = ~pd.DataFrame(checks).any(axis=1)

    # final summary
    summary = pd.DataFrame({
        "check": list(checks.keys()),
        "images": [
            int(mask.sum())
            for mask in checks.values()
        ]
    })

    print(f"\nValid images: {integrity['valid'].sum():,}")
    print(f"Problematic images: {(~integrity['valid']).sum():,}")

    return integrity, summary

def display_image_samples(
    labels,
    imgs_dir,
    n = 16,
    ncols = 4,
    label_column = "description",
    random_state = 42,
    figsize_per_image = 4,
    wrap_width = 25,
    fontsize = 8
):
    """
    Display a random sample of images with their descriptions.

    Parameters
    ----------
    labels : pd.DataFrame
        Dataset containing image filenames and descriptions.
    imgs_dir : Path or str
        Directory containing the images.
    n : int, default=16
        Number of images to display.
    ncols : int, default=4
        Number of columns in the grid.
    label_column : str, default="description"
        Column containing image descriptions.
    random_state : int, default=42
        Random seed for reproducibility.
    figsize_per_image : int, default=4
        Size allocated to each image.
    wrap_width : int, default=25
        Maximum description line width.
    fontsize : int, default=8
        Description font size.
    """

    sample = labels.sample(
        n = min(n, len(labels)),
        random_state = random_state
    )

    nrows = (len(sample) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_image * ncols,
                 figsize_per_image * nrows)
    )

    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (_, row) in zip(axes, sample.iterrows()):

        filepath = Path(imgs_dir) / str(row["filename"])

        with Image.open(filepath) as img:
            ax.imshow(img.convert("RGB"))

        description = textwrap.fill(
            str(row[label_column]),
            width=wrap_width
        )

        ax.set_title(
            description,
            fontsize=fontsize,
            pad = 6
        )

        ax.axis("off")

    # hide unused axes
    for ax in axes[len(sample):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def calculate_hash(image_path):
    with open(image_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()

def turn_into_hash(filename):
  image_path = IMAGES_DIR / filename
  with Image.open(image_path) as img:
      return imagehash.phash(img)


PHASH_THRESHOLD = 4

def hamming_distance(hash1, hash2):
    """Calculate the Hamming distance between two pHashes."""

    return int(hash1 - hash2)


class HammingBKTree:

    def __init__(self):
        self.root = None

    def add(self, value):

        if self.root is None:
            self.root = [value, {}]
            return

        node = self.root

        while True:

            distance = hamming_distance(value, node[0])

            if distance == 0:
                return

            children = node[1]

            if distance not in children:
                children[distance] = [value, {}]
                return

            node = children[distance]

    def query(self, value, threshold):

        if self.root is None:
            return []

        matches = []
        stack = [self.root]

        while stack:

            node = stack.pop()

            distance = hamming_distance(value, node[0])

            if distance <= threshold:
                matches.append(node[0])

            lower = distance - threshold
            upper = distance + threshold

            for edge_distance, child in node[1].items():

                if lower <= edge_distance <= upper:
                    stack.append(child)

        return matches


def find_perceptual_duplicate_pairs(phashes, threshold=4):
    """Find all image pairs with perceptual hashes within the threshold."""

    tree = HammingBKTree()

    hash_to_indices = {}
    similar_pairs = []

    for index, phash in enumerate(phashes):

        # Handle hashes that have already appeared
        if phash in hash_to_indices:

            for previous_index in hash_to_indices[phash]:
                similar_pairs.append(
                    (previous_index, index, 0)
                )

            hash_to_indices[phash].append(index)
            continue

        # Find previously stored hashes within the threshold
        matching_hashes = tree.query(phash, threshold)

        for matching_hash in matching_hashes:

            distance = hamming_distance(phash, matching_hash)

            for previous_index in hash_to_indices[matching_hash]:
                similar_pairs.append(
                    (previous_index, index, distance)
                )

        # Store the new hash and its image index
        hash_to_indices[phash] = [index]
        tree.add(phash)

    return similar_pairs

from pathlib import Path
from typing import Any
import numpy as np

def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute variance of a 3x3 discrete Laplacian on a 2D grayscale array."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    padded = np.pad(gray.astype(np.float64), pad_width=1, mode="edge")
    windows = sliding_window_view(padded, (3, 3))
    lap = np.tensordot(windows, LAPLACIAN_KERNEL, axes=([2, 3], [0, 1]))
    return float(np.var(lap))


def check_image_quality(
    image_path: str | Path,
    *,
    min_brightness: float = 40.0,
    max_brightness: float = 215.0,
    min_blur_var: float = 100.0,
    min_contrast_std: float = 25.0,
    max_clipped_ratio: float = 0.05,
    min_size: tuple[int, int] = (224, 224),
    max_aspect_ratio: float = 2.5,
) -> dict[str, Any]:
    """Evaluate an image for common dataset quality issues using Pillow and NumPy."""
    path = Path(image_path)

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            width, height = im.size
            gray = np.asarray(im.convert("L"), dtype=np.float64)
    except (OSError, UnidentifiedImageError):
        return {
            "path": str(path),
            "is_valid": False,
            "reasons": ["unreadable_or_corrupt"],
            "metrics": {},
        }

    mean_brightness = float(np.mean(gray))
    laplacian_var = _laplacian_variance(gray)
    contrast_std = float(np.std(gray))

    dark_clipped = float(np.mean(gray <= 5.0))
    bright_clipped = float(np.mean(gray >= 250.0))
    total_clipped = dark_clipped + bright_clipped

    aspect_ratio = max(width / max(height, 1), height / max(width, 1))

    reasons: list[str] = []
    if width < min_size[0] or height < min_size[1]:
        reasons.append("too_small")
    if aspect_ratio > max_aspect_ratio:
        reasons.append("extreme_aspect_ratio")
    if mean_brightness < min_brightness:
        reasons.append("too_dark")
    elif mean_brightness > max_brightness:
        reasons.append("too_bright")
    if laplacian_var < min_blur_var:
        reasons.append("blurry")
    if contrast_std < min_contrast_std:
        reasons.append("low_contrast")
    if dark_clipped > max_clipped_ratio:
        reasons.append("underexposed_clipping")
    if bright_clipped > max_clipped_ratio:
        reasons.append("overexposed_clipping")

    return {
        "path": str(path),
        "is_valid": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "width": width,
            "height": height,
            "aspect_ratio": round(aspect_ratio, 2),
            "brightness": round(mean_brightness, 2),
            "blur_laplacian_var": round(laplacian_var, 2),
            "contrast_std": round(contrast_std, 2),
            "dark_clipped_ratio": round(dark_clipped, 4),
            "bright_clipped_ratio": round(bright_clipped, 4),
            "total_clipped_ratio": round(total_clipped, 4),
        },
    }