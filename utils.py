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
import math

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


MAX_PER_CATEGORY = 16  # cap grid size for readability; set to None to show every single image
COLS = 4

METRIC_SORT_CONFIG: dict[str, tuple[str, bool]] = {
    "blurry": ("blur_laplacian_var", True),                  # lowest variance = most blurry
    "too_dark": ("brightness", True),                        # lowest brightness = darkest
    "too_bright": ("brightness", False),                     # highest brightness = brightest
    "low_contrast": ("contrast_std", True),                  # lowest std = flattest contrast
    "underexposed_clipping": ("dark_clipped_ratio", False),  # highest ratio = most dark clipping
    "overexposed_clipping": ("bright_clipped_ratio", False), # highest ratio = most bright clipping
}


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute variance of a 3x3 discrete Laplacian on a 2D grayscale array."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    kernel = np.array(
        [[0.0, 1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    padded = np.pad(gray.astype(np.float64), pad_width=1, mode="edge")
    windows = sliding_window_view(padded, (3, 3))
    lap = np.tensordot(windows, kernel, axes=([2, 3], [0, 1]))
    return float(np.var(lap))


def check_image_quality(
    image_path: str | Path,
    *,
    min_brightness: float = 20.0,
    max_brightness: float = 235.0,
    min_blur_var: float | None = None,
    min_contrast_std: float = 10.0,
    max_clipped_ratio: float = 0.25,
) -> dict[str, Any]:
    """Evaluate visual image quality (brightness, blur, contrast, clipping)."""
    path = Path(image_path)

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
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

    reasons: list[str] = []
    if mean_brightness < min_brightness:
        reasons.append("too_dark")
    elif mean_brightness > max_brightness:
        reasons.append("too_bright")
    if min_blur_var is not None and laplacian_var < min_blur_var:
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
            "brightness": round(mean_brightness, 2),
            "blur_laplacian_var": round(laplacian_var, 2),
            "contrast_std": round(contrast_std, 2),
            "dark_clipped_ratio": round(dark_clipped, 4),
            "bright_clipped_ratio": round(bright_clipped, 4),
            "total_clipped_ratio": round(total_clipped, 4),
        },
    }


def apply_iqr_blur_threshold(
    df: pd.DataFrame,
    *,
    method: str = "log_iqr",          # "log_iqr", "iqr", or "percentile"
    iqr_multiplier: float = 1,
    lower_quantile: float = 0.02,     # used when method="percentile" (e.g. bottom 2%)
    blur_col: str = "blur_laplacian_var",
    ) -> tuple[pd.DataFrame, float]:
    """Flag blurry images using the lower IQR fence on blur_laplacian_var."""
    out = df.copy()
    if out.empty or blur_col not in out.columns:
        out["is_valid"] = out.get("reasons", pd.Series(dtype=str)) == "none"
        return out, 0.0

    valid_vals = out[blur_col].dropna().astype(float)
    if valid_vals.empty:
        blur_threshold = 0.0
    else:
        q1 = float(valid_vals.quantile(0.25))
        q3 = float(valid_vals.quantile(0.75))
        iqr = q3 - q1
        blur_threshold = max(0.0, q1 - iqr_multiplier * iqr)

    updated_reasons: list[str] = []
    for reasons_str, blur_val in zip(out["reasons"], out[blur_col]):
        parts = [
            r.strip()
            for r in str(reasons_str).split(",")
            if r.strip() and r.strip() not in {"none", "blurry"}
        ]
        if pd.notna(blur_val) and float(blur_val) < blur_threshold:
            parts.append("blurry")
        updated_reasons.append(", ".join(parts) if parts else "none")

    out["reasons"] = updated_reasons
    out["is_valid"] = out["reasons"] == "none"
    return out, blur_threshold


def sort_category_subset(
    df: pd.DataFrame,
    reason: str,
    *,
    ascending: bool | None = None,
) -> pd.DataFrame:
    subset = df[
        df["reasons"].apply(lambda s: reason in [x.strip() for x in str(s).split(",")])
    ].copy()
    flags = [part.strip() for part in reason.split(",") if part.strip() and part.strip() != "none"]
    primary_flag = flags[0] if flags else None

    if primary_flag in METRIC_SORT_CONFIG:
        col, default_asc = METRIC_SORT_CONFIG[primary_flag]
        asc = default_asc if ascending is None else ascending
        if col in subset.columns:
            subset = subset.sort_values(col, ascending=asc, kind="mergesort")

    return subset.reset_index(drop=True)


def inspect_categories(
    df: pd.DataFrame,
    categories: list[str],
    *,
    max_per_category: int | None = MAX_PER_CATEGORY,
    n_images: int | None = None,
    from_end: bool = False,
    ascending: bool | None = None,
    cols: int = COLS,
) -> dict[str, pd.DataFrame]:
    limit = n_images if n_images is not None else max_per_category
    sorted_results: dict[str, pd.DataFrame] = {}

    for reason in categories:
        sorted_subset = sort_category_subset(df, reason, ascending=ascending)
        if sorted_subset.empty:
            continue

        sorted_results[reason] = sorted_subset

        if limit is None:
            rows_to_show = sorted_subset
        elif from_end:
            rows_to_show = sorted_subset.tail(limit)
        else:
            rows_to_show = sorted_subset.head(limit)

        n_imgs = len(rows_to_show)
        n_cols = min(cols, n_imgs)
        n_rows = math.ceil(n_imgs / n_cols)

        position_label = "last" if (from_end and limit is not None) else "first"
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.2, n_rows * 3.2), squeeze=False)
        fig.suptitle(
            f"Reason: {reason} (showing {position_label} {n_imgs} of {len(sorted_subset)} total)",
            fontsize=12,
            fontweight="bold",
        )

        for idx, (_, row) in enumerate(rows_to_show.iterrows()):
            r_idx, c_idx = divmod(idx, n_cols)
            ax = axes[r_idx][c_idx]
            img_path = IMAGES_DIR / row["rel_path"]

            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                ax.imshow(im)

            ax.set_title(
                f"{row['filename']}\nb={row['brightness']:.0f} | blur={row['blur_laplacian_var']:.1f} | c={row['contrast_std']:.1f}",
                fontsize=8,
            )
            ax.axis("off")

        for idx in range(n_imgs, n_rows * n_cols):
            r_idx, c_idx = divmod(idx, n_cols)
            axes[r_idx][c_idx].axis("off")

        plt.tight_layout()
        plt.show()

    return sorted_results


def show_suspicious_images(df: pd.DataFrame, start: int = 0, n: int = 30) -> None:
    batch = df.iloc[start : start + n]

    cols = 5
    rows = math.ceil(len(batch) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 3.5), squeeze=False)
    axes_flat = axes.flatten()

    for ax, (_, row) in zip(axes_flat, batch.iterrows()):
        with Image.open(row["filepath"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")

        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"Original: {row['given_class']}\n"
            f"CLIP: {row['predicted_class']}\n"
            f"CLIP score: {row['ai_confidence']:.3f}\n"
            f"Original score: {row['given_label_probability']:.3f}",
            fontsize=8,
        )

    for ax in axes_flat[len(batch) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()