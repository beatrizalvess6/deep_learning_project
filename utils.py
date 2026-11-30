from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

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
