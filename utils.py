import os
from pathlib import Path
from typing import Iterable, Set


def _is_image_file(path: Path) -> bool:
    """Check if the path has an image extension."""
    return path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}


def _normalize_path(path: Path) -> str:
    """
    Normalize a path for cross-platform comparison.
    - Resolve symlinks.
    - Convert separators to POSIX style.
    - Apply OS-specific case normalization.
    """
    resolved = path.resolve()
    posix_path = resolved.as_posix()
    return os.path.normcase(posix_path)


def _collect_image_paths(root: Path) -> Set[str]:
    """
    Recursively collect normalized image file paths under the given root.
    Raises FileNotFoundError if the root does not exist or is not a directory.
    """
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"Path is not a directory: {root}")

    normalized_paths: Set[str] = set()
    for path in root.rglob("*"):
        if _is_image_file(path):
            normalized_paths.add(_normalize_path(path))
    return normalized_paths


def verify_no_data_leakage(train_root: str, eval_root: str) -> None:
    """
    Ensure there is no file-level overlap between train and eval data trees.

    Args:
        train_root: Path to the training data directory.
        eval_root: Path to the evaluation data directory.

    Raises:
        RuntimeError: If any overlapping image files are found.
        FileNotFoundError: If provided directories are invalid.
    """
    train_dir = Path(train_root)
    eval_dir = Path(eval_root)

    train_images = _collect_image_paths(train_dir)
    eval_images = _collect_image_paths(eval_dir)

    overlap = train_images.intersection(eval_images)
    if overlap:
        sample = next(iter(overlap))
        raise RuntimeError(
            "Data leakage detected: train and eval share image files. "
            f"Overlap count: {len(overlap)}. Example: {sample}"
        )

    print(f"No data leakage detected between '{train_dir}' and '{eval_dir}'.")

