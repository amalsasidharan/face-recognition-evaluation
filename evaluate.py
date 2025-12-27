import os
import random
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from PIL import Image

from dataset import FaceDataset
from model import FaceEmbeddingModel


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    a = a.astype(np.float32, copy=False)
    b = b.astype(np.float32, copy=False)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def extract_embeddings(
    dataset: FaceDataset, model: FaceEmbeddingModel
) -> Tuple[Dict[int, List[np.ndarray]], int]:
    """
    Extract embeddings for all images in the evaluation dataset.

    Returns:
        embeddings_by_label: Mapping from integer label to list of embeddings.
        skipped_count: Number of images where no face embedding was obtained.
    """
    embeddings_by_label: Dict[int, List[np.ndarray]] = defaultdict(list)
    skipped_count = 0

    # Use the stored file paths rather than the tensor interface to avoid
    # double preprocessing and to keep full control over image format.
    for image_path, label in dataset.samples:
        # Load image via PIL to ensure consistent RGB output.
        try:
            pil_img = Image.open(image_path).convert("RGB")
            img = np.array(pil_img)
        except Exception:
            skipped_count += 1
            continue

        embedding = model.get_embedding(img)
        if embedding is None:
            skipped_count += 1
            continue

        embeddings_by_label[label].append(embedding)

    return embeddings_by_label, skipped_count


def build_pairs(
    embeddings_by_label: Dict[int, List[np.ndarray]]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build verification pairs (positive and negative) and corresponding labels.

    Returns:
        similarities: Array of cosine similarity scores.
        labels: Array of binary labels (1 for same identity, 0 for different).
    """
    similarities: List[float] = []
    labels: List[int] = []

    # Positive pairs: same identity
    for emb_list in embeddings_by_label.values():
        if len(emb_list) < 2:
            continue
        for e1, e2 in combinations(emb_list, 2):
            similarities.append(cosine_similarity(e1, e2))
            labels.append(1)

    # Negative pairs: different identities
    label_ids = sorted(embeddings_by_label.keys())
    for i, label_a in enumerate(label_ids):
        for label_b in label_ids[i + 1 :]:
            emb_list_a = embeddings_by_label[label_a]
            emb_list_b = embeddings_by_label[label_b]
            for e1, e2 in product(emb_list_a, emb_list_b):
                similarities.append(cosine_similarity(e1, e2))
                labels.append(0)

    return np.array(similarities, dtype=np.float32), np.array(labels, dtype=np.int32)


def plot_roc_pr(
    similarities: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
) -> None:
    """Plot ROC and Precision-Recall curves and save to disk."""
    fpr, tpr, _ = roc_curve(labels, similarities)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(labels, similarities)
    pr_auc = auc(recall, precision)

    # ROC curve
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Baseline")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png")
    plt.close()

    # Precision-Recall curve
    plt.figure()
    plt.plot(recall, precision, label=f"PR curve (AUC = {pr_auc:.4f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - Baseline")
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png")
    plt.close()


def plot_similarity_distributions(
    similarities: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
) -> None:
    """Plot similarity score distributions for same vs different identities."""
    same = similarities[labels == 1]
    different = similarities[labels == 0]

    plt.figure()
    bins = np.linspace(-1.0, 1.0, 50)
    plt.hist(
        same,
        bins=bins,
        alpha=0.6,
        label="Same Identity",
        density=True,
    )
    plt.hist(
        different,
        bins=bins,
        alpha=0.6,
        label="Different Identities",
        density=True,
    )
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Density")
    plt.title("Similarity Distributions - Baseline")
    plt.legend(loc="upper left")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "similarity_distributions.png")
    plt.close()


def main() -> None:
    """Run baseline evaluation on the evaluation split only."""
    set_seed(42)

    eval_root = "D:/np/data"

    finetuned_path = Path("outputs") / "finetuned" / "facenet_finetuned.pth"
    if finetuned_path.is_file():
        eval_mode = "finetuned"
        output_dir = Path("outputs") / "finetuned"
        print(f"Using finetuned weights at {finetuned_path}")
    else:
        eval_mode = "baseline"
        output_dir = Path("outputs") / "baseline"
        print("Finetuned weights not found; using baseline pretrained model.")

    # Ensure we only touch the evaluation split.
    eval_dataset = FaceDataset(split="eval", root_dir=eval_root, transform=None)
    model = FaceEmbeddingModel()

    if eval_mode == "finetuned":
        state = torch.load(finetuned_path, map_location="cpu")
        pruned_state = {k: v for k, v in state.items() if not k.startswith("logits.")}
        model.resnet.load_state_dict(pruned_state, strict=False)
        model.resnet.eval()
        print("Loaded finetuned backbone weights (classifier head ignored).")

    embeddings_by_label, skipped = extract_embeddings(eval_dataset, model)

    print(f"Total identities with embeddings: {len(embeddings_by_label)}")
    print(f"Number of images skipped (no usable face detected): {skipped}")

    if not embeddings_by_label:
        print("No embeddings were extracted; aborting evaluation.")
        return

    similarities, labels = build_pairs(embeddings_by_label)
    if similarities.size == 0:
        print("No verification pairs could be formed; aborting evaluation.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_roc_pr(similarities, labels, output_dir)
    plot_similarity_distributions(similarities, labels, output_dir)

    print(f"Evaluation completed in '{eval_mode}' mode. Plots saved to: {output_dir}")


if __name__ == "__main__":
    main()


