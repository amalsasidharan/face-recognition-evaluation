import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
from torch.utils.data import Dataset

from dataset import FaceDataset


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FaceTrainDataset(Dataset):
    """
    Thin wrapper over FaceDataset to expose image paths and labels
    without additional transforms, leaving face detection/alignment to MTCNN.
    """

    def __init__(self, base_dataset: FaceDataset) -> None:
        self.samples: List[Tuple[str, int]] = base_dataset.samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.samples[idx]


def load_image_rgb(path: str) -> Image.Image:
    """Load an image file and convert to RGB."""
    with Image.open(path) as img:
        return img.convert("RGB")


def create_model(num_classes: int) -> InceptionResnetV1:
    """
    Create the FaceNet model with only the final fully connected layer trainable.
    """
    model = InceptionResnetV1(pretrained="vggface2", classify=True, num_classes=num_classes)

    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze final classification layer
    for param in model.logits.parameters():
        param.requires_grad = True

    # Keep backbone (including BatchNorm) in eval mode; train only the classifier head.
    model.eval()
    model.logits.train()

    return model


def train() -> None:
    """Fine-tune the final layer of FaceNet on the training dataset."""
    set_seed(42)

    device = torch.device("cpu")
    data_root = "D:/np/data"

    # Load training data only
    base_dataset = FaceDataset(split="train", root_dir=data_root, transform=None)
    train_dataset = FaceTrainDataset(base_dataset)
    num_classes = len(base_dataset.identity_to_label)

    mtcnn = MTCNN(
        image_size=160,
        margin=0,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=True,
        device=device,
        keep_all=False,
    )

    model = create_model(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    epochs = 5
    batch_size = 8

    output_path = Path("outputs") / "finetuned"
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_path / "facenet_finetuned.pth"

    for epoch in range(1, epochs + 1):
        # Keep backbone in eval mode to avoid BatchNorm updates; train only classifier.
        model.eval()
        model.logits.train()
        running_loss = 0.0
        samples_processed = 0
        skipped = 0

        # Simple batching over dataset indices
        indices = list(range(len(train_dataset)))
        random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            images = []
            labels = []

            for idx in batch_indices:
                image_path, label = train_dataset[idx]
                try:
                    pil_img = load_image_rgb(image_path)
                except Exception:
                    skipped += 1
                    continue

                try:
                    aligned = mtcnn(pil_img)
                except Exception:
                    skipped += 1
                    continue

                if aligned is None:
                    skipped += 1
                    continue

                images.append(aligned)
                labels.append(label)

            if not images:
                continue

            batch_images = torch.stack(images).to(device)  # (B, 3, 160, 160)
            batch_labels = torch.tensor(labels, dtype=torch.long, device=device)

            optimizer.zero_grad()
            with torch.set_grad_enabled(True):
                outputs = model(batch_images)  # (B, num_classes)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * batch_images.size(0)
            samples_processed += batch_images.size(0)

        epoch_loss = running_loss / max(1, samples_processed)
        print(
            f"Epoch {epoch}/{epochs} - Loss: {epoch_loss:.4f} "
            f"(processed: {samples_processed}, skipped: {skipped})"
        )

    # Save fine-tuned weights (state dict)
    torch.save(model.state_dict(), checkpoint_file)
    print(f"Saved fine-tuned model to {checkpoint_file}")


if __name__ == "__main__":
    train()

