import os
from typing import Callable, Dict, List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class FaceDataset(Dataset):
    """
    PyTorch Dataset for face recognition.
    Expects directory layout: D:/np/data/{split}/{identity_name}/*.jpg
    """

    _VALID_SPLITS = {"train", "eval"}

    def __init__(
        self,
        split: str,
        root_dir: str = "D:/np/data",
        transform: Callable = None,
    ) -> None:
        """
        Args:
            split: Dataset split, one of {"train", "eval"}.
            root_dir: Root directory containing the data.
            transform: Optional transform applied after default preprocessing.
        """
        if split not in self._VALID_SPLITS:
            raise ValueError(f"split must be one of {self._VALID_SPLITS}, got '{split}'.")

        if not os.path.isdir(root_dir):
            raise FileNotFoundError(f"Root directory '{root_dir}' does not exist.")

        self.split = split
        self.root_dir = root_dir
        self.split_dir = os.path.join(root_dir, split)

        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"Split directory '{self.split_dir}' does not exist.")

        self.identity_to_label: Dict[str, int] = {}
        self.samples: List[Tuple[str, int]] = []

        self._scan_directories()

        if len(self.samples) == 0:
            raise ValueError(f"No image files found in split '{split}'.")

        self.default_transform = transforms.Compose(
            [
                transforms.Resize((112, 112)),
                transforms.ToTensor(),  # Converts to [0,1] and reorders to CxHxW
            ]
        )
        self.user_transform = transform

    def _scan_directories(self) -> None:
        """Populate samples and labels by scanning identity folders."""
        identity_names = [
            name
            for name in os.listdir(self.split_dir)
            if os.path.isdir(os.path.join(self.split_dir, name))
        ]

        if len(identity_names) == 0:
            raise ValueError(f"No identity folders found in '{self.split_dir}'.")

        for label, identity in enumerate(sorted(identity_names)):
            identity_path = os.path.join(self.split_dir, identity)
            image_files = self._list_images(identity_path)

            if len(image_files) == 0:
                raise ValueError(f"Identity folder '{identity_path}' contains no images.")

            self.identity_to_label[identity] = label
            for img_path in image_files:
                self.samples.append((img_path, label))

    @staticmethod
    def _list_images(directory: str) -> List[str]:
        """
        Recursively collect all image files under the given directory.
        Supported extensions (case-insensitive): .jpg, .jpeg, .png
        """
        valid_exts = {".jpg", ".jpeg", ".png"}
        image_files: List[str] = []

        for root, _, files in os.walk(directory):
            for filename in files:
                _, ext = os.path.splitext(filename)
                if ext.lower() in valid_exts:
                    image_files.append(os.path.join(root, filename))

        return sorted(image_files)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        if index < 0 or index >= len(self.samples):
            raise IndexError("Index out of range.")

        image_path, label = self.samples[index]
        with Image.open(image_path) as img:
            img = img.convert("RGB")

        image = self.default_transform(img)
        if self.user_transform is not None:
            image = self.user_transform(image)

        return image, label

