import threading
from typing import Optional

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image


class FaceEmbeddingModel:
    """
    Face embedding extractor using facenet-pytorch.

    - Uses MTCNN for face detection and alignment (CPU only).
    - Uses InceptionResnetV1 pretrained on VGGFace2 to produce 512-D embeddings.
    - Accepts input images as NumPy arrays in RGB or BGR format.
    """

    _mtcnn: Optional[MTCNN] = None
    _resnet: Optional[InceptionResnetV1] = None
    _model_lock = threading.Lock()

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self._ensure_models_loaded()

    @classmethod
    def _ensure_models_loaded(cls) -> None:
        """Lazily initialize MTCNN and InceptionResnetV1 once (thread-safe)."""
        if cls._mtcnn is not None and cls._resnet is not None:
            return

        with cls._model_lock:
            if cls._mtcnn is not None and cls._resnet is not None:
                return

            try:
                mtcnn = MTCNN(
                    image_size=160,
                    margin=0,
                    min_face_size=20,
                    thresholds=[0.6, 0.7, 0.7],
                    factor=0.709,
                    post_process=True,
                    device="cpu",
                    keep_all=False,
                )
                resnet = InceptionResnetV1(pretrained="vggface2").eval()
                cls._mtcnn = mtcnn
                cls._resnet = resnet
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize FaceNet models: {exc}") from exc

    @property
    def mtcnn(self) -> MTCNN:
        if self._mtcnn is None or self._resnet is None:
            self._ensure_models_loaded()
        return self._mtcnn  # type: ignore[return-value]

    @property
    def resnet(self) -> InceptionResnetV1:
        if self._mtcnn is None or self._resnet is None:
            self._ensure_models_loaded()
        return self._resnet  # type: ignore[return-value]

    @staticmethod
    def _to_rgb(image: np.ndarray) -> Image.Image:
        """
        Convert input NumPy image to RGB PIL Image.

        Accepts BGR or RGB uint8 arrays of shape (H, W, 3). Converts grayscale
        to 3 channels if needed.
        """
        if image is None:
            raise ValueError("Input image is None.")

        if image.ndim == 2:
            image = np.stack([image, image, image], axis=-1)

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected image with shape (H, W, 3); got {image.shape}.")

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        mean_b, mean_g, mean_r = image.mean(axis=(0, 1))
        if mean_r <= mean_b:
            image = image[:, :, ::-1]  # BGR -> RGB

        return Image.fromarray(image, mode="RGB")

    def get_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect, align, and embed the largest face.

        Args:
            image: NumPy array (RGB or BGR), shape (H, W, 3), dtype uint8 or convertible.

        Returns:
            512-D embedding as a NumPy array, or None if no face is detected or on failure.
        """
        try:
            pil_image = self._to_rgb(image)
        except Exception:
            return None

        try:
            with torch.no_grad():
                aligned = self.mtcnn(pil_image)
                if aligned is None:
                    return None

                aligned = aligned.to(self.device).unsqueeze(0)  # (1, 3, 160, 160)
                embedding = self.resnet(aligned)  # (1, 512)
                embedding_np = embedding.squeeze(0).cpu().numpy()
        except Exception:
            return None

        if embedding_np.shape[0] != 512:
            return None

        return embedding_np


