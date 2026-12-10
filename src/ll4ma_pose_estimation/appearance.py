"""Which object a segment is, by its look: its crop against the objects' reference crops.

As CNOS and SAM-6D tell objects apart: each crop (the mask's box, squared, with what's outside
the mask blacked out) becomes a DINOv2 descriptor, and an object's score for a segment is the mean
cosine similarity of the segment's descriptor to its ``top_k`` most similar reference crops. The
square keeps the object's proportions (a 1-notch log is squat, a 2-notch one long).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import cv2
import numpy as np
import torch

from .config import AppearanceConfig, MatchingConfig
from .frames import Frame, Segmentation
from .matching import Match, usable_segments
from .objects import ObjectLibrary
from .paths import huggingface_cache

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet's, as DINOv2 was trained
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def segment_crop(rgb: np.ndarray, mask: np.ndarray, size: int, context: float = 0.1) -> np.ndarray:
    """(size, size, 3) uint8: a square around the mask's box (its longer side times 1 +
    ``context``), what's outside the mask black, padded black past the image's edge."""
    v, u = np.nonzero(mask)
    if len(v) == 0:
        return np.zeros((size, size, 3), np.uint8)
    cu, cv = (u.min() + u.max() + 1) / 2, (v.min() + v.max() + 1) / 2
    side = max(int(np.ceil(max(u.max() - u.min() + 1, v.max() - v.min() + 1) * (1 + context))), 2)
    u0, v0 = int(round(cu - side / 2)), int(round(cv - side / 2))
    masked = np.where(mask[..., None], rgb, 0).astype(np.uint8)
    square = np.zeros((side, side, 3), np.uint8)
    h, w = mask.shape
    su0, sv0 = max(u0, 0), max(v0, 0)
    su1, sv1 = min(u0 + side, w), min(v0 + side, h)
    square[sv0 - v0 : sv1 - v0, su0 - u0 : su1 - u0] = masked[sv0:sv1, su0:su1]
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(square, (size, size), interpolation=interpolation)


class Dinov2Embedder:
    """Crops (N, S, S, 3) uint8 -> (N, D) unit descriptors: DINOv2's pooled CLS token. The model
    loads on first use (from ``weights/huggingface``, else downloaded there)."""

    def __init__(self, config: AppearanceConfig, device: str = "cuda") -> None:
        self.config = config
        self.device = device
        self.model = None

    def load(self):
        if self.model is None:
            from transformers import AutoModel

            # Once FoundationPose is imported, new tensors default to CUDA, and transformers then
            # won't load a model (it wants accelerate): load with the CPU default, then put it back.
            default = torch.empty(0).type()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # set_default_tensor_type: deprecated
                torch.set_default_tensor_type(torch.FloatTensor)
                try:
                    model = AutoModel.from_pretrained(self.config.model,
                                                      revision=self.config.revision,
                                                      cache_dir=huggingface_cache())  # fmt: skip
                finally:
                    torch.set_default_tensor_type(default)
            self.model = model.to(self.device).eval()
        return self.model

    @torch.no_grad()
    def __call__(self, crops: np.ndarray) -> np.ndarray:
        model = self.load()
        out = []
        for start in range(0, len(crops), self.config.batch_size):
            batch = np.asarray(crops[start : start + self.config.batch_size], dtype=np.float32)
            batch = (batch / 255.0 - _MEAN) / _STD
            pixels = torch.as_tensor(batch.transpose(0, 3, 1, 2), device=self.device)
            pooled = model(pixel_values=pixels).pooler_output
            out.append(torch.nn.functional.normalize(pooled.float(), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


class AppearanceMatcher:
    """``match(frame, segmentation)``: each usable segment's most similar object (see the
    module's docs). ``embed``: crops -> unit descriptors (default: DINOv2)."""

    def __init__(
        self,
        library: ObjectLibrary,
        config: AppearanceConfig | None = None,
        matching: MatchingConfig | None = None,
        device: str = "cuda",
        embed: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.library = library
        self.config = config or AppearanceConfig()
        self.matching = matching or MatchingConfig()
        self.embed = embed or Dinov2Embedder(self.config, device)
        if library.references is None:
            raise ValueError("matching by look needs reference views ('references' in the YAML)")
        size = self.config.crop_size
        crops, owners = [], []
        for name in library.names:
            for crop in library.references.crops(name):
                crops.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
                owners.append(name)
        missing = sorted(set(library.names) - set(owners))
        if missing:
            raise ValueError(f"no reference crops for {missing} (ll4ma-pose build-refs)")
        self.owners = np.array(owners)
        self.references = self.embed(np.stack(crops))

    def match(self, frame: Frame, segmentation: Segmentation) -> list[Match]:
        labels = usable_segments(segmentation, self.matching)
        if not labels:
            return []
        cfg = self.config
        crops = np.stack([segment_crop(frame.rgb, segmentation.mask(label), cfg.crop_size,
                                       cfg.context) for label in labels])  # fmt: skip
        return self.match_descriptors(labels, self.embed(crops))

    def match_descriptors(self, labels: list[int], descriptors: np.ndarray) -> list[Match]:
        """Matches for segments ``labels`` from their unit descriptors (N, D)."""
        cfg = self.config
        similarity = descriptors @ self.references.T  # (segments, reference crops)
        names = self.library.names
        scores = np.zeros((len(labels), len(names)))
        for j, name in enumerate(names):
            own = np.sort(similarity[:, self.owners == name], axis=1)[:, ::-1]
            scores[:, j] = own[:, : cfg.top_k].mean(axis=1)
        matches = []
        for i, label in enumerate(labels):
            order = np.argsort(-scores[i])
            best = float(scores[i, order[0]])
            runner_up = float(scores[i, order[1]]) if len(order) > 1 else -1.0
            matches.append(Match(
                label=int(label), name=names[order[0]], pose=None, score=best,
                fitness=float("nan"), coverage=float("nan"),
                accepted=best >= cfg.min_similarity and best - runner_up >= cfg.margin,
                scores={n: float(scores[i, j]) for j, n in enumerate(names)},
            ))  # fmt: skip
        return matches
