"""Bird species identification (China list) with BioCLIP 2.

BioCLIP 2 (imageomics/bioclip-2, MIT licence) is a CLIP ViT-L/14 trained on the Tree of Life.
Zero-shot classification compares an image embedding with one text embedding per species.

To keep the offline installer small, only the image tower is shipped (fp16, ~0.6 GB). The text
embeddings for the ~1,400 species on the China list are computed once at development time by
`packaging/species/build_species_text_embeddings.py` and committed as a ~2 MB `.npz` next to the
species CSV, so the text tower is never needed at runtime.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import DEFAULT_SPECIES_MODEL

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).with_name("data")
SPECIES_CSV = DATA_DIR / "china_birds.csv"
SPECIES_TEXT_EMB = DATA_DIR / "china_birds_bioclip2_text.npz"

# BioCLIP 2 image tower (open_clip ViT-L/14 @ 224, see the model's open_clip_config.json)
EMBED_DIM = 768
VISION_CFG = dict(image_size=224, layers=24, width=1024, patch_size=14)
IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
# Neutral fill used when padding a crop to a square (≈ the normalisation mean)
PAD_RGB = (123, 117, 104)

# Only species guesses at least this probable are written as Lightroom keywords
KEYWORD_MIN_PROB = 0.5


@dataclass
class SpeciesGuess:
    zh: str
    latin: str
    en: str
    prob: float


def load_species_table(path: Path = SPECIES_CSV) -> List[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def prepare_crop(crop_rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """Pad the bird crop to a square (so wings of a flying bird are not cropped away) and resize.

    Returns a normalised CHW float32 array.
    """
    import cv2

    h, w = crop_rgb.shape[:2]
    side = max(h, w)
    canvas = np.empty((side, side, 3), dtype=np.uint8)
    canvas[:] = PAD_RGB
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = crop_rgb[:, :, :3]
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    img = cv2.resize(canvas, (size, size), interpolation=interp).astype(np.float32) / 255.0
    img = (img - IMAGE_MEAN) / IMAGE_STD
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def build_visual_tower():
    from open_clip.model import CLIPVisionCfg, _build_vision_tower

    return _build_vision_tower(EMBED_DIM, CLIPVisionCfg(**VISION_CFG), quick_gelu=False)


def export_visual_fp16(source_safetensors: Path, target: Path) -> Path:
    """Extract BioCLIP 2's image tower from the full checkpoint and store it as fp16 safetensors."""
    import torch
    from safetensors.torch import load_file, save_file

    state = load_file(str(source_safetensors))
    visual = {
        k[len("visual.") :]: v.to(torch.float16).contiguous()
        for k, v in sorted(state.items())
        if k.startswith("visual.")
    }
    if not visual:
        raise ValueError("No visual tower weights found in BioCLIP 2 checkpoint")
    tmp = target.with_suffix(".tmp")
    # A single metadata entry keeps the header byte-identical between runs (multi-key metadata is
    # serialised in random order), so the converted file can be pinned by sha256.
    save_file(visual, str(tmp), metadata={"source": "imageomics/bioclip-2 visual tower, float16"})
    tmp.replace(target)
    return target


class SpeciesIdentifier:
    """Lazy-loaded BioCLIP 2 image tower + precomputed China-list text embeddings."""

    def __init__(
        self,
        model_path: Path = DEFAULT_SPECIES_MODEL,
        text_emb_path: Path = SPECIES_TEXT_EMB,
        species_csv: Path = SPECIES_CSV,
        device: Optional[str] = None,
    ):
        self.model_path = Path(model_path)
        self.text_emb_path = Path(text_emb_path)
        self.species_csv = Path(species_csv)
        self.device = device
        self._model = None
        self._text = None
        self._scale = 100.0
        self._species: List[dict] = []
        self._half = False

    @property
    def available(self) -> bool:
        return self.model_path.is_file() and self.text_emb_path.is_file() and self.species_csv.is_file()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from safetensors.torch import load_file

        species = load_species_table(self.species_csv)
        data = np.load(self.text_emb_path, allow_pickle=False)
        latin = [str(x) for x in data["latin"]]
        if latin != [r["latin"] for r in species]:
            raise ValueError("Species text embeddings do not match the species list; rebuild them.")

        if self.device is None:
            from .stage1_detector import _get_torch_device

            self.device = _get_torch_device()
        model = build_visual_tower()
        state = {k: v.float() for k, v in load_file(str(self.model_path)).items()}
        model.load_state_dict(state)
        model.eval()
        self._half = self.device in ("mps", "cuda")
        model = model.to(self.device)
        if self._half:
            model = model.half()
        self._model = model
        self._text = torch.from_numpy(data["emb"].astype(np.float32)).to(self.device)
        self._scale = float(data["logit_scale"])
        self._species = species
        logger.info("Loaded BioCLIP 2 species model (%d species) on %s", len(species), self.device)

    def unload(self) -> None:
        self._model = None
        self._text = None

    def identify(self, crop_rgb: np.ndarray, top_k: int = 3) -> List[SpeciesGuess]:
        if crop_rgb is None or crop_rgb.size == 0:
            return []
        self.load()
        import torch
        import torch.nn.functional as F

        x = torch.from_numpy(prepare_crop(crop_rgb)).unsqueeze(0).to(self.device)
        if self._half:
            x = x.half()
        with torch.inference_mode():
            feat = F.normalize(self._model(x).float(), dim=-1)
            probs = (self._scale * feat @ self._text.T).softmax(dim=-1)[0]
            top = torch.topk(probs, k=min(top_k, probs.numel()))
        out = []
        for p, i in zip(top.values.tolist(), top.indices.tolist()):
            row = self._species[i]
            out.append(SpeciesGuess(zh=row["zh"], latin=row["latin"], en=row["en"], prob=round(float(p), 4)))
        return out
