#!/usr/bin/env python3
"""Precompute BioCLIP 2 text embeddings for the China species list.

The result (`backend/birdcull/data/china_birds_bioclip2_text.npz`, ~2 MB) is committed, so the app
only needs BioCLIP 2's image tower at runtime. Re-run this whenever `china_birds.csv` changes.

Each species is described with its full taxonomy and English common name, the label style BioCLIP
was trained on, and averaged over open_clip's 80 standard ImageNet prompt templates
("a photo of a {}.", ...), as pybioclip does for custom labels.

Usage:
  python build_species_text_embeddings.py [BIOCLIP2_DIR]
BIOCLIP2_DIR is a local snapshot of imageomics/bioclip-2 (defaults to downloading the pinned revision).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from birdcull.config import SPECIES_SOURCE_REPO, SPECIES_SOURCE_REVISION  # noqa: E402
from birdcull.species_id import SPECIES_CSV, SPECIES_TEXT_EMB  # noqa: E402


def species_label(row: dict) -> str:
    genus, epithet = row["latin"].split(" ", 1)
    taxonomy = f"Animalia Chordata Aves {row['order']} {row['family']} {genus} {epithet}"
    return f"{taxonomy} with common name {row['en']}"


@torch.no_grad()
def main(argv: list[str]) -> int:
    if len(argv) > 1:
        model_id = f"local-dir:{argv[1]}"
    else:
        from huggingface_hub import snapshot_download

        model_id = "local-dir:" + snapshot_download(SPECIES_SOURCE_REPO, revision=SPECIES_SOURCE_REVISION)
    model = open_clip.create_model(model_id).eval()
    tokenizer = open_clip.get_tokenizer(model_id)

    with open(SPECIES_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    embs = []
    for i, row in enumerate(rows, start=1):
        label = species_label(row)
        tokens = tokenizer([template(label) for template in OPENAI_IMAGENET_TEMPLATES])
        e = F.normalize(model.encode_text(tokens), dim=-1).mean(dim=0)
        embs.append(e / e.norm())
        if i % 100 == 0:
            print(f"{i}/{len(rows)}")
    emb = torch.stack(embs).numpy().astype(np.float16)
    np.savez_compressed(
        SPECIES_TEXT_EMB,
        emb=emb,
        latin=np.array([r["latin"] for r in rows]),
        logit_scale=np.float32(model.logit_scale.exp().item()),
    )
    print(f"Wrote {SPECIES_TEXT_EMB} ({emb.shape[0]} species)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
