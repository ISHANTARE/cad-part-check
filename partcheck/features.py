"""Checks 2 and 3: what does DINOv2 see at the place of a part?

DINOv2 is a pretrained vision model. It turns a picture into a grid of descriptions, one for every
14x14 pixel cell. Cells that show similar things get similar descriptions, even if the light, colour
or style differs, so no training is needed here.

Each part is cut out of the CAD image and out of the photo in the same way, at three crop sizes. Its
description is the average over the cells inside the part minus the average over the cells around it.
Subtracting the surroundings removes what the whole picture has in common, such as its lighting and
drawing style. The descriptions are then compared twice: photo with CAD image, and part with part
within the photo.
"""
from dataclasses import dataclass

import cv2
import numpy as np

MODEL_NAME = "facebook/dinov2-small"
CROP, CELL = 224, 14
CELLS = CROP // CELL
CONTEXTS = (1.4, 1.8, 2.4)   # how much wider the cutouts are than the part
SAME_KIND = 0.8              # parts that look more alike than this in the CAD image are the same kind
SAME_SIZE = 2.5              # if their visible areas also differ by less than this factor


class Dino:
    """DINOv2, loaded once and used for every cutout."""

    def __init__(self, name=MODEL_NAME):
        import torch
        from transformers import AutoModel
        self.torch = torch
        try:
            self.net = AutoModel.from_pretrained(name).eval()
        except OSError as error:
            raise RuntimeError(f"Could not load the vision model {name}. The first run needs an internet "
                               "connection to download it (about 90 MB). After that it works offline.") from error
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, crops, batch=16):
        """Describe square RGB crops. Returns an array (crops, CELLS, CELLS, 384)."""
        results = []
        with self.torch.inference_mode():
            for start in range(0, len(crops), batch):
                pixels = self.torch.from_numpy(np.stack(crops[start:start + batch])).permute(0, 3, 1, 2).float() / 255
                layers = self.net((pixels - self.mean) / self.std, output_hidden_states=True).hidden_states
                # The last layer knows best what kind of thing it sees, the one before is steadier when a part is
                # turned. Their average does well at both. The first token sums up the whole picture and is dropped.
                tokens = sum(self.net.layernorm(layer) for layer in layers[-2:])[:, 1:] / 2
                results.append(tokens.reshape(len(pixels), CELLS, CELLS, -1).numpy())
        return np.concatenate(results)


@dataclass
class Cutout:
    """How to cut one part out of an image."""
    grid: np.ndarray      # CROP x CROP x 2: which CAD pixel each crop pixel shows
    inside: np.ndarray    # CELLS x CELLS: True for cells that show the part


def cutouts(labels, parts):
    """Plan the cutouts around every part in the CAD image: part ID -> one Cutout per crop size."""
    return {part: [_cutout(labels, part, context) for context in CONTEXTS] for part in parts}


def look(image, plan, dino, place=None):
    """What DINOv2 sees inside and around every part: two arrays (parts, 384), averaged over the crop sizes.

    `place(part, points)` says where CAD points are found in this image. Leave it out for the CAD image itself.
    """
    crops = []
    for part, sizes in plan.items():
        for cutout in sizes:
            points = cutout.grid.reshape(-1, 2)
            crops.append(cut(image, (points if place is None else place(part, points)).reshape(CROP, CROP, 2)))
    seen = iter(dino(crops))
    inside, around = [], []
    for sizes in plan.values():
        pairs = [(cells[c.inside].mean(0), cells[_surroundings(c.inside)].mean(0)) for c, cells in zip(sizes, seen)]
        inside.append(np.mean([p[0] for p in pairs], 0))
        around.append(np.mean([p[1] for p in pairs], 0))
    return np.stack(inside), np.stack(around)


def unit(vectors):
    """Scale to length 1, so that the product of two vectors is their similarity."""
    return vectors / (np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-9)


def same_kind(inside, area, small):
    """Find repeated parts, such as five equal bolts, from how they look in the CAD image. Names are not used."""
    alike = unit(inside) @ unit(inside).T > SAME_KIND
    ratio = area[:, None] / area[None]
    twins = alike & (ratio < SAME_SIZE) & (ratio > 1 / SAME_SIZE) & small & small[:, None]
    np.fill_diagonal(twins, False)
    return twins


def _cutout(labels, part, context):
    ys, xs = np.nonzero(labels == part)
    centre = np.array([xs.min() + xs.max(), ys.min() + ys.max()]) / 2
    half = max(np.ptp(xs), np.ptp(ys)) / 2 * context
    line = (np.arange(CROP) + 0.5) / CROP * 2 - 1
    grid = np.stack(np.meshgrid(line, line), -1) * half + centre
    shown = cut(labels, grid, labels=True) == part
    share = shown.reshape(CELLS, CELL, CELLS, CELL).mean((1, 3))
    inside = share > 0.6
    if inside.sum() < 3:  # very thin parts: take the three fullest cells
        inside = share >= np.sort(share, axis=None)[-3]
    return Cutout(grid, inside)


def _surroundings(inside):
    return cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0


def cut(image, grid, labels=False):
    """Read the image at the grid positions."""
    step = np.linalg.norm(grid[0, 1] - grid[0, 0])
    if step > 1.2 and not labels:  # shrinking: blur first, or fine patterns turn into false ones
        image = cv2.GaussianBlur(image, (0, 0), 0.5 * step)
    x, y = (grid[..., i].astype(np.float32) for i in (0, 1))
    method = cv2.INTER_NEAREST if labels else cv2.INTER_CUBIC
    return cv2.remap(image, x, y, method, borderMode=cv2.BORDER_CONSTANT if labels else cv2.BORDER_REFLECT)
