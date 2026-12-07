"""Find and read inspection cases: CAD image, part mask, part names and real photos."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

WORKING_SIZE = 1600      # longest image side used for all processing
MIN_VISIBLE_AREA = 100   # pixels at working size; anything smaller is too little to judge
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Case:
    """One CAD view and the photos to compare with it (file paths only)."""
    name: str
    cad: Path
    mask: Path
    names: Path
    photos: list


@dataclass
class Model:
    """The CAD side of a case, resized to the working size."""
    cad: np.ndarray      # RGB image
    labels: np.ndarray   # part ID per pixel, 0 = background
    parts: dict          # every part in the JSON: ID -> name
    visible: list        # IDs that really show up in this view
    full_size: tuple     # (width, height) of the original files

    @property
    def scale(self):
        """Original pixels per working pixel."""
        return self.full_size[0] / self.labels.shape[1]


def find_cases(root):
    """Find every case in a folder and its sub-folders.

    Two naming styles are understood:
      supplied data:  FG_00.png (CAD), BG_00*.png (photos), Mask_00*.bmp, *.json
      assignment:     <name>_CAD.png, <name>_Real.jpeg, <name>_Mask.png, <name>_PartNamesToPixelMap.json
    """
    root = Path(root)
    cases = []
    for folder in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        jsons = sorted(folder.glob("*.json"))
        views = [(p, re.fullmatch(r"FG_(\d+)", p.stem)) for p in images]
        views = [(p, m.group(1)) for p, m in views if m]
        for cad, view in views:
            mask = _first(images, f"Mask_{view}", folder)
            names = next((j for j in jsons if mask.name in j.read_text("utf-8-sig")), jsons[0] if jsons else None)
            name = folder.resolve().name + (f"_{view}" if len(views) > 1 else "")
            cases.append(_case(name, cad, mask, names, images, f"BG_{view}"))
        for cad in [p for p in images if p.stem.endswith("_CAD")]:
            name = cad.stem[:-len("_CAD")]
            names = next((j for j in jsons if j.stem == f"{name}_PartNamesToPixelMap"), None)
            cases.append(_case(name, cad, _first(images, f"{name}_Mask", folder), names, images, f"{name}_Real"))
    return cases


def _first(images, prefix, folder):
    for path in images:
        if path.stem.startswith(prefix):
            return path
    raise FileNotFoundError(f"No image called {prefix}* in {folder}")


def _case(name, cad, mask, names, images, photo_prefix):
    if names is None:
        raise FileNotFoundError(f"No part-name JSON found next to {cad}")
    photos = [p for p in images if p.stem.startswith(photo_prefix)]
    if not photos:
        raise FileNotFoundError(f"No real photo called {photo_prefix}* next to {cad}")
    return Case(name, cad, mask, names, photos)


def read_part_names(path, mask_name):
    """Return {part ID: part name}, whichever way the JSON is laid out."""
    data = json.loads(Path(path).read_text("utf-8-sig"))
    if isinstance(data, dict) and any(isinstance(v, list) for v in data.values()):
        # Supplied layout: {"<mask file>": [parts]}. The key is not always the real file name.
        data = data.get(mask_name) or next(v for v in data.values() if isinstance(v, list))
    if isinstance(data, list):
        return {int(p["StencilValue"]): str(p["Name"]) for p in data}
    if all(isinstance(v, (int, float)) for v in data.values()):
        return {int(v): str(k) for k, v in data.items()}
    return {int(k): str(v) for k, v in data.items()}


def clean_mask(ids):
    """Remove the ghost parts that anti-aliasing leaves along every edge.

    Where part 2 meets the background (0), the renderer blends them into pixels of value 1,
    which is another part's ID. Those fringes are one or two pixels thin, so a 3x3 opening
    removes them. Every removed pixel then takes the ID of the nearest solid region.
    """
    solid = np.full(ids.shape, -1, np.int16)
    for value in np.unique(ids):
        core = cv2.morphologyEx((ids == value).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        solid[core > 0] = value
    unknown = (solid < 0).astype(np.uint8)
    nearest = cv2.distanceTransformWithLabels(unknown, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    value_of = np.zeros(nearest.max() + 1, np.uint8)
    value_of[nearest[unknown == 0]] = solid[unknown == 0]
    return value_of[nearest]


def load_model(case):
    """Read the CAD image, mask and part names of a case."""
    cad = read_rgb(case.cad)
    ids = np.asarray(Image.open(case.mask))
    ids = ids[..., :3].max(-1) if ids.ndim == 3 else ids  # the ID is stored in one colour channel
    if ids.shape != cad.shape[:2]:
        raise ValueError(f"{case.mask.name} and {case.cad.name} have different sizes.")
    if ids.max() > 255:
        raise ValueError(f"{case.mask.name} has part IDs above 255. Only 8-bit masks are supported.")
    height, width = ids.shape
    factor = WORKING_SIZE / max(height, width)
    size = (round(width * factor), round(height * factor))
    labels = cv2.resize(clean_mask(ids.astype(np.uint8)), size, interpolation=cv2.INTER_NEAREST)
    parts = read_part_names(case.names, case.mask.name)
    visible = [v for v in sorted(parts) if (labels == v).sum() >= MIN_VISIBLE_AREA]
    if not visible:
        raise ValueError(f"None of the IDs in {case.names.name} appear in {case.mask.name}. Do the two files belong together?")
    return Model(_resize(cad, size), labels, parts, visible, (width, height))


def read_rgb(path):
    """Read an image upright and opaque, at its original size."""
    image = ImageOps.exif_transpose(Image.open(path))  # phones store rotation as a tag
    rgba = np.asarray(image.convert("RGBA"))
    rgb = rgba[..., :3].copy()
    holes = (rgba[..., 3] < 255).astype(np.uint8)
    if 0 < holes.sum() < 0.02 * holes.size:  # specks left behind by image editing
        rgb = cv2.inpaint(rgb, cv2.dilate(holes, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    return rgb


def load_photo(path, model):
    """Read a real photo at the same working size as the CAD image."""
    photo = read_rgb(path)
    height, width = photo.shape[:2]
    target_h, target_w = model.labels.shape
    if abs((width / height) / (target_w / target_h) - 1) > 0.01:
        raise ValueError(f"{Path(path).name} is {width}x{height}, a different shape from the CAD image "
                         f"({model.full_size[0]}x{model.full_size[1]}). It must be the same camera view.")
    return _resize(photo, (target_w, target_h))


def denoise(photo, inside):
    """Smooth out camera noise before looking for edges. Clean photos come back unchanged.

    The noise level is the typical pixel-to-pixel jitter on the object (`inside`), which is mostly smooth metal.
    """
    grey = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
    jitter = cv2.filter2D(grey, -1, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32))
    level = float(np.median(np.abs(jitter[inside]))) / (0.6745 * 6)  # standard deviation in grey levels
    if level < 1.5:
        return photo
    return cv2.fastNlMeansDenoisingColored(photo, None, 1.3 * level, 1.6 * level, 5, 13)


def _resize(image, size):
    shrink = size[0] < image.shape[1]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
