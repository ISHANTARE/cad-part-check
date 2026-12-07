"""The whole check for one photo: align the CAD view, run the three checks on every visible part, decide, report."""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .align import Alignment, EdgeMap, align, move_points
from .data import MIN_VISIBLE_AREA, denoise, load_model, load_photo
from .decide import DOUBT, Evidence, Weights, score_parts
from .features import Dino, cutouts, look, same_kind, unit
from .outline import fasteners, fit_parts


@dataclass
class PartResult:
    id: int
    name: str
    status: str                  # "present", "absent" or "not visible"
    score: float = None          # 0 to 1; None if the part is not visible
    outline: float = None        # the three checks behind the score
    cad_match: float = None
    twin_match: float = None     # None for parts that have no twins
    shift: tuple = None          # x, y in pixels of the original photo, relative to the aligned CAD position
    check_by_eye: bool = False


@dataclass
class Report:
    title: str
    cad_path: object
    photo_path: object
    parts: list
    quality: float               # how well the CAD view fits the photo, 0 to 1
    reliable: bool
    working_shape: tuple         # height and width that the shapes refer to
    cad_shapes: dict             # part ID -> outlines in the CAD image
    photo_shapes: dict           # part ID -> outlines in the photo

    @property
    def warning(self):
        if self.reliable:
            return ""
        return (f"Warning: only {self.quality:.0%} of the CAD outline fits this photo. "
                "Check that the photo belongs to this CAD view. The results below are not reliable.")


@dataclass
class Measurements:
    """What was measured in one photo, before any decision."""
    evidence: Evidence           # for the parts that are visible in the CAD view and inside the photo
    alignment: Alignment
    labels: np.ndarray           # the mask, moved onto the photo
    fits: dict                   # part ID -> Fit


class Inspector:
    """Checks photos against one CAD view. The CAD side is prepared once and reused for every photo."""

    def __init__(self, case, dino=None, weights=None):
        self.case = case
        self.dino = dino or Dino()
        self.weights = weights or Weights.load()
        self.use_model(load_model(case))

    def use_model(self, model):
        self.model = model
        self.plan = cutouts(model.labels, model.visible)
        inside, around = look(model.cad, self.plan, self.dino)
        self.cad_look = unit(inside - around)
        area = np.array([(model.labels == p).sum() for p in model.visible], float)
        self.twins = same_kind(inside, area, np.isin(model.visible, fasteners(model.labels, model.visible)))

    def measure(self, photo):
        """Align the CAD view to a photo (RGB, working size) and run the three checks."""
        model = self.model
        photo = denoise(photo, model.labels > 0)
        alignment = align(model.labels, photo)
        labels = cv2.warpPerspective(model.labels, alignment.matrix, model.labels.shape[::-1], flags=cv2.INTER_NEAREST)
        parts = [p for p in model.visible
                 if (labels == p).sum() >= max(MIN_VISIBLE_AREA, 0.5 * (model.labels == p).sum())]
        if not parts:
            nothing = np.zeros((0, 0))
            return Measurements(Evidence([], np.zeros(0), np.zeros(0), nothing, nothing > 0), alignment, labels, {})
        surface = cv2.erode((labels > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        fits = fit_parts(labels, parts, EdgeMap(photo, inside=surface))

        def place(part, points):
            # Follow the part's position and size, but not its rotation: a round washer fits at any angle.
            return fits[part].place(move_points(alignment.matrix, points), turn=False)

        inside, around = look(photo, {p: self.plan[p] for p in parts}, self.dino, place)
        seen = unit(inside - around)
        index = [model.visible.index(p) for p in parts]
        evidence = Evidence(parts, np.array([fits[p].score for p in parts]), (seen * self.cad_look[index]).sum(1),
                            seen @ seen.T, self.twins[np.ix_(index, index)])
        return Measurements(evidence, alignment, labels, fits)

    def inspect(self, photo_path, title=None):
        """Check one photo file and return a Report."""
        model = self.model
        found = self.measure(load_photo(photo_path, model))
        evidence = found.evidence
        scores, twin_match = score_parts(evidence, self.weights)
        results = {part: PartResult(part, name, "not visible") for part, name in model.parts.items()}
        cad_shapes, photo_shapes = {}, {}
        for i, part in enumerate(evidence.parts):
            score, fit = float(scores[i]), found.fits[part]
            present = score >= 0.5
            results[part] = replace(
                results[part], status="present" if present else "absent", score=score,
                outline=float(evidence.outline[i]), cad_match=float(evidence.cad_match[i]),
                twin_match=None if np.isnan(twin_match[i]) else float(twin_match[i]),
                shift=tuple(float(v) * model.scale for v in fit.shift) if present else None,
                check_by_eye=DOUBT[0] < score < DOUBT[1])
            cad_shapes[part] = _shapes(model.labels == part)
            expected = [move_points(found.alignment.matrix, p) for p in cad_shapes[part]]
            photo_shapes[part] = [fit.place(p) for p in expected] if present else expected
        return Report(title or photo_path.stem, self.case.cad, photo_path, [results[p] for p in sorted(results)],
                      found.alignment.quality, found.alignment.reliable, model.labels.shape, cad_shapes, photo_shapes)


def _shapes(mask):
    """Outlines to draw. A washer half covered by its bolt is a crescent in the mask, so its full disc is drawn."""
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    shapes = []
    for contour in contours:
        if len(contour) > 12:
            hull = cv2.convexHull(contour)
            crescent = cv2.contourArea(contour) < 0.75 * cv2.contourArea(hull)
            shapes.append((hull if crescent else contour)[:, 0].astype(float))
    return shapes
