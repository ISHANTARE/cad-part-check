"""Slide the CAD outlines onto the edges of the photo.

This is the idea AR "model target" trackers use. For every point on a CAD outline, look along
the outline's normal for the strongest edge in the photo, then find the one camera correction
(a homography) that moves the outlines onto those edges. Repeat with a shrinking search range.
Points that disagree with the rest, such as those of a missing part, lose their say.
"""
from dataclasses import dataclass

import cv2
import numpy as np

START_RANGE = 80                                         # pixels at working size the CAD view may be off
SEARCH_RANGES = (28, 28, 22, 18, 14, 10, 8, 6, 5, 4, 4)  # how far each refining round looks for edges
RELIABLE_QUALITY = 0.6                                   # right photo and CAD pairs score 0.78 or more, wrong ones 0.45 or less


@dataclass
class Alignment:
    matrix: np.ndarray   # 3x3 homography, CAD pixel -> photo pixel
    quality: float       # share of the object's border that lies on a matching photo edge

    @property
    def reliable(self):
        return self.quality >= RELIABLE_QUALITY


class EdgeMap:
    """Colour gradients of a photo, read at sub-pixel positions."""

    def __init__(self, image, sigma=1.5, inside=None):
        smooth = cv2.GaussianBlur(image, (0, 0), sigma).astype(np.float32) / 255
        lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
        self.gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, scale=1 / 8)
        self.gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, scale=1 / 8)
        self.strength = np.sqrt((self.gx ** 2 + self.gy ** 2).sum(-1))
        surface = self.strength if inside is None else self.strength[inside]
        self.noise = max(0.3, 2.5 * float(np.median(surface)))  # weaker edges than this are just surface texture

    def across(self, points, normals):
        """Edge strength measured across the outline, and how well the edge direction agrees (0 to 1)."""
        shape = points.shape[:-1]
        x, y = (points[..., i].reshape(-1, 1).astype(np.float32) for i in (0, 1))
        gx = _read(self.gx, x, y).reshape(*shape, 3)
        gy = _read(self.gy, x, y).reshape(*shape, 3)
        across = np.sqrt(((gx * normals[..., :1] + gy * normals[..., 1:]) ** 2).sum(-1))
        return across, across / (np.sqrt((gx ** 2 + gy ** 2).sum(-1)) + 1e-6)

    def support(self, points, normals, noise=None):
        """0 to 1 per point: is there a clear edge here that runs along the outline?"""
        noise = self.noise if noise is None else noise
        across, agreement = self.across(points, normals)
        strong = np.clip((across - noise) / (2 * noise), 0, 1)
        parallel = np.clip((agreement - 0.6) / 0.3, 0, 1)  # full marks within 26 degrees, none beyond 53
        return strong * parallel


def _read(channel, x, y):
    # OpenCV limits each side of a lookup table to 32767, so long lists are read in slices.
    parts = [cv2.remap(channel, x[i:i + 32000], y[i:i + 32000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
             for i in range(0, len(x), 32000)]
    return np.concatenate(parts)


def outline_points(mask, step=2):
    """Points along the border of a region, with unit normals pointing outwards."""
    mask = mask.astype(np.uint8)
    height, width = mask.shape
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    points = [c[::step, 0] for c in cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]]
    points = np.concatenate(points) if points else np.zeros((0, 2), int)
    x, y = points.T
    normals = -np.stack([gx[y, x], gy[y, x]], 1).astype(float)
    length = np.linalg.norm(normals, axis=1)
    inside = (length > 1e-4) & (x > 3) & (y > 3) & (x < width - 4) & (y < height - 4)
    return points[inside].astype(float), normals[inside] / length[inside, None]


def move_points(matrix, points):
    moved = np.c_[points, np.ones(len(points))] @ matrix.T
    return moved[:, :2] / moved[:, 2:]


def _move_normals(matrix, points, normals):
    tips = move_points(matrix, points + normals) - move_points(matrix, points)
    return tips / np.linalg.norm(tips, axis=1, keepdims=True)


def align(labels, photo):
    """Find the homography that moves the CAD view onto the photo."""
    edge_map = EdgeMap(photo, sigma=1.2)
    outlines = [outline_points(labels == part) for part in np.unique(labels) if part]
    points, normals = (np.concatenate(column) for column in zip(*outlines))
    matrix = _refine(_coarse_start(labels, photo), points, normals, edge_map)

    border, border_normals = outline_points(labels > 0)
    moved = move_points(matrix, border)
    inside = cv2.warpPerspective((labels > 0).astype(np.uint8), matrix, labels.shape[::-1]) > 0
    checked = EdgeMap(photo, inside=inside if inside.any() else None)
    quality = checked.support(moved, _move_normals(matrix, border, border_normals)).mean()
    return Alignment(matrix, float(quality))


def _coarse_start(labels, photo):
    """Try a grid of shifts, sizes and rotations on a blurred edge map, so the fine search starts close."""
    blurred = EdgeMap(photo, sigma=5)
    points, normals = outline_points(labels > 0, step=12)
    centre = points.mean(0)
    steps = np.arange(-START_RANGE, START_RANGE + 1, 8)
    shifts = np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 2)
    best_score, best = -1, np.eye(3)
    for scale in (0.95, 1.0, 1.05):
        for angle in np.radians((-2.5, 0, 2.5)):
            turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            moved = (points - centre) @ turn.T * scale + centre
            turned = normals @ turn.T
            across, _ = blurred.across(moved[None] + shifts[:, None], np.broadcast_to(turned, (len(shifts), *turned.shape)))
            # Prefer the supplied position unless another one is clearly better.
            unchanged = (1 - 0.1 * np.hypot(*shifts.T) / START_RANGE) * (1 - 0.05 * (scale != 1) - 0.05 * (angle != 0))
            score = across.mean(1) * unchanged
            k = score.argmax()
            if score[k] > best_score:
                best_score, best = score[k], np.eye(3)
                best[:2, :2] = turn * scale
                best[:2, 2] = centre - turn * scale @ centre + shifts[k]
    return best


def _refine(matrix, points, normals, edge_map):
    centre, size = points.mean(0), np.abs(points - points.mean(0)).max()
    to_unit = np.array([[1 / size, 0, -centre[0] / size], [0, 1 / size, -centre[1] / size], [0, 0, 1]])
    for reach in SEARCH_RANGES:
        now = move_points(matrix, points)
        direction = _move_normals(matrix, points, normals)
        offsets = np.arange(-reach, reach + 0.5, 0.5)
        across, _ = edge_map.across(now[:, None] + offsets[None, :, None] * direction[:, None],
                                    np.broadcast_to(direction[:, None], (len(now), len(offsets), 2)))
        across = across * np.exp(-offsets ** 2 / (2 * (0.6 * reach) ** 2))  # nearer edges are more likely the right ones
        strongest = across.argmax(1)
        strength = across[np.arange(len(across)), strongest]
        weights = strength / (strength + np.median(strength) + 1e-6)  # faint edges say less
        update = _solve(now, direction, offsets[strongest], weights, centre, size)
        matrix = np.linalg.inv(to_unit) @ update @ to_unit @ matrix
        matrix /= matrix[2, 2]
    return matrix


def _solve(points, normals, offsets, weights, centre, size):
    """Least-squares homography step that moves each point by its offset along its normal, ignoring outliers."""
    (x, y), (nx, ny) = ((points - centre) / size).T, normals.T
    rows = np.stack([nx, ny, nx * x, nx * y, ny * x, ny * y, nx * x * x + ny * x * y, nx * x * y + ny * y * y], 1)
    target = offsets / size
    # Shifts are free. Size, rotation and above all the two perspective terms only change if many points agree.
    steady = np.diag([1e-6] * 2 + [1e-3] * 4 + [1.0] * 2)
    step = np.zeros(8)
    for _ in range(12):
        error = target - rows @ step
        spread = max(1.4826 * np.median(np.abs(error)), 0.5 / size)
        trust = weights * (1 - np.clip(np.abs(error) / (3 * spread), 0, 1) ** 2) ** 2
        weighted = rows * trust[:, None]
        step = np.linalg.solve(weighted.T @ rows + steady * trust.sum(), weighted.T @ target)
    a = step
    return np.array([[1 + a[2], a[3], a[0]], [a[4], 1 + a[5], a[1]], [-a[6], -a[7], 1]])
