"""Check 1: does the part's own outline show up in the photo?

After the whole CAD view is aligned, each part may still sit a few pixels off, because it stands
out from the surface or because it really is misplaced. So each outline may shift, turn and change
size a little, at a small cost, to find the photo edges that fit it best. The result is a score
and a measured position, which Problem 2 builds on.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .align import outline_points

BIG_PART = 0.08       # share of the object's area above which a part is treated as a base part, not a fastener
GROUP_REACH = 12      # how far a group of touching parts may move together (pixels at working size)
PART_REACH = 6        # how far one part may move from its group's position or from its own CAD position
SCALES = np.geomspace(0.85, 1.25, 7)
ANGLES = np.arange(-90, 90, 10.0)
# Effort of reaching each limit, so a part only moves for a good reason. It grows with the square, so small changes
# are almost free. An empty hole also has an edge, but the part must shrink to fit it. Shrinking costs more than
# growing: holes, chamfers and lettering inside a part can imitate a smaller outline, but nothing of it lies outside.
COST_SHIFT, COST_SHRINK, COST_GROW, COST_ANGLE = 0.12, 0.20, 0.05, 0.18


@dataclass
class Fit:
    score: float          # 0 to 1: how well photo edges support the outline, minus the effort it took to fit
    shift: np.ndarray     # x, y in working pixels, relative to the aligned CAD position
    scale: float
    angle: float          # degrees
    centre: np.ndarray
    support: np.ndarray   # 0 to 1 for each outline point

    def place(self, points, turn=True):
        """Move points from the aligned CAD position to where the part was found."""
        rotation = _turn(self.angle if turn else 0)
        return (points - self.centre) @ rotation.T * self.scale + self.centre + self.shift


def fasteners(labels, visible):
    """The small parts: everything that is not a base part such as the box or a cover."""
    area = {part: int((labels == part).sum()) for part in visible}
    return [part for part in visible if area[part] < BIG_PART * sum(area.values())]


def fit_parts(labels, visible, edges):
    """Fit every visible part. `labels` is the mask after alignment, `edges` an EdgeMap of the photo."""
    small = fasteners(labels, visible)
    outlines = {}
    for part in visible:
        points, normals, neighbours = own_outline(labels, part, 100 if part in small else 240)
        noise = np.full(len(points), edges.noise)
        if part in small and (neighbours == 0).any():
            noise[neighbours == 0] = _background_noise(labels, part, edges)
        outlines[part] = (points, normals, noise, neighbours)

    fits = {}
    for group in _touching(labels, small):
        shift = _group_shift([outlines[p] for p in group], edges)
        for part in group:
            fits[part] = _fit_one(*outlines[part], shift, edges)
    for part in visible:
        if part not in small:
            fits[part] = _fit_base(*outlines[part], edges)
    return fits


def own_outline(labels, part, count):
    """Outline points the part itself causes, with normals and the ID of whatever lies across the edge.

    A washer also borders the bolt on top of it, but that edge belongs to the bolt. Edges a part
    causes itself bulge outwards, so only points near the part's convex hull are kept.
    """
    mask = (labels == part).astype(np.uint8)
    points, normals = outline_points(mask, step=1)
    hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32)).astype(np.float32)
    depth = np.array([abs(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) for x, y in points])
    keep = np.flatnonzero(depth <= max(2.0, 0.04 * np.sqrt(mask.sum())))
    keep = keep[np.unique(np.linspace(0, len(keep) - 1, count).astype(int))]
    points, normals = points[keep], normals[keep]
    x, y = np.round(points + 3.5 * normals).astype(int).T
    neighbours = labels[np.clip(y, 0, labels.shape[0] - 1), np.clip(x, 0, labels.shape[1] - 1)]
    return points, normals, neighbours


def _background_noise(labels, part, edges):
    """How strong an edge must be to stand out from the background next to this part, e.g. patterned cloth.

    Capped at 1.5x the normal level. Asking for more also rejects parts that really are there.
    """
    ys, xs = np.nonzero(labels == part)
    reach = int(max(np.ptp(xs), np.ptp(ys)) / 2 + 12)
    window = np.s_[max(0, ys.min() - reach):ys.max() + reach, max(0, xs.min() - reach):xs.max() + reach]
    near_part = cv2.dilate((labels[window] == part).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    background = edges.strength[window][(labels[window] == 0) & ~near_part]
    if len(background) < 60:
        return edges.noise
    return float(np.clip(2.5 * np.median(background), edges.noise, 1.5 * edges.noise))


def _touching(labels, parts):
    """Group parts that touch each other: a washer and its bolt, a nut and its stud."""
    joined = cv2.dilate(np.isin(labels, parts).astype(np.uint8), np.ones((5, 5), np.uint8))
    blobs = cv2.connectedComponents(joined)[1]
    groups = {}
    for part in parts:
        groups.setdefault(int(np.bincount(blobs[labels == part]).argmax()), []).append(part)
    return list(groups.values())


def _turn(angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, -s], [s, c]])


def _grid(reach, step):
    line = np.arange(-reach, reach + 0.01, step)
    return np.stack(np.meshgrid(line, line), -1).reshape(-1, 2)


def _support(points, normals, noise, edges, scale, angle, shifts):
    """Support of every outline point, for each candidate shift: array (shifts, points)."""
    centre, turn = points.mean(0), _turn(angle)
    moved = (points - centre) @ turn.T * scale + centre
    turned = normals @ turn.T
    return edges.support(moved[None] + shifts[:, None], np.broadcast_to(turned, (len(shifts), *turned.shape)), noise)


def _group_shift(outlines, edges):
    """Parts bolted together move together, so a missing bolt is still located by its washer."""
    best = np.zeros(2)
    for shifts in (_grid(GROUP_REACH, 2), None):
        shifts = best + _grid(1, 1) if shifts is None else shifts
        total = sum(_support(p, n, noise, edges, 1, 0, shifts).mean(1) for p, n, noise, _ in outlines) / len(outlines)
        best = shifts[(total - COST_SHIFT * (np.hypot(*shifts.T) / GROUP_REACH) ** 2).argmax()]
    return best


def _fit_one(points, normals, noise, neighbours, group_shift, edges):
    starts = np.stack([np.zeros(2), group_shift])
    start_effort = COST_SHIFT * (np.hypot(*starts.T) / GROUP_REACH) ** 2

    def try_out(scale, angle, shifts):
        support = _support(points, normals, noise, edges, scale, angle, shifts)
        distance = np.linalg.norm(shifts[:, None] - starts, axis=2)
        move = (COST_SHIFT * (distance / PART_REACH) ** 2 + start_effort).min(1)  # from whichever start is cheaper
        limit, cost = (1.25, COST_GROW) if scale > 1 else (0.85, COST_SHRINK)
        resize = cost * (np.log(scale) / np.log(limit)) ** 2
        value = _worst_side(support, neighbours) - move - resize - COST_ANGLE * (angle / 90) ** 2
        k = value.argmax()
        return value[k], scale, angle, shifts[k], support[k]

    def by_value(candidate):
        return candidate[0]

    # A coarse grid first, then a closer look around the most promising few.
    around = np.unique(np.concatenate([np.round(start) + _grid(PART_REACH, 2) for start in starts]), axis=0)
    coarse = [try_out(s, a, around) for s in SCALES for a in ANGLES]
    promising = sorted(coarse, key=by_value, reverse=True)[:6]
    fine = [try_out(s * ds, a + da, shift + _grid(1, 1))
            for _, s, a, shift, _ in promising for ds in (0.97, 1, 1.03) for da in (-5, 0, 5)]
    value, scale, angle, shift, support = max(promising + fine, key=by_value)
    return Fit(max(0.0, float(value)), shift, float(scale), float(angle), points.mean(0), support)


def _fit_base(points, normals, noise, neighbours, edges):
    """Large parts are already placed by the overall alignment, so only a tiny shift is allowed."""
    shifts = _grid(4, 1)
    support = _support(points, normals, noise, edges, 1, 0, shifts)
    value = _worst_side(support, neighbours)
    k = value.argmax()
    return Fit(float(value[k]), shifts[k], 1.0, 0.0, points.mean(0), support[k])


def _worst_side(support, neighbours):
    """Average support over the outline points (last axis), separately for edges facing background and object.

    A bolt head that sticks out past the side of the box borders both. The box edge is there with or
    without the bolt, so it must not make up for a missing edge on the background side.
    """
    facing_background = neighbours == 0
    sides = [support[..., side].mean(-1) for side in (facing_background, ~facing_background) if side.mean() > 0.15]
    return np.min(sides, axis=0)
