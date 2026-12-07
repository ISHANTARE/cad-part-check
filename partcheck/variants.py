"""Make realistic variants of a photo whose answer we know: parts removed, turned, relit, degraded.

Used only to fit and test the scoring (see stress_test.py), never when checking a photo.
"""
import cv2
import numpy as np

from .outline import own_outline

REMOVALS = ("paint", "hole", "scribble")


def stacks(labels, visible, small, absent):
    """Every part that could go missing, together with whatever is mounted on it.

    Returns a list of (part IDs to remove, topmost part or None). The box itself always stays.
    """
    base = max(visible, key=lambda part: (labels == part).sum())
    across = {part: own_outline(labels, part, 200)[2] for part in small}
    options = []
    for part in visible:
        if part == base or part in absent:
            continue
        on_top = [other for other in small if other != part and (across[other] == part).mean() > 0.5]
        options.append(([part, *on_top], part if not on_top else on_top[0] if len(on_top) == 1 else None))
    return options


def faces_background(labels, part):
    return (own_outline(labels, part, 200)[2] == 0).mean() > 0.15


def region_of(labels, ids, fits, grow):
    """Where these parts really are in the photo: their hull at the fitted position, plus a margin."""
    region = np.zeros(labels.shape, np.uint8)
    corners = [fits[i].place(np.argwhere(labels == i)[:, ::-1].astype(float)) for i in ids]
    cv2.fillConvexPoly(region, cv2.convexHull(np.round(np.concatenate(corners)).astype(np.int32)), 1)
    return cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))


def paint_over(photo, region, rng):
    """Replace a region with the surface around it.

    The colours at its border are spread inwards (repeated averaging, coarse to fine), so there is no
    seam that would give away the outline of the missing part.
    """
    ys, xs = np.nonzero(region)
    window = np.s_[max(0, ys.min() - 8):ys.max() + 9, max(0, xs.min() - 8):xs.max() + 9]
    known_colour, hidden = photo[window].astype(np.float32), region[window] > 0
    height, width = hidden.shape
    guess = np.broadcast_to(known_colour[~hidden].mean(0), known_colour.shape).astype(np.float32)
    for shrink, rounds in ((8, 300), (4, 150), (2, 80), (1, 40)):
        size = (max(4, width // shrink), max(4, height // shrink))
        covered = cv2.resize(hidden.astype(np.float32), size, interpolation=cv2.INTER_AREA)[..., None] > 0
        fixed = cv2.resize(known_colour * ~hidden[..., None], size, interpolation=cv2.INTER_AREA)
        share = cv2.resize((~hidden).astype(np.float32), size, interpolation=cv2.INTER_AREA)[..., None]
        fixed = fixed / np.maximum(share, 1e-3)
        level = np.where(covered, cv2.resize(guess, size), fixed)
        for _ in range(rounds):
            level = np.where(covered, cv2.blur(level, (3, 3)), fixed)
        guess = cv2.resize(level.astype(np.float32), (width, height))
    filled = photo.astype(float)
    filled[window] = np.where(hidden[..., None], guess + rng.normal(0, 1.2, guess.shape), known_colour)
    return filled


def show_background(photo, labels, part, region):
    """Replace a part that sticks out past the object with the background next to it."""
    points, normals, across = own_outline(labels, part, 200)
    outwards = normals[across == 0].mean(0)
    outwards /= np.linalg.norm(outwards)
    ys, xs = np.nonzero(region)
    reach = np.ptp(np.stack([xs, ys], 1) @ outwards) + 4
    matrix = np.array([[1, 0, -outwards[0] * reach], [0, 1, -outwards[1] * reach]])
    neighbour = cv2.warpAffine(photo, matrix, photo.shape[1::-1], borderMode=cv2.BORDER_REFLECT).astype(float)
    beside_object = region * np.isin(labels, (0, part)).astype(np.uint8)  # leave the edge of the box alone
    return _blend(photo, neighbour, beside_object, 0.8)


def remove(photo, labels, ids, top, fits, how, rng):
    """Take parts out of the photo. 'hole' leaves the empty bolt hole, 'scribble' a rough paint-over."""
    on_washer = top == ids[0] and (own_outline(labels, top, 200)[2] != _largest(labels)).mean() > 0.5
    whole = region_of(labels, ids, fits, 5 if on_washer else 10)
    if faces_background(labels, ids[0]):
        return np.clip(show_background(photo, labels, ids[0], whole), 0, 255).astype(np.uint8)
    result = paint_over(photo, whole, rng)
    if top is None or how == "paint":
        return np.clip(result, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(region_of(labels, [top], fits, 0))
    centre, size = np.array([xs.mean(), ys.mean()]), np.array([np.ptp(xs), np.ptp(ys)])
    surface = np.median(result[ys, xs], 0)
    if how == "hole":
        axes = np.maximum(2, size / 2 * rng.uniform(0.62, 0.72))
        inside = surface + rng.choice([rng.uniform(-45, -14), rng.uniform(12, 28)])
        layer = result.astype(np.uint8).copy()
        _ellipse(layer, centre, axes + 1.5, surface + 14)                       # worn rim
        _ellipse(layer, centre, axes, surface - 35)                             # shaded wall of the hole
        _ellipse(layer, centre + rng.uniform(-2, 2, 2), axes - 1.5, inside)     # what is seen through it
        result = _blend(result, layer.astype(float), region_of(labels, [top], fits, 2), 0.8)
    if how == "scribble":
        area = region_of(labels, ids if rng.random() < 0.5 else [top], fits, 1)
        strokes = result.astype(np.uint8).copy()
        colours = [surface + rng.uniform(-34, -12, 3), surface + rng.uniform(6, 20)]
        for _ in range(int(rng.integers(18, 30))):
            line = np.round(centre + rng.normal(0, 0.24, (5, 2)) * size).astype(np.int32).reshape(-1, 1, 2)
            colour = np.clip(colours[rng.random() < 0.25], 0, 255).tolist()
            cv2.polylines(strokes, [line], False, colour, int(rng.integers(4, 8)), cv2.LINE_AA)
        result = _blend(result, strokes.astype(float), area, 0.5)
    return np.clip(result, 0, 255).astype(np.uint8)


def can_turn(labels, ids):
    """Only round parts on the surface can turn without looking wrong: washers, bolt heads."""
    ys, xs = np.nonzero(np.isin(labels, ids))
    return len(ids) <= 2 and 0.7 < np.ptp(xs) / np.ptp(ys) < 1.4 and not faces_background(labels, ids[0])


def turn(photo, labels, ids, fits, rng):
    """Cut the parts out, turn and nudge them, and put them back, as in BG_00_TestImage2."""
    region = region_of(labels, ids, fits, 4)
    ys, xs = np.nonzero(region)
    matrix = cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())), float(rng.choice([-1, 1]) * rng.uniform(15, 80)), 1)
    matrix[:, 2] += rng.uniform(-5, 5, 2)
    size = photo.shape[1::-1]
    moved = cv2.warpAffine(photo, matrix, size, flags=cv2.INTER_CUBIC).astype(float)
    surface = paint_over(photo, region_of(labels, ids, fits, 8), rng)
    return np.clip(_blend(surface, moved, cv2.warpAffine(region, matrix, size), 1.2), 0, 255).astype(np.uint8)


def degrade(photo, how, rng):
    """Change the light or the image quality, not the parts."""
    image = photo.astype(np.float32)
    if how == "dark":
        image = 255 * (image / 255) ** 1.5 * 0.8
    elif how == "bright":
        image = 255 * (image / 255) ** 0.7 * 1.1
    elif how == "warm light":
        image = image * np.array([1.12, 1.0, 0.82])
    elif how == "blur":
        image = cv2.GaussianBlur(image, (0, 0), 2)
    elif how == "noise":
        image = image + rng.normal(0, 9, image.shape)
    elif how == "strong JPEG":
        return cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], cv2.IMREAD_COLOR)
    else:
        raise ValueError(how)
    return np.clip(image, 0, 255).astype(np.uint8)


DEGRADATIONS = ("dark", "bright", "warm light", "blur", "noise", "strong JPEG")


NUDGES = ("saved as JPEG 92", "saved as JPEG 75", "5% brighter", "5% darker", "slightly soft", "fine grain", "resized")


def nudge(photo, how, rng):
    """A change so small that no answer should depend on it."""
    image = photo.astype(np.float32)
    if how.startswith("saved as JPEG"):
        quality = int(how.split()[-1])
        return cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
    if how in ("5% brighter", "5% darker"):
        image = image * (1.05 if how == "5% brighter" else 0.95)
    elif how == "slightly soft":
        image = cv2.GaussianBlur(image, (0, 0), 0.7)
    elif how == "fine grain":
        image = image + rng.normal(0, 2, image.shape)
    elif how == "resized":
        small = cv2.resize(image, None, fx=0.9, fy=0.9, interpolation=cv2.INTER_AREA)
        image = cv2.resize(small, photo.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    else:
        raise ValueError(how)
    return np.clip(image, 0, 255).astype(np.uint8)


def misalign(model, rng):
    """The CAD view seen from a slightly wrong camera position: returns (cad image, labels)."""
    height, width = model.labels.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-1.5, 1.5), rng.uniform(0.98, 1.02))
    matrix[:, 2] += rng.uniform(-15, 15, 2)
    return (cv2.warpAffine(model.cad, matrix, (width, height)),
            cv2.warpAffine(model.labels, matrix, (width, height), flags=cv2.INTER_NEAREST))


def _largest(labels):
    return np.bincount(labels[labels > 0]).argmax()


def _blend(below, above, region, softness):
    weight = cv2.GaussianBlur(region.astype(np.float32), (0, 0), softness)[..., None]
    return above * weight + below.astype(float) * (1 - weight)


def _ellipse(image, centre, axes, colour):
    box = (tuple(map(float, centre)), tuple(map(float, 2 * np.asarray(axes))), 0.0)
    cv2.ellipse(image, box, np.clip(np.broadcast_to(colour, 3), 0, 255).tolist(), -1, cv2.LINE_AA)
