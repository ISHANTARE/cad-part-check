"""Trial for Problem 2: part 27 is not at its CAD position. Is it missing, or just in the wrong place?

    python docs/problem2_trial.py

Slides the outline check and the CAD match from Problem 1 along the left wall of the box in BG_00 and draws
docs/problem2_trial.png: the photo with both positions, and the score at every position beside it.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from partcheck.align import EdgeMap, move_points, outline_points  # noqa: E402
from partcheck.data import find_cases, load_photo, read_rgb  # noqa: E402
from partcheck.decide import Evidence, score_parts  # noqa: E402
from partcheck.draw import COLOUR, INK, LINE, SOFT, _font, _outline  # noqa: E402
from partcheck.features import look, unit  # noqa: E402
from partcheck.outline import fit_parts  # noqa: E402
from partcheck.pipeline import Inspector, _shapes  # noqa: E402

BOX, PART = 2, 27
STEP = 4   # working pixels between two tries


def search_along_wall(inspector, photo):
    """Score the part at every position along the box edge. Returns (distance, score, outline as found) per try,
    and the outline at the CAD position."""
    found = inspector.measure(photo)
    part = found.labels == PART
    centre = np.argwhere(part)[:, ::-1].mean(0)
    silhouette = outline_points(~np.isin(found.labels, (0, PART)), step=1)[0]  # outer border of everything else
    wall = silhouette[(silhouette[:, 0] < centre[0] + 120) & (np.abs(silhouette[:, 1] - centre[1] - 170) < 170)]
    slope = np.polyfit(wall[:, 1], wall[:, 0], 1)[0]  # how far the wall moves sideways per pixel downwards

    surface = cv2.erode((found.labels > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    edges = EdgeMap(photo, inside=surface)
    without = np.where(part, 0, found.labels).astype(np.uint8)
    expected = inspector.cad_look[inspector.model.visible.index(PART)]
    tries = []
    for down in range(0, 330, STEP):
        offset = np.array([slope * down, down])
        matrix = np.array([[1, 0, offset[0]], [0, 1, offset[1]]])
        moved = cv2.warpAffine(part.astype(np.uint8), matrix, part.shape[::-1], flags=cv2.INTER_NEAREST)
        labels = np.where((moved > 0) & (without == 0), PART, without).astype(np.uint8)
        fit = fit_parts(labels, [BOX, PART], edges)[PART]

        def place(_, points, fit=fit, offset=offset):
            return fit.place(move_points(found.alignment.matrix, points) + offset, turn=False)

        inside, around = look(photo, {PART: inspector.plan[PART]}, inspector.dino, place)
        seen = unit(inside - around)[0]
        alone = Evidence([PART], np.array([fit.score]), np.array([seen @ expected]), np.ones((1, 1)), np.zeros((1, 1), bool))
        score = float(score_parts(alone, inspector.weights)[0][0])
        tries.append((down, score, fit.place(_shapes(labels == PART)[0])))
    return tries, _shapes(part)[0]


def draw(inspector, photo_path, tries, cad_outline):
    """Photo on the left, score on the right, both with the same vertical scale."""
    zoom, (x0, y0, x1, y1) = 2.0, (448, 345, 748, 715)
    scale = inspector.model.scale
    crop = read_rgb(photo_path)[round(y0 * scale):round(y1 * scale), round(x0 * scale):round(x1 * scale)]
    size = (round((x1 - x0) * zoom), round((y1 - y0) * zoom))
    picture = Image.fromarray(crop).resize(size, Image.LANCZOS).convert("RGBA")
    first, best = (0, tries[0][1], cad_outline), max(tries, key=lambda t: t[1])
    layer = Image.new("RGBA", (size[0] * 3, size[1] * 3), (0, 0, 0, 0))
    for outline, status in ((first[2], "absent"), (best[2], "present")):
        _outline(ImageDraw.Draw(layer), (outline - [x0, y0]) * zoom * 3, status, True, 3)
    picture = Image.alpha_composite(picture, layer.resize(size, Image.LANCZOS))

    top, left, plot_left, plot_width = 60, 24, 24 + size[0] + 60, 360
    sheet = Image.new("RGB", (plot_left + plot_width + 40, top + size[1] + 76), "white")
    sheet.paste(picture.convert("RGB"), (left, top))
    pen = ImageDraw.Draw(sheet)
    pen.text((left, 16), "Left wall of the box in BG_00", font=_font(24, True), fill=INK)
    pen.text((plot_left, 16), "Score of part 27 at each height", font=_font(24, True), fill=INK)

    for value in (0, 0.5, 1):
        x = plot_left + value * plot_width
        pen.line((x, top, x, top + size[1]), fill=LINE, width=2)
        pen.text((x, top + size[1] + 8), f"{value:g}", font=_font(21), fill=SOFT, anchor="ma")
    pen.text((plot_left + plot_width / 2, top + size[1] + 38), "0.5 and above = present", font=_font(21), fill=SOFT, anchor="ma")
    heights = [top + (first[2][:, 1].mean() + t[0] - y0) * zoom for t in tries]
    pen.line([(plot_left + t[1] * plot_width, h) for t, h in zip(tries, heights)], fill="#1f5fbf", width=4, joint="curve")

    distance = np.linalg.norm(best[2].mean(0) - first[2].mean(0)) * scale
    for (_, score, outline), text, colour in ((first, "CAD position", COLOUR["absent"]), (best, "Found here", COLOUR["present"])):
        x = left + (outline[:, 0].max() - x0) * zoom + 16
        y = top + (outline[:, 1].mean() - y0) * zoom
        label = f"{text}: score {score:.2f}"
        width = pen.textlength(label, font=_font(22, True))
        pen.rounded_rectangle((x, y - 19, x + width + 24, y + 19), 8, fill=colour, outline="white", width=2)
        pen.text((x + 12, y), label, font=_font(22, True), fill="white", anchor="lm")
    start, end = (top + (outline[:, 1].mean() - y0) * zoom for outline in (first[2], best[2]))
    start, end, x = start + 30, end - 8, left + 520
    pen.line((x, start, x, end), fill="white", width=8)
    pen.line((x, start, x, end), fill=INK, width=3)
    pen.polygon([(x - 9, end - 14), (x + 9, end - 14), (x, end + 2)], fill=INK)
    label = f"{distance:.0f} px in the original photo"
    width, middle = pen.textlength(label, font=_font(22)), (start + end) / 2 + 60
    pen.rounded_rectangle((x - width - 36, middle - 19, x - 16, middle + 19), 8, fill="white")
    pen.text((x - 26, middle), label, font=_font(22), fill=INK, anchor="rm")
    return sheet, distance, best[1]


if __name__ == "__main__":
    case = next(c for c in find_cases(ROOT / "AI_sample_CAD") if c.name == "AI_sample_CAD")
    inspector = Inspector(case)
    photo_path = next(p for p in case.photos if p.stem == "BG_00")
    tries, cad_outline = search_along_wall(inspector, load_photo(photo_path, inspector.model))
    sheet, distance, score = draw(inspector, photo_path, tries, cad_outline)
    sheet.save(Path(__file__).with_name("problem2_trial.png"))
    print(f"CAD position: score {tries[0][1]:.2f}. Best match {distance:.0f} px away: score {score:.2f}.")
