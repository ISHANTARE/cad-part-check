"""Draw the result: CAD image and real photo side by side, with every part outlined and listed."""
from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import read_rgb

INK, SOFT, LINE, PAPER = "#191919", "#5f5f5f", "#dedede", "#ffffff"
COLOUR = {"present": "#0aac23", "absent": "#dc3c3d", "not visible": "#8a8a8a"}
MARGIN, GAP, PANEL_WIDTH = 40, 20, 1170
SMOOTH = 3          # outlines are drawn this many times larger and then shrunk, to avoid jagged edges
BIG_OUTLINE = 60000  # working pixels; larger parts get an outline only, so they do not hide what is on them


def result_image(report):
    """One photo: both images on top, the part lists below."""
    by_status = {s: [p for p in report.parts if p.status == s] for s in COLOUR}
    absent, present, hidden = by_status["absent"], by_status["present"], by_status["not visible"]
    window = _window(report)
    panels = [_panel(read_rgb(report.cad_path), report.cad_shapes, report, window, PANEL_WIDTH, brighten=True),
              _panel(read_rgb(report.photo_path), report.photo_shapes, report, window, PANEL_WIDTH)]

    width = 2 * PANEL_WIDTH + 2 * MARGIN + GAP
    warning = 0 if report.reliable else 70
    top = 196 + warning
    list_top = top + panels[0].height + 44
    rows = max(len(absent), len(present), -(-len(hidden) // 2), 1)
    sheet = Image.new("RGB", (width, list_top + 64 + rows * 36 + 62), PAPER)
    pen = ImageDraw.Draw(sheet)

    pen.text((MARGIN, 26), f"{report.title}: {_verdict(report)}", font=_font(46, True), fill=INK)
    pen.text((MARGIN, 90), _explain(len(present), len(absent), len(hidden)), font=_font(27), fill=SOFT)
    if warning:
        pen.rounded_rectangle((MARGIN, 134, width - MARGIN, 188), 10, fill="#fdeaea", outline=COLOUR["absent"], width=2)
        pen.text((MARGIN + 18, 161), report.warning, font=_font(26, True), fill="#8f1d1e", anchor="lm")
    for k, (panel, heading) in enumerate(zip(panels, ("CAD image: what should be there", "Real photo: what is there"))):
        x = MARGIN + k * (PANEL_WIDTH + GAP)
        pen.text((x, top - 50), heading, font=_font(29, True), fill=INK)
        sheet.paste(panel, (x, top))
        pen.rectangle((x, top, x + PANEL_WIDTH - 1, top + panel.height - 1), outline=LINE)

    column = (width - 2 * MARGIN) / 4
    _part_list(pen, absent, "absent", "Absent", MARGIN, list_top, column, rows)
    _part_list(pen, present, "present", "Present", MARGIN + column, list_top, column, rows)
    _part_list(pen, hidden, "not visible", "Not visible from this angle", MARGIN + 2 * column, list_top, column, rows, columns=2)
    note = "Numbers are the part IDs from the JSON. Score: 1 = certainly there, 0 = certainly missing, decided at 0.5."
    if any(p.check_by_eye for p in report.parts):
        note += "  ? = close to the limit, worth a look by eye."
    pen.text((MARGIN, sheet.height - 44), note, font=_font(23), fill=SOFT)
    return sheet


def overview_image(reports, columns=3):
    """All photos on one page: only missing parts are numbered."""
    tile_width, text_height = 780, 96
    tiles = []
    for report in reports:
        missing = [p.id for p in report.parts if p.status == "absent"]
        photo = _panel(read_rgb(report.photo_path), report.photo_shapes, report, _window(report, 4 / 3), tile_width, only=missing)
        tile = Image.new("RGB", (tile_width, text_height + photo.height), PAPER)
        tile.paste(photo, (0, text_height))
        pen = ImageDraw.Draw(tile)
        pen.text((0, 4), report.title, font=_font(31, True), fill=INK)
        numbers = ", ".join(map(str, missing))
        pen.text((0, 50), _verdict(report) + (f" ({numbers})" if missing else ""), font=_font(26), fill=SOFT)
        tiles.append(tile)
    tiles.append(_missing_list(reports, tile_width, max(t.height for t in tiles)))
    rows = -(-len(tiles) // columns)
    row_height = max(t.height for t in tiles) + 36
    sheet = Image.new("RGB", (2 * MARGIN + columns * tile_width + (columns - 1) * GAP, 150 + rows * row_height + 20), PAPER)
    pen = ImageDraw.Draw(sheet)
    pen.text((MARGIN, 24), "CAD part check: all photos", font=_font(46, True), fill=INK)
    x = MARGIN
    for status, text in (("present", "present"), ("absent", "absent (dashed, at the place where it should be)")):
        _icon(pen, x + 13, 112, status)
        pen.text((x + 36, 112), text, font=_font(26), fill=SOFT, anchor="lm")
        x += 66 + pen.textlength(text, font=_font(26))
    for k, tile in enumerate(tiles):
        row, col = divmod(k, columns)
        sheet.paste(tile, (MARGIN + col * (tile_width + GAP), 150 + row * row_height))
    return sheet


def _missing_list(reports, width, height):
    """A tile that names the missing parts of every photo."""
    tile = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(tile)
    pen.text((0, 4), "Missing parts by name", font=_font(31, True), fill=INK)
    lines = []
    for report in reports:
        lines.append((report.title, None))
        missing = [p for p in report.parts if p.status == "absent"]
        lines += [(p.name, p.id) for p in missing] or [("nothing missing", None)]
    y = 66
    for k, (text, number) in enumerate(lines):
        if y > height - 70 and k < len(lines) - 1:
            pen.text((0, y), "The rest is in results.csv", font=_font(24), fill=SOFT)
            break
        if number is None and text != "nothing missing":
            y += 8
            pen.text((0, y), text, font=_font(24, True), fill=INK)
        else:
            if number is not None:
                pen.text((58, y), str(number), font=_font(24, True), fill=COLOUR["absent"], anchor="ra")
            pen.text((70, y), _shorten(pen, text, _font(24), width - 74), font=_font(24), fill=INK)
        y += 32
    return tile


def _verdict(report):
    visible = [p for p in report.parts if p.status != "not visible"]
    missing = sum(p.status == "absent" for p in visible)
    return f"{missing} of {len(visible)} visible parts missing" if missing else f"all {len(visible)} visible parts present"


def _explain(present, absent, hidden):
    text = f"{present} present, {absent} absent."
    if hidden:
        text += f" {hidden} more parts are in the list but hidden from this camera angle, so they cannot be judged."
    return text


def _window(report, shape=None, margin=46):
    """The area around the object, the same in both images: x0, y0, x1, y1 in working pixels."""
    points = np.concatenate([p for shapes in (report.cad_shapes, report.photo_shapes) for v in shapes.values() for p in v])
    height, width = report.working_shape
    (x0, y0), (x1, y1) = points.min(0) - margin - [30, 0], points.max(0) + margin + [30, 0]
    if shape:  # widen or heighten to the wanted width : height
        w, h = max(x1 - x0, (y1 - y0) * shape), max(y1 - y0, (x1 - x0) / shape)
        x0, x1 = (x0 + x1 - w) / 2, (x0 + x1 + w) / 2
        y0, y1 = (y0 + y1 - h) / 2, (y0 + y1 + h) / 2
        x0, x1 = (x0 - min(0, x0) - max(0, x1 - width), x1 - min(0, x0) - max(0, x1 - width))
        y0, y1 = (y0 - min(0, y0) - max(0, y1 - height), y1 - min(0, y0) - max(0, y1 - height))
    return max(0, x0), max(0, y0), min(width, x1), min(height, y1)


def _panel(image, shapes, report, window, width, brighten=False, only=None):
    """Crop, resize and annotate one image. `only` limits the number tags to some parts."""
    x0, y0, x1, y1 = window
    scale, zoom = image.shape[1] / report.working_shape[1], width / (x1 - x0)
    size = (width, round((y1 - y0) * zoom))
    crop = image[round(y0 * scale):round(y1 * scale), round(x0 * scale):round(x1 * scale)]
    if brighten:  # CAD renders tend to be very dark
        crop = np.uint8(255 * (crop / 255.0) ** 0.6)
    picture = Image.fromarray(crop).resize(size, Image.LANCZOS).convert("RGBA")
    layer = Image.new("RGBA", (size[0] * SMOOTH, size[1] * SMOOTH), (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    status = {p.id: p.status for p in report.parts}
    placed = {v: [(_smooth(p) - [x0, y0]) * zoom for p in polygons] for v, polygons in shapes.items()}
    thickness = SMOOTH * (0.35 + 0.65 * width / PANEL_WIDTH)  # thinner lines on smaller pictures
    for part in sorted(placed, key=lambda v: (status[v] == "absent", -_area(shapes[v]))):  # missing parts on top
        for polygon in placed[part]:
            _outline(pen, polygon * SMOOTH, status[part], _area(shapes[part]) < BIG_OUTLINE, thickness)
    picture = Image.alpha_composite(picture, layer.resize(size, Image.LANCZOS))
    tagged = {v: np.concatenate(p) for v, p in placed.items() if only is None or v in only}
    _tags(ImageDraw.Draw(picture), tagged, {v: _area(shapes[v]) >= BIG_OUTLINE for v in tagged}, status, size)
    return picture.convert("RGB")


def _smooth(polygon, window=5):
    """Iron out the pixel steps of a mask outline."""
    if len(polygon) < 4 * window:
        return polygon
    half = window // 2
    wrapped = np.concatenate([polygon[-half:], polygon, polygon[:half]])
    return np.stack([np.convolve(wrapped[:, i], np.ones(window) / window, "valid") for i in (0, 1)], 1)


def _area(polygons):
    return sum(abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))) / 2 for p in polygons)


def _outline(pen, polygon, status, fill, thickness):
    rgb = tuple(int(COLOUR[status][i:i + 2], 16) for i in (1, 3, 5))
    closed = np.concatenate([polygon, polygon[:2]])
    path = [tuple(p) for p in closed]
    if fill:
        pen.polygon(path, fill=(*rgb, 56))
    pen.line(path, fill=(255, 255, 255, 190), width=round(7 * thickness), joint="curve")
    if status == "present":
        pen.line(path, fill=(*rgb, 255), width=round(4 * thickness), joint="curve")
        return
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    dash = 12 * thickness
    for start in np.arange(0, along[-1], 2 * dash):
        stops = np.unique(np.clip(np.r_[start, along[(along > start) & (along < start + dash)], start + dash], 0, along[-1]))
        piece = np.stack([np.interp(stops, along, closed[:, i]) for i in (0, 1)], 1)
        pen.line([tuple(p) for p in piece], fill=(*rgb, 255), width=round(5 * thickness), joint="curve")


def _tags(pen, shapes, big, status, size):
    """Number tags next to the parts, moved around so they cover neither each other nor another part."""
    font, height = _font(25, True), 34
    boxes = {v: (*p.min(0), *p.max(0)) for v, p in shapes.items()}
    taken = []
    for part in sorted(shapes, key=lambda v: (status[v] != "absent", -boxes[v][3])):
        left, top, right, bottom = boxes[part]
        width = pen.textlength(str(part), font=font) + 20
        middle_x, middle_y = (left + right - width) / 2, (top + bottom - height) / 2
        if big[part]:
            options = [(left + 30, middle_y), (left + 30, top + 70), (right - 30 - width, middle_y), (middle_x, bottom - 70)]
        else:
            options = [(right + gap, y) for gap in (6, 20) for y in (top - height / 2, middle_y, bottom - height)]
            options += [(left - width - gap, y) for gap in (6, 20) for y in (top - height / 2, middle_y, bottom - height)]
            options += [(middle_x, top - height - 6), (middle_x, bottom + 6)]

        def cost(index):
            x, y = options[index]
            spot = (x, y, x + width, y + height)
            outside = max(0, 4 - x, 4 - y, spot[2] - size[0] + 4, spot[3] - size[1] + 4)
            return (1000 * outside + 10 * sum(_overlap(spot, t) for t in taken)
                    + sum(_overlap(spot, boxes[v]) for v in shapes if not big[v]) + index)

        x, y = options[min(range(len(options)), key=cost)]
        taken.append((x - 4, y - 4, x + width + 4, y + height + 4))
        pen.rounded_rectangle((x, y, x + width, y + height), 8, fill=COLOUR[status[part]], outline="white", width=2)
        pen.text((x + width / 2, y + height / 2 - 1), str(part), font=font, fill="white", anchor="mm")


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _part_list(pen, parts, status, title, x, y, width, rows, columns=1):
    _icon(pen, x + 13, y + 18, status)
    pen.text((x + 38, y + 17), f"{title} ({len(parts)})", font=_font(29, True), fill=INK, anchor="lm")
    right = x + width * columns - 24
    if status != "not visible" and parts:
        pen.text((right, y + 19), "score", font=_font(22), fill=SOFT, anchor="rm")
    pen.line((x, y + 46, right, y + 46), fill=LINE, width=2)
    ink = SOFT if status == "not visible" else INK
    for index, part in enumerate(parts):
        column, row = divmod(index, rows)
        left, line = x + column * width, y + 74 + row * 36
        pen.text((left + 34, line), str(part.id), font=_font(24, True), fill=ink, anchor="rm")
        space = width - 74 - (68 if part.score is not None else 0)
        pen.text((left + 46, line), _shorten(pen, part.name, _font(24), space), font=_font(24), fill=ink, anchor="lm")
        if part.score is not None:
            pen.text((left + width - 24, line), f"{part.score:.2f}", font=_font(24), fill=SOFT, anchor="rm")
        if part.check_by_eye:
            pen.text((left + width - 18, line), "?", font=_font(26, True), fill=INK, anchor="lm")


def _shorten(pen, text, font, space):
    """Cut the middle out of names that are too long. The end usually holds the part's number."""
    if pen.textlength(text, font=font) <= space:
        return text
    keep = len(text)
    while keep > 4 and pen.textlength(text[:keep // 2] + "…" + text[-(keep // 2):], font=font) > space:
        keep -= 1
    return text[:keep // 2] + "…" + text[-(keep // 2):]


def _icon(pen, x, y, status):
    """Tick, cross or dash, so the status never depends on colour alone."""
    pen.ellipse((x - 13, y - 13, x + 13, y + 13), fill=COLOUR[status])
    if status == "present":
        pen.line([(x - 6, y), (x - 2, y + 5), (x + 7, y - 5)], fill="white", width=4)
    elif status == "absent":
        pen.line([(x - 5, y - 5), (x + 5, y + 5)], fill="white", width=4)
        pen.line([(x - 5, y + 5), (x + 5, y - 5)], fill="white", width=4)
    else:
        pen.line([(x - 6, y), (x + 6, y)], fill="white", width=4)


@cache
def _font(size, bold=False):
    names = ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)
