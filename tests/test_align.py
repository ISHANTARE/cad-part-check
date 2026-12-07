import cv2
import numpy as np
import pytest

from partcheck.align import align, move_points
from partcheck.data import find_cases, load_model, load_photo


def scene(with_bolt=True, seed=0):
    """A grey box with a slightly lighter bolt on a cluttered background, plus its exact label map."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((900, 1200), np.uint8)
    cv2.fillConvexPoly(labels, np.array([[300, 180], [880, 200], [840, 700], [340, 680]]), 1)
    cv2.circle(labels, (460, 330), 40, 2, -1)
    clutter = cv2.resize(rng.uniform(90, 230, (45, 60, 3)), (1200, 900), interpolation=cv2.INTER_CUBIC)
    photo = np.where(labels[..., None] > 0, (95, 100, 105), clutter)
    if with_bolt:
        photo = np.where(labels[..., None] == 2, (135, 135, 130), photo)
    photo = cv2.GaussianBlur(np.clip(photo, 0, 255), (0, 0), 1.0) + rng.normal(0, 2, photo.shape)
    return labels, np.clip(photo, 0, 255).astype(np.uint8)


def disturbed(labels, angle=0.0, scale=1.0, shift=(0, 0)):
    """The same labels seen from a slightly wrong camera position."""
    height, width = labels.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[:, 2] += shift
    moved = cv2.warpAffine(labels, matrix, (width, height), flags=cv2.INTER_NEAREST)
    return moved, np.vstack([matrix, [0, 0, 1]])


CORNERS = np.array([[300, 180], [880, 200], [840, 700], [340, 680], [460, 330]], float)


@pytest.mark.parametrize("with_bolt", [True, False])
@pytest.mark.parametrize("change", [
    dict(shift=(12, -9)),
    dict(angle=1.5, scale=1.02, shift=(-8, 10)),
    dict(angle=-2, scale=0.96, shift=(35, -30)),
])
def test_known_camera_error_is_undone_even_if_a_part_is_missing(with_bolt, change):
    labels, photo = scene(with_bolt)
    wrong, matrix = disturbed(labels, **change)

    result = align(wrong, photo)

    landed = move_points(result.matrix, move_points(matrix, CORNERS))
    assert np.linalg.norm(landed - CORNERS, axis=1).max() < 2.0
    assert result.reliable


def test_supplied_photos_align_and_mixed_up_photos_are_flagged(data_dir):
    first, second = find_cases(data_dir)
    cad1, cad2 = load_model(first), load_model(second)
    for case, model in ((first, cad1), (second, cad2)):
        for path in case.photos:
            assert align(model.labels, load_photo(path, model)).reliable, path
    assert not align(cad1.labels, load_photo(second.photos[0], cad1)).reliable
    assert not align(cad2.labels, load_photo(first.photos[0], cad2)).reliable
