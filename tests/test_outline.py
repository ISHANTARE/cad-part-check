import cv2
import numpy as np
import pytest

from partcheck.align import EdgeMap
from partcheck.outline import fit_parts, own_outline

BOX, WASHER, BOLT, SIDE_BOLT = 1, 2, 3, 4
GREY = {0: (190, 180, 160), BOX: (95, 100, 105), WASHER: (120, 122, 126), BOLT: (160, 158, 150), SIDE_BOLT: (150, 150, 145)}


def hexagon(centre, radius, angle=0.0):
    turn = np.radians(np.arange(0, 360, 60) + angle)
    return np.round(np.stack([np.cos(turn), np.sin(turn)], 1) * radius + centre).astype(np.int32)


def draw(bolt=(hexagon, (500, 350), 36, 0.0), washer=True, side_bolt=True, shift=(0, 0)):
    """A box with one washer-and-bolt on its face and one bolt head sticking out past its left side."""
    labels = np.zeros((700, 1000), np.uint8)
    if side_bolt:
        cv2.ellipse(labels, (200, 300), (16, 45), 0, 0, 360, SIDE_BOLT, -1)
    cv2.rectangle(labels, (200, 120), (820, 600), BOX, -1)
    if washer:
        cv2.circle(labels, (500 + shift[0], 350 + shift[1]), 56, WASHER, -1)
    if bolt:
        shape, centre, radius, angle = bolt
        cv2.fillConvexPoly(labels, shape(np.add(centre, shift), radius, angle), BOLT)
    return labels


def photo_of(labels, cloth=0, seed=1):
    rng = np.random.default_rng(seed)
    image = np.array([GREY[i] for i in range(5)], float)[labels]
    pattern = cv2.resize(rng.uniform(-1, 1, (100, 143)), (1000, 700), interpolation=cv2.INTER_CUBIC) * cloth
    image += pattern[..., None] * (labels == 0)[..., None]
    image = cv2.GaussianBlur(image, (0, 0), 1) + rng.normal(0, 1.5, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


CAD = draw()
PARTS = [BOX, WASHER, BOLT, SIDE_BOLT]


def fits(photo):
    return fit_parts(CAD, PARTS, EdgeMap(photo, inside=CAD > 0))


def test_everything_present_scores_high():
    result = fits(photo_of(CAD))
    assert min(result[p].score for p in PARTS) > 0.6  # the washer is only slightly lighter than the box


def test_missing_bolt_is_seen_while_its_washer_still_counts():
    result = fits(photo_of(draw(bolt=None)))
    assert result[BOLT].score < 0.4
    assert result[WASHER].score > 0.6


@pytest.mark.parametrize("cloth", [20, 45, 70])
def test_side_bolt_on_a_patterned_cloth(cloth):
    """The box edge must not vouch for a missing bolt, and the pattern must not hide a bolt that is there."""
    present = np.mean([fits(photo_of(CAD, cloth, seed))[SIDE_BOLT].score for seed in range(3)])
    missing = np.mean([fits(photo_of(draw(side_bolt=False), cloth, seed))[SIDE_BOLT].score for seed in range(3)])
    assert present > 0.5
    assert missing < 0.4


def test_size_rotation_and_position_are_measured():
    result = fits(photo_of(draw(bolt=(hexagon, (500, 350), 41, 12.0), shift=(5, -4))))
    bolt = result[BOLT]
    assert bolt.score > 0.8
    assert bolt.shift == pytest.approx([5, -4], abs=1.5)
    assert bolt.scale == pytest.approx(41 / 36, abs=0.05)
    assert bolt.angle == pytest.approx(12, abs=6)


def test_a_washer_does_not_own_the_edge_of_the_bolt_on_top_of_it():
    _, _, across = own_outline(CAD, WASHER, 200)
    assert set(across) == {BOX}
