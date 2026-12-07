"""The steps between the checks, with a stand-in for DINOv2 so nothing has to be downloaded."""
import json
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

import check_parts
from partcheck.data import find_cases
from partcheck.decide import Weights
from partcheck.pipeline import Inspector

BOX, BOLT, LOW_BOLT = 1, 2, 3
COLOURS = np.array([(205, 190, 160), (95, 100, 105), (160, 158, 150), (160, 158, 150)], np.uint8)


def fake_dino(crops):
    """Always sees the same thing, so every part matches the CAD image."""
    pattern = np.random.default_rng(0).normal(size=(16, 16, 384))
    return np.repeat(pattern[None], len(crops), 0)


def write_case(folder, shift=0, name="bracket", photo_size=None):
    """A box with two bolts. `shift` moves the whole scene down in the photo."""
    labels = np.zeros((900, 1200), np.uint8)
    cv2.fillConvexPoly(labels, np.array([[300, 180], [880, 200], [860, 890], [320, 890]]), BOX)
    cv2.circle(labels, (460, 330), 40, BOLT, -1)
    cv2.circle(labels, (700, 868), 16, LOW_BOLT, -1)
    photo = cv2.GaussianBlur(COLOURS[labels], (0, 0), 1)
    photo = cv2.warpAffine(photo, np.float32([[1, 0, 0], [0, 1, shift]]), (1200, 900), borderValue=COLOURS[0].tolist())
    Image.fromarray(labels).save(folder / f"{name}_Mask.png")
    Image.fromarray(COLOURS[labels]).save(folder / f"{name}_CAD.png")
    Image.fromarray(photo).resize(photo_size or (1200, 900)).save(folder / f"{name}_Real.png")
    names = {"box": BOX, "bolt": BOLT, "low bolt": LOW_BOLT, "hidden nut": 4}
    (folder / f"{name}_PartNamesToPixelMap.json").write_text(json.dumps(names))


def inspect(folder):
    (case,) = find_cases(folder)
    report = Inspector(case, fake_dino, Weights(-8, 7, 12, 0, 0)).inspect(case.photos[0])
    return {p.name: p.status for p in report.parts}, report


def test_visible_and_hidden_parts(tmp_path):
    write_case(tmp_path)
    status, report = inspect(tmp_path)
    assert status == {"box": "present", "bolt": "present", "low bolt": "present", "hidden nut": "not visible"}
    assert report.reliable


def test_a_part_outside_the_photo_cannot_be_judged(tmp_path):
    write_case(tmp_path, shift=40)  # only the top of the low bolt is still in the photo
    status, report = inspect(tmp_path)
    assert status["bolt"] == "present"
    assert status["low bolt"] == "not visible"


def test_one_bad_photo_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    write_case(data)
    write_case(data, name="other", photo_size=(900, 900))  # not the shape of its CAD image
    monkeypatch.setattr(check_parts, "Dino", lambda: fake_dino)
    monkeypatch.setattr(sys, "argv", ["check_parts.py", str(data), "--out", str(out)])
    check_parts.main()
    printed = capsys.readouterr().out
    assert "bracket_Real" in printed and "other_Real.png" in printed and "shape" in printed
    assert {p.name for p in out.iterdir()} == {"bracket_Real_result.png", "overview.png", "results.csv"}


@pytest.mark.parametrize("arguments, message", [(["nowhere"], "no folder"), (["."], "No CAD view")])
def test_wrong_folder_is_explained(tmp_path, monkeypatch, arguments, message):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_parts.py", *arguments])
    with pytest.raises(SystemExit, match=message):
        check_parts.main()
