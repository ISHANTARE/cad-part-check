"""End to end on the photos that came with the assignment. Needs the DINOv2 weights (downloaded on first use)."""
import csv
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT
from partcheck.data import find_cases, load_photo
from partcheck.draw import overview_image, result_image
from partcheck.features import Dino
from partcheck.pipeline import Inspector

# Parts that are visible in the CAD view but missing in the photo, read from the photos by eye.
EXPECTED = {
    ("AI_sample_CAD", "BG_00"): {27},
    ("AI_sample_CAD", "BG_00_TestImage"): {10, 24, 27},
    ("AI_sample_CAD", "BG_00_TestImage2"): {27},
    ("AI_sample_CAD", "BG_00_TestImage3"): {25, 27},
    ("TestCase2", "BG_00"): {30, 31},
}
VISIBLE = {"AI_sample_CAD": 14, "TestCase2": 8}


@pytest.fixture(scope="session")
def inspectors(data_dir):
    dino = Dino()
    return {case.name: Inspector(case, dino) for case in find_cases(data_dir)}


@pytest.mark.parametrize("case, photo", EXPECTED)
def test_missing_parts_are_found(inspectors, case, photo):
    inspector = inspectors[case]
    path = next(p for p in inspector.case.photos if p.stem == photo)
    report = inspector.inspect(path)
    assert {p.id for p in report.parts if p.status == "absent"} == EXPECTED[case, photo]
    assert sum(p.status != "not visible" for p in report.parts) == VISIBLE[case]
    assert len(report.parts) == 32
    assert report.reliable and not report.warning


def test_parts_of_the_same_kind_are_recognised_without_names(inspectors):
    def groups(inspector):
        ids = inspector.model.visible
        return {frozenset([ids[i], *(ids[j] for j in row.nonzero()[0])]) for i, row in enumerate(inspector.twins) if row.any()}

    washers, bolts = {6, 7, 8, 9, 10}, {22, 23, 24, 25, 26}
    assert groups(inspectors["AI_sample_CAD"]) == {frozenset(washers), frozenset(bolts)}
    assert groups(inspectors["TestCase2"]) == {frozenset({15, 19}), frozenset({28, 29, 30, 31})}


def test_real_bolt_heads_are_fitted_on_their_outer_edge(inspectors):
    """The heads in TestCase2 are about 13% larger than in the CAD. An inner circle on them must not be taken for the outline."""
    inspector = inspectors["TestCase2"]
    fits = inspector.measure(load_photo(inspector.case.photos[0], inspector.model)).fits
    for bolt in (28, 29):
        assert 1.08 < fits[bolt].scale < 1.2
        assert np.hypot(*fits[bolt].shift) < 6


def test_a_photo_of_something_else_gives_a_warning(inspectors):
    wrong = inspectors["TestCase2"].case.photos[0]
    report = inspectors["AI_sample_CAD"].inspect(wrong)
    assert not report.reliable
    assert "belongs to this CAD view" in report.warning
    assert result_image(report).width > 2000
    assert overview_image([report]).width > 2000


def test_command_line_saves_images_and_table(data_dir, tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "check_parts.py"), str(data_dir / "TestCase2"), "--out", str(tmp_path)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr
    assert "BG_00: 6 present, 2 absent, 24 not visible" in done.stdout
    assert {p.name for p in tmp_path.iterdir()} == {"BG_00_result.png", "overview.png", "results.csv"}
    with open(tmp_path / "results.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 32
    assert {r["part_name"] for r in rows if r["status"] == "absent"} == {"Bolts_M8_1", "Bolts_M8_2"}
