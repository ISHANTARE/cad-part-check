import json

import cv2
import numpy as np
import pytest
from PIL import Image

from partcheck.data import clean_mask, denoise, find_cases, load_model, load_photo


def drawn_and_ideal_mask():
    """The same scene twice: anti-aliased like the supplied masks, and perfectly sharp."""
    big = np.zeros((1200, 1600), np.uint8)
    cv2.fillConvexPoly(big, np.array([[203, 160], [1391, 213], [1300, 1101], [260, 1047]]), 2)
    cv2.circle(big, (820, 640), 161, 24, -1)
    blended = cv2.resize(big.astype(np.float32), (400, 300), interpolation=cv2.INTER_AREA)
    sharp = cv2.resize(big, (400, 300), interpolation=cv2.INTER_NEAREST)
    return np.round(blended).astype(np.uint8), sharp


def test_clean_mask_removes_parts_that_only_exist_as_blended_edges():
    blended, sharp = drawn_and_ideal_mask()
    assert len(np.unique(blended)) > 3  # the problem: ghost IDs such as 1 and 13

    cleaned = clean_mask(blended)

    assert set(np.unique(cleaned)) == {0, 2, 24}
    assert (cleaned == sharp).mean() > 0.99


def test_every_id_up_to_255_can_be_used():
    ids = np.zeros((100, 100), np.uint8)
    ids[20:80, 20:80] = 255
    ids[40:60, 40:60] = 254
    assert np.array_equal(clean_mask(ids), ids)


def test_supplied_layout_gives_two_cases(data_dir):
    cases = find_cases(data_dir)
    assert [c.name for c in cases] == ["AI_sample_CAD", "TestCase2"]
    assert [p.stem for p in cases[0].photos] == [
        "BG_00", "BG_00_TestImage", "BG_00_TestImage2", "BG_00_TestImage3"]
    assert [p.stem for p in cases[1].photos] == ["BG_00"]


def test_only_parts_with_real_pixels_count_as_visible(data_dir):
    first, second = (load_model(c) for c in find_cases(data_dir))
    assert len(first.parts) == 32 and len(second.parts) == 32
    assert first.visible == [2, 6, 7, 8, 9, 10, 16, 22, 23, 24, 25, 26, 27, 32]
    assert second.visible == [2, 15, 19, 28, 29, 30, 31, 32]  # its JSON key is not the mask's file name


def make_case(folder, names, real="gear_Real.jpeg", photo_size=(800, 600)):
    mask = np.zeros((600, 800), np.uint8)
    mask[150:450, 200:600] = 5
    Image.fromarray(mask).save(folder / "gear_Mask.png")
    Image.fromarray(np.repeat(mask[..., None] * 20, 3, 2)).save(folder / "gear_CAD.png")
    Image.new("RGB", photo_size, (120, 130, 140)).save(folder / real)
    (folder / "gear_PartNamesToPixelMap.json").write_text(json.dumps(names))


@pytest.mark.parametrize("names", [
    {"gear": 5, "shaft": 6},
    {"5": "gear", "6": "shaft"},
    [{"Name": "gear", "StencilValue": 5}, {"Name": "shaft", "StencilValue": 6}],
    {"some_other_name.png": [{"Name": "gear", "StencilValue": 5}, {"Name": "shaft", "StencilValue": 6}]},
])
def test_file_names_from_the_brief_also_work(tmp_path, names):
    make_case(tmp_path, names)
    (case,) = find_cases(tmp_path)
    model = load_model(case)
    assert case.name == "gear"
    assert model.parts == {5: "gear", 6: "shaft"}
    assert model.visible == [5]


def test_names_that_do_not_match_the_mask_are_reported(tmp_path):
    make_case(tmp_path, {"gear": 77})
    (case,) = find_cases(tmp_path)
    with pytest.raises(ValueError, match="IDs"):
        load_model(case)


def test_missing_mask_is_reported_by_name(tmp_path):
    make_case(tmp_path, {"gear": 5})
    (tmp_path / "gear_Mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="gear_Mask"):
        find_cases(tmp_path)


def test_photo_of_another_resolution_is_resized(tmp_path):
    make_case(tmp_path, {"gear": 5}, photo_size=(1200, 900))
    (case,) = find_cases(tmp_path)
    model = load_model(case)
    assert load_photo(case.photos[0], model).shape == model.cad.shape


def test_photo_of_another_shape_is_refused(tmp_path):
    make_case(tmp_path, {"gear": 5}, photo_size=(600, 600))
    (case,) = find_cases(tmp_path)
    with pytest.raises(ValueError, match="shape"):
        load_photo(case.photos[0], load_model(case))


def test_phone_rotation_tag_is_applied(tmp_path):
    make_case(tmp_path, {"gear": 5})
    (case,) = find_cases(tmp_path)
    upright = Image.new("RGB", (800, 600), (200, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # stored sideways, rotate to view
    upright.rotate(90, expand=True).save(case.photos[0], exif=exif)
    model = load_model(case)
    assert load_photo(case.photos[0], model).shape == model.cad.shape


def test_transparent_specks_are_filled_from_their_surroundings(tmp_path):
    make_case(tmp_path, {"gear": 5}, real="gear_Real.png")
    (case,) = find_cases(tmp_path)
    rgba = np.full((600, 800, 4), (120, 130, 140, 255), np.uint8)
    rgba[300:304, 400:404] = 0  # black and transparent, as in BG_00_TestImage2.png
    Image.fromarray(rgba).save(case.photos[0])
    photo = load_photo(case.photos[0], load_model(case))
    assert photo.min() > 100


def test_noise_is_removed_but_a_clean_photo_is_left_alone():
    clean = np.full((300, 400, 3), 110, np.uint8)
    clean[100:200, 120:260] = 160
    everywhere = np.ones((300, 400), bool)
    assert denoise(clean, everywhere) is clean

    noisy = np.clip(clean + np.random.default_rng(0).normal(0, 9, clean.shape), 0, 255).astype(np.uint8)

    def error(image):
        return np.abs(image.astype(float) - clean).mean()

    assert error(denoise(noisy, everywhere)) < 0.4 * error(noisy)
