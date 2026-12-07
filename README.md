# CAD part check

This tool checks whether the parts of a CAD model are present in a real photo and highlights the result on both images.
It is my submission for the VizExperts AI Developer Intern assignment.

- Problem 1, working code: this repository
- Problem 2, architecture: [docs/problem2_architecture.pdf](docs/problem2_architecture.pdf)

![The five supplied photos with the missing parts marked in red](output/overview.png)

## Results on the supplied photos

| Photo | What differs from the CAD | Reported as absent |
|---|---|---|
| `BG_00` | A bolt head on the left wall is not where the CAD has it | 27 |
| `BG_00_TestImage` | Top-right washer and bolt painted out | 10, 24, 27 |
| `BG_00_TestImage2` | Top-right washer and bolt turned and shifted, but there | 27 |
| `BG_00_TestImage3` | Top-left bolt scribbled over, its washer still there | 25, 27 |
| `TestCase2` | The two upper bolts of the side cover are missing | 30, 31 |

The numbers are the `StencilValue` IDs from the JSON. All 64 decisions about visible parts match what I see in the photos.

Most parts in the JSON cannot be seen from the camera's angle: 18 of 32 in the first box and 24 of 32 in `TestCase2`.
They have no area of their own in the mask, so one photo cannot say whether they are there. The tool lists them as "not
visible" and never as absent.

Part 27 is absent in all four photos of the first box, also in `BG_00`. There is a bolt head on that wall, but about
700 px lower than in the CAD. The Problem 2 document uses it as an example.

## How to run it

Python 3.10 or newer. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python check_parts.py AI_sample_CAD
```

On Linux or macOS the second line is `source .venv/bin/activate`. The first run downloads the DINOv2 model (about 90 MB).
After that it works offline. One photo takes about 10 seconds on a laptop without a GPU.

The results are saved in `output/`:

- `<photo>_result.png` shows the CAD image and the photo side by side. Present parts have a green outline, absent parts a
  dashed red one at the place where they should be. Below are the part names and scores.
- `overview.png` shows all photos on one page.
- `results.csv` lists every part of every photo with its status, its score and the values behind it.

To check other photos, put them in a folder with their CAD image, mask and JSON. Two naming styles work:

| | Supplied data | Assignment text |
|---|---|---|
| CAD image | `FG_00.png` | `<name>_CAD.png` |
| Real photos | `BG_00*.png` | `<name>_Real*.jpeg` |
| Mask | `Mask_00*.bmp` | `<name>_Mask.png` |
| Part names | any `.json` in the folder | `<name>_PartNamesToPixelMap.json` |

## How it works

1. **Clean the mask** (`data.py`). The supplied masks are anti-aliased. Where part 2 meets the background (0), the edge pixels
   have the value 1, which is the ID of another part. Reading the mask directly would find parts that are not in the picture,
   for example 4333 pixels of `side_cover`. These edges are only one or two pixels thin, so a 3x3 opening removes them.
2. **Align the CAD to the photo** (`align.py`). The CAD image is 10 to 20 px out of line with the photo. Every point on a CAD
   outline looks for the nearest strong edge in the photo, and the program finds the camera correction (a homography) that
   fits most of them. Points that disagree are ignored, so a missing part does not disturb the result. If less than 60% of
   the outline fits, the tool warns that the photo may not belong to this CAD view.
3. **Check every visible part in three ways.**
   - Outline (`outline.py`): do edges in the photo follow the part's outline? The outline may shift, turn and change size a
     little. The more it has to change, the lower the score. An empty hole has an edge too, but the part must shrink to fit it.
   - CAD match (`features.py`): DINOv2, a pretrained vision model, describes what is inside the outline in the photo and in
     the CAD image. The two descriptions are compared. Each one is taken relative to the part's surroundings, which removes
     most of the difference between a render and a photo.
   - Twin match (`features.py`, `decide.py`): does the part look like the other parts of its kind in the same photo, for
     example like the other four bolts? This comparison is between photo and photo, so it is sharper. A twin counts as much
     as the program believes that the twin itself is there, so a row of empty holes cannot vouch for each other. Which parts
     are the same kind comes from the CAD image. Part names are not used. This check hardly changes the average accuracy, but
     without it two borderline parts changed their result when the photo was only saved again as JPEG or got a little grain.
4. **Decide** (`decide.py`). The three values go into a logistic formula with five fitted numbers. It gives a score from 0 to
   1, and 0.5 or more means present. Scores between 0.3 and 0.7 are marked with a question mark for a look by eye.

There is no training beyond those five numbers.

## How well it works

The five numbers were fitted on 72 photos with known answers: the two unedited photos (`BG_00` and `TestCase2`) and 70
variants of them made by `stress_test.py`. In the variants, parts are painted over, replaced by an empty hole, scribbled
out or turned. Others change the light, blur or compress the photo, add noise, or put the CAD view out of line.

| Test | Correct decisions |
|---|---|
| The three `TestImage` photos, not used for fitting | 42 of 42 |
| All five supplied photos with tiny changes (saved again as JPEG, 5% brighter, slightly soft and so on) | 448 of 448 |
| All 72 photos used for fitting | 786 of 792 (99.2%) |
| Numbers fitted on one box only, tested on the photos of the other box | 98.6% and 99.3% |

The fourth row says most about an assembly the tool has never seen. All six errors in the third row are missing parts that
were called present. No present part was called absent. The `TestImage` photos were not used for fitting, but I looked at
them while I developed the checks, so they are not a blind test.

With new and old versions of the libraries (OpenCV 5.1 and 4.8, PyTorch 2.15 and 2.2) the scores on the supplied photos differ
by at most 0.01. The full report is in [docs/stress_test.md](docs/stress_test.md).

## Limits

- Only two assemblies were available, and the five numbers were fitted on variants of their photos. For an assembly that looks very
  different, add a photo of it to `stress_test.py` and run it with `--fit`.
- The photo must show the whole object from about the same position as the CAD view. A start of up to 80 px out of line at
  1600 px image width (about 200 px in a 4000 px photo) was corrected in my tests.
- A part is only looked for near its CAD position, up to about 45 px away in a 4000 px photo. A part that sits further away
  is reported as absent. Problem 2 deals with that.
- The check tolerates small size differences, so it can take a similar part for the right one, such as a bolt with a slightly
  larger head.
- One score in the supplied photos is close to the limit: the scribbled bolt in `BG_00_TestImage3` gets 0.38. The tool marks
  it for a look by eye.

## Files

| File | Content |
|---|---|
| `check_parts.py` | The program to run |
| `partcheck/` | The steps described above, plus `pipeline.py` (runs them in order), `draw.py` (the images) and `variants.py` (makes the test photos) |
| `stress_test.py` | Makes test photos with known answers, fits the five numbers, reports the accuracy |
| `tests/` | Automated tests, run with `pytest` (about 3 minutes) |
| `docs/` | The Problem 2 document and diagram, its trial script, and the stress-test report |
| `output/` | Results for the supplied photos |
