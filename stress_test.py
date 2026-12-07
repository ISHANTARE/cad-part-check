"""Fit the scoring and test it on photos whose answers are known.

    python stress_test.py          test the current weights
    python stress_test.py --fit    refit partcheck/weights.json first

Takes the two unedited photos, BG_00 and TestCase2, and makes variants of them: parts painted over,
replaced by an empty hole, scribbled out or turned; different light, blur, noise and compression;
and a CAD view that starts out of line. The five numbers in partcheck/weights.json are fitted on
these. BG_00_TestImage, TestImage2 and TestImage3 are never used for fitting, only for testing.
All five supplied photos are also tested with tiny changes, such as being saved again as JPEG.

To calibrate for another assembly, add a photo of it to SOURCES with the IDs of any visible parts
that are missing in that photo, and run with --fit.
"""
import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from partcheck.data import find_cases, load_photo
from partcheck.decide import Evidence, Weights, fit_weights, score_parts
from partcheck.features import Dino
from partcheck.outline import fasteners
from partcheck.pipeline import Inspector
from partcheck.variants import DEGRADATIONS, NUDGES, REMOVALS, can_turn, degrade, misalign, nudge, remove, stacks, turn

DATA = Path(__file__).with_name("AI_sample_CAD")
# (case, photo): parts that are visible in the CAD view but missing in the photo, read by eye
SOURCES = {("AI_sample_CAD", "BG_00"): {27}, ("TestCase2", "BG_00"): {30, 31}}
TEST_ONLY = {("AI_sample_CAD", "BG_00_TestImage"): {10, 24, 27},
             ("AI_sample_CAD", "BG_00_TestImage2"): {27},
             ("AI_sample_CAD", "BG_00_TestImage3"): {25, 27}}
EDITED, MISALIGNED = 24, 5   # variants per source photo


@dataclass
class Sample:
    """One photo with a known answer."""
    kind: str
    evidence: Evidence
    present: np.ndarray   # one True or False per part in the evidence


def measure(inspector, photo, kind, missing):
    found = inspector.measure(photo)
    present = np.array([part not in missing for part in found.evidence.parts])
    return Sample(kind, found.evidence, present), found


def make_samples(inspector, photo_path, absent):
    """Yield the unedited photo and all its variants."""
    model = inspector.model
    photo = load_photo(photo_path, model)
    sample, found = measure(inspector, photo, "unedited photo", absent)
    yield sample
    options = stacks(found.labels, model.visible, fasteners(model.labels, model.visible), absent)
    for seed in range(EDITED):
        changed, missing = edit(photo, found, absent, options, np.random.default_rng(1000 + seed), with_cover=seed % 3 == 0)
        yield measure(inspector, changed, "parts removed or turned", missing)[0]
    for how in DEGRADATIONS:
        yield measure(inspector, degrade(photo, how, np.random.default_rng(3)), how, absent)[0]
    for seed in range(MISALIGNED):
        cad, labels = misalign(model, np.random.default_rng(50 + seed))
        inspector.use_model(replace(model, cad=cad, labels=labels))
        yield measure(inspector, photo, "CAD out of line", absent)[0]
    inspector.use_model(model)


def edit(photo, found, absent, options, rng, with_cover):
    """Remove or turn a random choice of parts. Returns the photo and the set of missing parts."""
    missing, touched = set(absent), set()
    for ids, top in [options[i] for i in rng.permutation(len(options))]:
        if touched & set(ids) or (top is None and not with_cover):
            continue
        dice = rng.random()
        if dice < 0.4:
            photo = remove(photo, found.labels, ids, top, found.fits, str(rng.choice(REMOVALS)), rng)
            missing |= set(ids)
            touched |= set(ids)
        elif dice < 0.6 and can_turn(found.labels, ids):
            photo = turn(photo, found.labels, ids, found.fits, rng)
            touched |= set(ids)
    return photo, missing


def fit(samples):
    return fit_weights([(s.evidence, s.present) for s in samples])


def row(name, samples, weights):
    """One line of the report: how often the weights are right on these samples."""
    present = np.concatenate([s.present for s in samples])
    says_present = np.concatenate([score_parts(s.evidence, weights)[0] for s in samples]) >= 0.5
    right, total = (says_present == present).sum(), len(present)
    return (f"| {name} | {right} of {total} ({right / total:.1%}) "
            f"| {(says_present & ~present).sum()} of {(~present).sum()} | {(~says_present & present).sum()} of {present.sum()} |")


def report(by_box, test_photos, nudged, weights):
    everything = [s for samples in by_box.values() for s in samples]
    half_a, half_b = everything[::2], everything[1::2]
    head = "| | Correct | Missing parts called present | Present parts called absent |\n|---|---|---|---|"
    lines = ["# Stress test", "",
             f"Written by `stress_test.py`. It uses {len(everything)} photos with known answers: the two unedited ones "
             "and their variants. One line counts every visible part in every photo.", "",
             "## Supplied test photos, never used for fitting", "", head,
             *(row(s.kind, [s], weights) for s in test_photos), "",
             "## Supplied photos with tiny changes", "",
             f"All five supplied photos, each changed in {len(NUDGES)} small ways: {', '.join(NUDGES)}. "
             "No answer should change.", "",
             head, row(f"{len(nudged)} photos", nudged, weights), "",
             "## Variants the weights have not seen", "",
             "For each line the weights are fitted again without the photos they are tested on.", "", head,
             row("Fitted on one half of the variants, tested on the other", half_b, fit(half_a)),
             row("The same, the other way round", half_a, fit(half_b))]
    for name, samples in by_box.items():
        others = [s for other, group in by_box.items() if other != name for s in group]
        lines.append(row(f"Fitted on the other box only, tested on {name}", samples, fit(others)))
    lines += ["", "## By kind of variant, with the final weights", "", head]
    for kind in dict.fromkeys(s.kind for s in everything):
        lines.append(row(kind[0].upper() + kind[1:], [s for s in everything if s.kind == kind], weights))
    return "\n".join([*lines, row("**All of them**", everything, weights)]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="store_true", help="refit partcheck/weights.json on the variants")
    parser.add_argument("--report", default="docs/stress_test.md", type=Path, help="where to save the result")
    args = parser.parse_args()

    started, dino = time.time(), Dino()
    by_box, test_photos, nudged = {}, [], []
    for case in find_cases(DATA):
        inspector = Inspector(case, dino, weights=Weights(0, 0, 0, 0, 0))  # only measuring here, not deciding
        for photo in case.photos:
            key = (case.name, photo.stem)
            if key in SOURCES:
                by_box[case.name] = []
                for sample in make_samples(inspector, photo, SOURCES[key]):
                    by_box[case.name].append(sample)
                    print(f"\r{case.name}: {len(by_box[case.name])} photos, {time.time() - started:.0f} s", end="", flush=True)
                print()
            elif key in TEST_ONLY:
                test_photos.append(measure(inspector, load_photo(photo, inspector.model), photo.stem, TEST_ONLY[key])[0])
            for how in NUDGES:
                changed = nudge(load_photo(photo, inspector.model), how, np.random.default_rng(5))
                nudged.append(measure(inspector, changed, how, {**SOURCES, **TEST_ONLY}[key])[0])

    if args.fit:
        fit([s for samples in by_box.values() for s in samples]).save()
    text = report(by_box, test_photos, nudged, Weights.load())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    print(f"\n{text}\nSaved {args.report} ({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
