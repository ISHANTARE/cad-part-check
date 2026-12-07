"""Check which CAD parts are present in real photos.

    python check_parts.py AI_sample_CAD

Searches the folder and its sub-folders for CAD views and their photos. For every photo it saves an
image with the parts highlighted, plus an overview page and a table of all results.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

from partcheck.data import find_cases
from partcheck.draw import overview_image, result_image
from partcheck.features import Dino
from partcheck.pipeline import Inspector

COLUMNS = ["photo", "part_id", "part_name", "status", "score", "check_by_eye",
           "outline", "cad_match", "twin_match", "shift_x_px", "shift_y_px"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default="AI_sample_CAD", type=Path,
                        help="folder with the CAD image, mask, JSON and photos (default: AI_sample_CAD)")
    parser.add_argument("--out", default="output", type=Path, help="where to save the results (default: output)")
    args = parser.parse_args()

    if not args.folder.is_dir():
        sys.exit(f"There is no folder called {args.folder}")
    cases = find_cases(args.folder)
    if not cases:
        sys.exit(f"No CAD view found in {args.folder}. Expected FG_00.png or <name>_CAD.png with its mask, JSON and photo.")
    args.out.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(errors="replace")  # part names may hold characters the console cannot show

    try:
        dino = Dino()
    except RuntimeError as error:
        sys.exit(str(error))
    reports = []
    for case in cases:
        try:
            inspector = Inspector(case, dino)
        except ValueError as error:
            print(f"\n{case.name}: skipped. {error}")
            continue
        for photo in case.photos:
            started = time.time()
            in_root = photo.parent.resolve() == args.folder.resolve()
            try:
                report = inspector.inspect(photo, photo.stem if in_root else f"{case.name}/{photo.stem}")
            except ValueError as error:
                print(f"\n{photo.name}: skipped. {error}")
                continue
            result_image(report).save(args.out / f"{report.title.replace('/', '_')}_result.png")
            reports.append(report)
            print_summary(report, time.time() - started)
    if not reports:
        sys.exit("\nNo photo could be checked.")
    overview_image(reports).save(args.out / "overview.png")
    write_table(reports, args.out / "results.csv")
    print(f"\nSaved {len(reports)} images, overview.png and results.csv in {args.out.resolve()}")


def print_summary(report, seconds):
    count = {s: sum(p.status == s for p in report.parts) for s in ("present", "absent", "not visible")}
    print(f"\n{report.title}: {count['present']} present, {count['absent']} absent, "
          f"{count['not visible']} not visible from this angle ({seconds:.0f} s)")
    if report.warning:
        print(f"  {report.warning}")
    for part in report.parts:
        if part.status == "absent":
            print(f"  absent: {part.id:3d} {part.name} (score {part.score:.2f})")
    for part in report.parts:
        if part.check_by_eye:
            print(f"  check by eye: {part.id:3d} {part.name} (score {part.score:.2f}, close to the limit)")


def write_table(reports, path):
    def number(value, digits=2):
        return "" if value is None else f"{value:.{digits}f}"

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for report in reports:
            for p in report.parts:
                shift = p.shift or (None, None)
                writer.writerow([report.title, p.id, p.name, p.status, number(p.score), "yes" if p.check_by_eye else "",
                                 number(p.outline), number(p.cad_match), number(p.twin_match),
                                 number(shift[0], 1), number(shift[1], 1)])


if __name__ == "__main__":
    main()
