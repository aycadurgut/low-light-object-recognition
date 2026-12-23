"""Enhance all ExDark images with HE and CLAHE and save the results.

Output keeps class folder and file name (bounding boxes still fit):
    data/enhanced/he/<Class>/<file>,  data/enhanced/clahe/<Class>/<file>
Log (time + brightness measurements of the saved files): results/enhancement_log.csv

Usage (project folder, .venv active):
    python python/run_enhancement.py                    # all 7363 images
    python python/run_enhancement.py --limit 2          # quick test: 2 per class
    python python/run_enhancement.py --split test       # only the test split
    python python/run_enhancement.py --methods clahe --clip-limit 3 --overwrite

Existing outputs are skipped (unless --overwrite), so a stopped run can continue.
"""

import argparse
import time
from pathlib import Path

import pandas as pd

import enhancement as E      # our HE and CLAHE
import exdark                # image list, read / write, measurements

PROJECT = Path(__file__).resolve().parent.parent      # project folder (one above python/)
DATA_DIR = PROJECT / "data"
OUT_DIR = DATA_DIR / "enhanced"
LOG_FILE = PROJECT / "results" / "enhancement_log.csv"


def main():
    # Command-line options
    parser = argparse.ArgumentParser(description="Enhance ExDark with HE and CLAHE.")
    parser.add_argument("--methods", nargs="+", default=["he", "clahe"], choices=["he", "clahe"])
    parser.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="at most this many images per class")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing outputs")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--tiles", type=int, default=8, help="CLAHE tile grid is tiles x tiles")
    args = parser.parse_args()

    # Method name -> function (RGB image in, RGB image out)
    methods = {
        "he": lambda rgb: E.histogram_equalization(rgb)[0],      # [0]: image only, not the table
        "clahe": lambda rgb: E.clahe(rgb, clip_limit=args.clip_limit, tiles=(args.tiles, args.tiles)),
    }

    # Choose the images
    images = exdark.image_list(DATA_DIR)
    if args.split != "all":
        images = images[images["split"] == args.split]           # keep one split
    if args.limit is not None:
        images = images.groupby("class_name").head(args.limit)   # first N of every class

    print(f"{len(images)} images x {len(args.methods)} methods ({', '.join(args.methods)})")
    print(f"CLAHE: clip limit {args.clip_limit}, {args.tiles}x{args.tiles} tiles")
    print(f"output: {OUT_DIR}")

    # Times from an earlier run, so skipped images keep their time in the log
    old_times = {}
    if LOG_FILE.exists():
        old_log = pd.read_csv(LOG_FILE)
        old_times = dict(zip(old_log["file"], old_log["time_ms"]))   # file path -> time

    log_rows = []                 # one dict per (image, method)
    skipped = 0
    start = time.perf_counter()   # clock for the progress report

    for count, image in enumerate(images.itertuples(index=False), start=1):   # one row per image
        rgb = exdark.read_rgb(image.file)
        info = {"name": image.name, "class": image.class_name, "light": image.light,
                "inout": image.inout, "split": image.split}

        # Row for the original image
        log_rows.append({**info, "method": "original", "file": str(image.file),
                         "time_ms": None, **exdark.brightness_stats(rgb)})

        for method in args.methods:
            out_file = OUT_DIR / method / image.class_name / image.name
            if out_file.exists() and not args.overwrite:
                skipped += 1                                 # already done
                time_ms = old_times.get(str(out_file))       # time from the earlier run
            else:
                t0 = time.perf_counter()
                enhanced = methods[method](rgb)              # run the method
                time_ms = 1000 * (time.perf_counter() - t0)  # seconds -> milliseconds
                exdark.write_rgb(out_file, enhanced, args.jpeg_quality)

            saved = exdark.read_rgb(out_file)                # measure the saved file (JPEG changes pixels)
            log_rows.append({**info, "method": method, "file": str(out_file),
                             "time_ms": time_ms, **exdark.brightness_stats(saved)})

        if count % 250 == 0 or count == len(images):        # progress every 250 images
            elapsed = time.perf_counter() - start
            remaining = elapsed / count * (len(images) - count)
            print(f"  {count:5d}/{len(images)}   elapsed {elapsed:5.0f} s   remaining ~{remaining:5.0f} s")

    # Save the log and print the means per method
    log = pd.DataFrame(log_rows)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG_FILE, index=False)

    print(f"\nDone. {skipped} existing outputs were skipped. Log: {LOG_FILE}\n")
    summary = log.groupby("method")[["time_ms", "brightness", "contrast", "levels", "entropy"]].mean()
    print(summary.round(2).to_string())


if __name__ == "__main__":    # run main() only when started as a script, not on import
    main()
