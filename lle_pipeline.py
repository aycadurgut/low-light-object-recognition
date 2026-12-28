"""Place this file beside data/ and run python3 lle_pipeline.py.
Use python3 lle_pipeline.py -sample for up to four validation scenes only.
Train the later classifier on Original training objects. Match all views by name.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import pyiqa
import torch
from tqdm import tqdm

from lle_methods.multi_scale_retinex import SIGMAS
from preprocessing import prepare_data, load_scene, read_rgb
from lle_methods.validation import METHODS, enhance, measure, select_settings

PROJECT = Path(__file__).resolve().parent


def export_scene(row, channel, settings, models, processed):
    # Start every method from the same resized RGB image.
    original = load_scene(row)
    records = []
    for method in ["Original", *METHODS]:
        if method == "Original":
            image, elapsed = original, None
        else:
            # Measure enhancement alone, without file writing or metric computation.
            start = perf_counter()
            image = enhance(original, method, channel, settings[method])
            elapsed = 1000 * (perf_counter() - start)

        # Lossless PNGs keep pixels and box positions identical to the measured arrays.
        path = processed / row.split / method / row.category / (row.name + ".png")
        path.parent.mkdir(parents = True, exist_ok = True)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(path), bgr):
            raise OSError(path)

        records.append({"name": row.name, "split": row.split, "category": row.category,
                        "light": row.light, "method": method, "png": path.relative_to(PROJECT).as_posix(),
                        "time_ms": elapsed, **measure(image, models)})
    return records


def show_examples(log, output):
    # Use one validation photograph per lighting condition, up to four rows.
    validation = log[log.split == "val"]
    names = validation.drop_duplicates("light").name.head(4)
    n = len(METHODS) + 1
    fig, axes = plt.subplots(len(names), 5, figsize = (15, 3 * len(names)), squeeze = False)
    for i, name in enumerate(names):
        views = validation[validation.name == name]
        for j, row in enumerate(views.itertuples()):
            axes[i, j].imshow(read_rgb(PROJECT / row.png))
            axes[i, j].set_title(row.method if j else f"Original · {row.light}")
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi = 140)
    plt.close(fig)


def main():
    # 1. Locate the raw images and keep sample results separate from the full run.
    if sys.argv[1:] not in ([], ["-sample"]):
        raise SystemExit("Usage: python3 lle_pipeline.py [-sample]")
    sample = "-sample" in sys.argv
    data = PROJECT / "data" / "raw"
    processed = PROJECT / "data" / "processed" / ("lle_processed_sample_images" if sample else "lle_processed_images")
    output = PROJECT / "results" / ("lle_sample_results" if sample else "lle_full_results")
    output.mkdir(parents = True, exist_ok = True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    images = prepare_data(data, output)
    validation = images[images.split == "val"]
    if sample:
        print("Sample only. These settings are for illustration.")
        validation = validation.drop_duplicates("light").head(4)
        images = validation

    # 2. Load both quality models once. Freeze the decisions before measuring the test set.
    models = [pyiqa.create_metric(name, device = "cpu").eval() for name in ("brisque_matlab", "niqe")]
    channel, settings = select_settings(validation, models, output)
    choice = {"channel": channel, "parameters": settings, "validation_images": len(validation), "MSR_sigmas": SIGMAS, "sample": sample}
    (output / "selected_settings.json").write_text(json.dumps(choice, indent = 2))

    # 3. Save the baseline and four enhancements for every requested scene.
    def process(row):
        return export_scene(row, channel, settings, models, processed)

    records = []
    with ThreadPoolExecutor(max_workers = 1) as pool:
        for rows in tqdm(pool.map(process, images.itertuples()), total = len(images), desc = "Saving PNGs"):
            records.extend(rows)

    # 4. Report train, validation and test separately, with one row per method.
    log = pd.DataFrame(records)
    log.to_csv(output / "enhancement_log.csv", index = False)
    metrics = ["BRISQUE", "NIQE", "Brightness", "Contrast", "time_ms"]
    summary = log.groupby(["split", "method"], sort = False)[metrics].mean()
    summary.reset_index().to_excel(output / "summary.xlsx", sheet_name = "Summary", index = False)
    show_examples(log, output)
    print(summary.round(3))
    print(f"Saved {len(log)} images in {processed}")


if __name__ == "__main__":
    main()
