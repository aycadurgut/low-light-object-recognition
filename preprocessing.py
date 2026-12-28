"""Read ExDark, keep the official splits and scale each box with its photograph."""

import hashlib
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

CLASSES = "Bicycle Boat Bottle Bus Car Cat Chair Cup Dog Motorbike People Table".split()
LIGHTS = "Low Ambient Object Single Weak Strong Screen Window Shadow Twilight".split()


def read_rgb(path):
    # Keep the stored orientation so the original bounding boxes still match.
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(path)
    if image.dtype == np.uint16:
        image = np.rint(image / 257).astype(np.uint8)       # 65535 becomes 255
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_scene(row):
    # All five versions start from these same pixels.
    image = read_rgb(row.file)
    return cv2.resize(image, (row.width, row.height), interpolation = cv2.INTER_AREA)


def fingerprint(image):
    # Describe the coarse structure with low-frequency cosine coefficients.
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    preview = cv2.resize(gray, (32, 32), interpolation = cv2.INTER_AREA)
    details = cv2.dct(preview.astype(np.float32))[:8, :8].ravel()[1:]  # Skip mean brightness
    bits = np.packbits(details > np.median(details))
    return preview, int.from_bytes(bits.tobytes(), "big")


def near_copy(scene, kept):
    # Compare similar scenes across splits to keep copies out of the training set.
    for other in kept:
        if scene.split == other.split or (scene.bits ^ other.bits).bit_count() > 4:
            continue
        same_shape = abs(scene.ratio / other.ratio - 1) < 0.03
        enough_detail = min(scene.preview.std(), other.preview.std()) >= 8
        if same_shape and enough_detail and cv2.absdiff(scene.preview, other.preview).mean() < 4:
            return other.name
    return None


def prepare_data(data, output):
    # 1. Decode the official one-based labels without creating a new random split.
    columns = ["name", "category", "light", "place", "split"]
    images = pd.read_csv(data / "imageclasslist.txt", sep = r"\s+", skiprows = 1, names = columns)
    labels = [CLASSES, LIGHTS, ["Indoor", "Outdoor"], ["train", "val", "test"]]
    for column, values in zip(columns[1:], labels):
        images[column] = images[column].map(dict(enumerate(values, start = 1)))
    assert images.name.str.lower().is_unique and not images.isna().any().any()

    # Support both teams' folder names and differences such as .JPG versus .jpg.txt.
    names = ["images", "ExDark", "annotations", "ExDark_Annno", "ExDark_Anno", "ExDark_Annotations"]
    paths = {}
    for folder in names:
        for path in (data / folder).rglob("*"):
            if path.parent.name in CLASSES and "__MACOSX" not in path.parts:
                paths[path.parent.name, path.name.lower()] = path

    # 2. Read the original dimensions and annotation lines before selecting duplicates.
    scenes, boxes = [], []
    for row in tqdm(images.itertuples(), total = len(images), desc = "Reading ExDark"):
        key = row.name.lower()
        path = paths[row.category, key]
        lines = paths[row.category, key + ".txt"].read_text(encoding = "utf-8-sig").splitlines()
        image = read_rgb(path)
        h, w = image.shape[:2]
        scale = min(1, 640 / max(h, w))                  # Cap the long side at 640
        width, height = round(w * scale), round(h * scale)
        preview, bits = fingerprint(image)
        pixel_id = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()

        # Scale both corners using the actual rounded dimensions, then clip to the frame.
        count = 0
        for number, line in enumerate(lines[1:]):
            if not line.strip():
                continue
            label, x, y, bw, bh = line.split()[:5]
            x, y, bw, bh = map(float, (x, y, bw, bh))
            x1, x2 = np.clip(np.rint([x * width / w, (x + bw) * width / w]), 0, width).astype(int)
            y1, y2 = np.clip(np.rint([y * height / h, (y + bh) * height / h]), 0, height).astype(int)
            boxes.append([row.name, f"{row.name}#{number}", label, x1, y1, x2 - x1, y2 - y1])
            count += 1

        scenes.append([path, width, height, count, pixel_id, preview, bits, w / h])

    fields = ["file", "width", "height", "n_boxes", "pixel_id", "preview", "bits", "ratio"]
    images[fields] = pd.DataFrame(scenes, columns = fields)

    # 3. Prefer test, then validation, then train. Keep more annotations within a split.
    images["priority"] = images.split.map({"test": 0, "val": 1, "train": 2})
    ordered = images.sort_values(["priority", "n_boxes", "name"], ascending = [True, False, True])
    exact, kept, removed = {}, [], []
    for row in ordered.itertuples():
        match = exact.get(row.pixel_id) or near_copy(row, kept)
        if match is None:
            exact[row.pixel_id] = row.name
            kept.append(row)
        else:
            reason = "Exact" if row.pixel_id in exact else "Near"
            removed.append([row.name, row.split, match, reason])

    excluded = pd.DataFrame(removed, columns = ["name", "split", "kept", "reason"])
    clean = images[~images.name.isin(excluded.name)][columns + ["file", "width", "height"]]

    # 4. Exclude boxes below 16 pixels from recognition only. Keep their full scenes for LLE.
    objects = pd.DataFrame(boxes, columns = ["name", "object_id", "label", "x", "y", "w", "h"])
    objects = objects.merge(clean[["name", "split", "light"]], on = "name")
    objects = objects[(objects.w >= 16) & (objects.h >= 16)]
    clean.to_excel(output / "images.xlsx", sheet_name = "Images", index = False)
    excluded.to_excel(output / "excluded.xlsx", sheet_name = "Excluded", index = False)
    objects.to_csv(output / "objects.csv", index = False)
    print(f"Kept {len(clean)} images and {len(objects)} objects. Excluded {len(excluded)} copies.")
    return clean
