"""ExDark helpers: image list, reading / writing images, brightness measurements."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Names for the 1-based codes in imageclasslist.txt
CLASSES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup",
           "Dog", "Motorbike", "People", "Table"]
LIGHTS = ["Low", "Ambient", "Object", "Single", "Weak", "Strong", "Screen",
          "Window", "Shadow", "Twilight"]
INOUT = ["Indoor", "Outdoor"]
SPLITS = ["train", "val", "test"]


def image_list(data_dir):
    """Table of all 7363 ExDark images.

    Columns: name, class_name, light, inout, split, file, ann_file.
    """
    data_dir = Path(data_dir)
    table = pd.read_csv(data_dir / "imageclasslist.txt", sep=r"\s+", skiprows=1,     # skip header line
                        header=None, names=["name", "class_name", "light", "inout", "split"])
    table["class_name"] = [CLASSES[k - 1] for k in table["class_name"]]   # code -> name (codes start at 1)
    table["light"] = [LIGHTS[k - 1] for k in table["light"]]
    table["inout"] = [INOUT[k - 1] for k in table["inout"]]
    table["split"] = [SPLITS[k - 1] for k in table["split"]]
    table["file"] = [data_dir / "ExDark" / c / n                         # image path
                     for c, n in zip(table["class_name"], table["name"])]
    table["ann_file"] = [data_dir / "ExDark_Annno" / c / (n + ".txt")    # bounding-box file path
                         for c, n in zip(table["class_name"], table["name"])]
    return table


def read_rgb(path):
    """Read an image as an RGB uint8 array (height x width x 3)."""
    flags = (cv2.IMREAD_COLOR                   # always 3 channels
             | cv2.IMREAD_ANYDEPTH              # keep 16-bit PNGs at 16 bit (6 ExDark files)
             | cv2.IMREAD_IGNORE_ORIENTATION)   # do not rotate by EXIF tag: boxes fit the stored image
    bgr = cv2.imread(str(path), flags)
    if bgr is None:                             # None = file missing or unreadable
        raise FileNotFoundError(path)
    if bgr.dtype == np.uint16:                  # 0..65535 -> nearest 0..255 (65535 / 255 = 257)
        bgr = np.round(bgr / 257.0).astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV order BGR -> RGB


def write_rgb(path, rgb, jpeg_quality=95):
    """Save an RGB uint8 image; the format follows the file extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)          # create the class folder if needed
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)               # OpenCV writes BGR
    if path.suffix.lower() in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]    # JPEG: lossy, quality 0..100
    else:
        params = [cv2.IMWRITE_PNG_COMPRESSION, 6]            # PNG: lossless
    if not cv2.imwrite(str(path), bgr, params):              # imwrite returns False on failure
        raise OSError(f"could not write {path}")


def brightness_stats(rgb):
    """Brightness measurements of an RGB uint8 image, on the luminance Y."""
    rgb_float = rgb.astype(np.float64)
    Y = np.round(0.299 * rgb_float[:, :, 0] + 0.587 * rgb_float[:, :, 1]
                 + 0.114 * rgb_float[:, :, 2])                   # luminance (BT.601)
    h = np.bincount(Y.astype(np.uint8).ravel(), minlength=256)  # histogram
    p = h[h > 0] / Y.size                                       # probabilities of used levels
    return {
        "brightness": Y.mean(),                     # mean luminance, 0..255
        "contrast": Y.std(),                        # RMS contrast = standard deviation
        "levels": int(np.count_nonzero(h)),         # number of levels in use
        "entropy": float(-np.sum(p * np.log2(p))),  # information in bits per pixel
    }
