"""Extract object features from the five image versions saved by the full LLE pipeline."""

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from modeling import dinov2, hog, resnet50
from preprocessing import CLASSES, read_rgb

# Both networks use the same RGB crops and ImageNet channel statistics.
MEAN = np.array([0.485, 0.456, 0.406], dtype = np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype = np.float32)
BATCH_SIZE = 32

LENGTHS = {"HOG": hog.LENGTH, "DINOv2": dinov2.LENGTH, "ResNet-50": resnet50.LENGTH}
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_extractors():
    # Check HOG once and reuse the pretrained networks for all batches.
    hog.check_hog()
    return {"HOG": None, "DINOv2": dinov2.load_network(DEVICE), "ResNet-50": resnet50.load_network(DEVICE)}


def read_boxes(project, splits):
    # The box coordinates and image dimensions were scaled together during preprocessing.
    folder = project / "results" / "lle_full_results"
    objects = pd.read_csv(folder / "objects.csv")
    images = pd.read_excel(folder / "images.xlsx", usecols = ["name", "split", "category", "width", "height"])
    objects = objects[objects.split.isin(splits)]
    images = images[images.split.isin(splits)]
    if not images.name.is_unique:
        raise ValueError("Each photograph must belong to a single split.")

    # The category locates the photograph. The label identifies the object inside the box.
    objects = objects.merge(images, on = ["name", "split"], how = "left", validate = "many_to_one")
    if not objects.object_id.is_unique or objects.isna().any().any():
        raise ValueError("Check the object IDs and image records in the full LLE results.")
    for split in splits:
        if set(objects.loc[objects.split == split, "label"]) != set(CLASSES):
            raise ValueError(f"Expected all 12 object classes in {split}.")
    return objects


def resize_crop(crop, size):
    # Average nearby pixels when shrinking and interpolate between them when enlarging.
    method = cv2.INTER_AREA if min(crop.shape[:2]) >= size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation = method)


def prepare_batch(crops, device):
    # Scale the RGB values to 0–1 and normalize each channel once for both networks.
    images = (np.stack(crops).astype(np.float32) / 255 - MEAN) / STD

    # PyTorch expects the channels before the image height and width.
    return torch.from_numpy(images).permute(0, 3, 1, 2).to(device)


def extract_view(project, part, method, networks):
    # Fill all requested feature matrices in the same object order.
    split = part.split.iloc[0]
    features = {key: np.full((len(part), LENGTHS[key]), np.nan, dtype = np.float32) for key in networks}
    indices, crops = [], []

    def describe_batch():
        # Both networks receive the same normalized RGB crops. Check their first training batch.
        images = prepare_batch(crops, DEVICE)
        check = method == "Original" and split == "train" and indices[0] == 0
        if "DINOv2" in networks:
            features["DINOv2"][indices] = dinov2.dinov2_features(networks["DINOv2"], images, check)
        if "ResNet-50" in networks:
            features["ResNet-50"][indices] = resnet50.resnet50_features(networks["ResNet-50"], images, check)

    # Original is the resized image without enhancement. All five versions use the same boxes.
    folder = project / "data" / "processed" / "lle_processed_images" / split / method
    groups = part.groupby("name", sort = False)
    for name, boxes in tqdm(groups, total = len(groups), desc = f"{method} {split}"):
        # Read each PNG once. The LLE pipeline kept the original extension before .png.
        row = boxes.iloc[0]
        image = read_rgb(folder / row.category / (name + ".png"))
        if image.shape[:2] != (row.height, row.width):
            raise ValueError(f"Unexpected image size for {method} / {name}")

        for box in boxes.itertuples():
            x, y, w, h = box.x, box.y, box.w, box.h
            if min(x, y) < 0 or min(w, h) < 16 or x + w > row.width or y + h > row.height:
                raise ValueError(f"Invalid box for {box.object_id}")

            # Resize only the object crop to the input size of each extractor.
            crop = image[y:y + h, x:x + w]

            # HOG uses intensity gradients. The two pretrained networks use colour.
            if "HOG" in networks:
                gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                features["HOG"][box.Index] = hog.hog(resize_crop(gray, hog.SIZE))
            if "DINOv2" in networks or "ResNet-50" in networks:
                indices.append(box.Index)
                crops.append(resize_crop(crop, 224))
                if len(crops) == BATCH_SIZE:
                    describe_batch()
                    indices, crops = [], []

    # Keep the last batch even when it has fewer than 32 objects.
    if crops:
        describe_batch()
    for key, values in features.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid {key} features for {method} / {split}")
    return features
