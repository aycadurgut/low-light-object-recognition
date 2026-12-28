"""Describe a grayscale object using histograms of oriented gradients (HOG)."""

import numpy as np
from skimage.feature import hog as reference_hog

SIZE = 64                                  # Every object is resized to 64 × 64 pixels
CELL = 8                                   # One cell covers 8 × 8 pixels
BINS = 9                                   # 180 degrees / 9 = 20 degrees per bin
LENGTH = 1764                              # 7 × 7 blocks × 4 cells × 9 direction bins


def gradients(gray):
    # 1. Use float because a difference such as 20 - 60 does not fit in uint8.
    image = gray.astype(np.float64)
    gx, gy = np.zeros_like(image), np.zeros_like(image)

    # 2. Subtract the neighbours. Leave each difference at 0 where a neighbour is missing.
    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]          # Right minus left
    gy[1:-1, :] = image[2:, :] - image[:-2, :]          # Below minus above

    # 3. Convert both differences to an edge strength and a direction.
    strength = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180        # Opposite directions count as one
    return strength, angle


def cell_histograms(strength, angle):
    # 4. Find the cell and the direction bin of every pixel. Pixel row 10 is in cell row 1.
    rows, cols = np.indices(strength.shape) // CELL
    bins = (angle // (180 / BINS)).astype(int)

    # 5. Each pixel adds its strength, not 1, to one bin of its own cell.
    cells = np.zeros((SIZE // CELL, SIZE // CELL, BINS))
    np.add.at(cells, (rows, cols, bins), strength)
    return cells / CELL ** 2                            # Average over the 64 pixels


def normalize(block):
    # Divide by the L2 norm. The small number avoids division by zero.
    return block / np.sqrt((block ** 2).sum() + 1e-10)


def hog(gray):
    assert gray.shape == (SIZE, SIZE)
    cells = cell_histograms(*gradients(gray))
    features = []

    # 6. A block is 2 × 2 cells and moves one cell at a time, so 8 cells give 7 positions.
    for i in range(len(cells) - 1):
        for j in range(len(cells) - 1):
            block = cells[i:i + 2, j:j + 2].ravel()     # 4 cells × 9 bins = 36 numbers

            # 7. Normalize, cut values above 0.2, then normalize again.
            # This keeps one very strong edge from hiding the others.
            block = normalize(np.minimum(normalize(block), 0.2))
            features.append(block)

    # 8. Join the 49 blocks into one list of 1764 numbers.
    return np.concatenate(features).astype(np.float32)


def check_hog():
    # Compare our numbers with scikit-image on random, dark and flat images.
    rng = np.random.default_rng(42)
    images = {"Random": rng.integers(0, 256, (SIZE, SIZE), dtype = np.uint8),
              "Dark": rng.integers(0, 20, (SIZE, SIZE), dtype = np.uint8),
              "Flat": np.full((SIZE, SIZE), 30, dtype = np.uint8)}
    for name, image in images.items():
        ours = hog(image)
        reference = reference_hog(image, orientations = BINS, pixels_per_cell = (CELL, CELL),
                                  cells_per_block = (2, 2), block_norm = "L2-Hys")
        error = np.abs(ours - reference).max()
        print(f"{name}, {len(ours)} numbers, maximum scikit-image difference {error:.7f}")
        assert len(ours) == LENGTH and error < 1e-5
