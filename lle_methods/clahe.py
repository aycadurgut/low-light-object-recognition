"""CLAHE uses one brightness curve per tile and limits local contrast.
An 8 × 8 grid means 64 regions. A clip limit of 2 caps each histogram
bar at twice the average count before redistributing the excess.
"""

import numpy as np


def tile_curve(tile, clip_limit):
    # 1. Count pixels at each brightness level inside this tile.
    histogram = np.bincount(tile.ravel(), minlength = 256)
    limit = max(1, int(clip_limit * tile.size / 256))

    # 2. Cut the peaks and count how many pixels were above the limit.
    clipped = np.minimum(histogram, limit)
    excess = (histogram - clipped).sum()

    # 3. Share the excess equally. Spread any remaining pixels across the bins.
    clipped += excess // 256
    remainder = excess % 256
    if remainder:
        step = 256 // remainder
        clipped[np.arange(remainder) * step] += 1

    # 4. Convert cumulative counts to output brightness levels.
    counts = np.cumsum(clipped).astype(np.float32)
    return np.rint(counts * np.float32(255 / tile.size)).astype(np.uint8)


def neighbours(length, tile_size, grid):
    # Tile centres lie at 0.5, 1.5, ... in tile units. Shift the first centre to 0.
    position = np.arange(length, dtype = np.float32) * np.float32(1 / tile_size) - 0.5
    left = np.floor(position).astype(int)
    weight = position - left                 # 0.25 means 25% from the second tile
    return np.maximum(left, 0), np.minimum(left + 1, grid - 1), weight


def clahe(image, clip_limit = 2, grid = 8):
    # 1. Mirror the edges when the dimensions do not fit the grid exactly.
    height, width = image.shape
    padded = image
    if height % grid or width % grid:
        padding = ((0, grid - height % grid), (0, grid - width % grid))
        padded = np.pad(image, padding, mode = "reflect")   # OpenCV's padding rule

    # 2. Build a separate curve for each region of the padded image.
    h, w = padded.shape[0] // grid, padded.shape[1] // grid
    curves = np.empty((grid, grid, 256), dtype = np.uint8)
    for i in range(grid):
        for j in range(grid):
            tile = padded[i*h:(i+1)*h, j*w:(j+1)*w]
            curves[i, j] = tile_curve(tile, clip_limit)

    # 3. Locate the four nearest tile centres for every original pixel.
    x1, x2, wx = neighbours(width, w, grid)
    y1, y2, wy = neighbours(height, h, grid)
    y1, y2, wy = y1[:, None], y2[:, None], wy[:, None]   # Pair rows with columns

    # 4. Bilinear interpolation blends left to right, then top to bottom.
    # This avoids visible borders between tiles with different brightness curves.
    top = (1 - wx) * curves[y1, x1, image] + wx * curves[y1, x2, image]
    bottom = (1 - wx) * curves[y2, x1, image] + wx * curves[y2, x2, image]
    return np.rint((1 - wy) * top + wy * bottom).astype(np.uint8)


if __name__ == "__main__":
    import cv2

    # Check all four settings. Different rounding orders may shift a pixel by one level.
    image = np.random.default_rng(42).integers(0, 100, (93, 128), dtype = np.uint8)
    for limit in (2, 6):
        for grid in (4, 8):
            reference = cv2.createCLAHE(limit, (grid, grid)).apply(image)
            diff = cv2.absdiff(clahe(image, limit, grid), reference)
            print(f"Clip {limit}, grid {grid}×{grid}, maximum OpenCV difference {diff.max()}")
            assert diff.max() <= 1
