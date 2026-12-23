"""Low-light enhancement methods with NumPy (explained in notebooks 01 and 02).

All functions take / return RGB uint8 images (height x width x 3).
Only the brightness Y changes; colours are kept.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def luminance(rgb):
    """Brightness Y (ITU-R BT.601) of an RGB uint8 image, as 2-D uint8."""
    rgb_float = rgb.astype(np.float64)                     # float: no uint8 overflow
    Y = 0.299 * rgb_float[:, :, 0] + 0.587 * rgb_float[:, :, 1] + 0.114 * rgb_float[:, :, 2]
    return np.round(Y).astype(np.uint8)


def replace_luminance(rgb, Y, Y_new):
    """Add the brightness change (Y_new - Y) to R, G and B (keeps the colours)."""
    dY = Y_new.astype(np.float64) - Y.astype(np.float64)   # change per pixel, may be negative
    rgb_out = rgb.astype(np.float64) + dY[:, :, np.newaxis]   # same change for all 3 channels
    return np.clip(np.round(rgb_out), 0, 255).astype(np.uint8)  # round, keep in 0..255


# ---------------------------------------------------------------------------
# Histogram equalization
# ---------------------------------------------------------------------------

def equalization_lut(Y):
    """Lookup table T (256 values) that equalizes the 2-D uint8 image Y."""
    h = np.bincount(Y.ravel(), minlength=256)      # 1. histogram
    p = h / Y.size                                 # 2. probability
    c = np.cumsum(p)                               # 3. cumulative distribution
    c_min = c[np.nonzero(h)[0][0]]                 # c at the darkest level present
    if c_min >= 1:                                 # single-level image: avoid division by 0
        return np.arange(256, dtype=np.uint8)      # identity table
    T = np.round((c - c_min) / (1 - c_min) * 255)  # 4. mapping (darkest level -> 0)
    return np.clip(T, 0, 255).astype(np.uint8)


def histogram_equalization(rgb):
    """Equalize the brightness of an RGB image. Returns (image, lookup table)."""
    Y = luminance(rgb)
    T = equalization_lut(Y)
    return replace_luminance(rgb, Y, T[Y]), T      # T[Y]: map every pixel through the table


# ---------------------------------------------------------------------------
# CLAHE
# ---------------------------------------------------------------------------

def clahe_tile_lut(tile, clip_limit):
    """Lookup table (256 values) of one tile, with contrast limiting.

    clip_limit: multiple of the average bin height (OpenCV convention);
    None = no clipping (plain adaptive HE). Whole-number counts as in OpenCV.
    """
    n = tile.size                                         # pixels in the tile
    h = np.bincount(tile.ravel(), minlength=256)          # 1. histogram

    if clip_limit is not None:                            # 2. clip and redistribute
        clip = max(int(clip_limit * n / 256), 1)          # beta in pixels (at least 1)
        excess = int(np.sum(np.maximum(h - clip, 0)))     # pixels above beta, in total
        h = np.minimum(h, clip)                           # cut every bar at beta
        h = h + excess // 256                             # equal share for every level
        leftover = excess % 256                           # remainder ...
        if leftover > 0:
            step = max(256 // leftover, 1)
            h[np.arange(0, 256, step)[:leftover]] += 1    # ... one pixel each, evenly spaced

    c = np.cumsum(h)                                      # 3. cumulative counts
    scale = np.float32(255) / np.float32(n)               # 4. scale to 0..255 (float32 as OpenCV)
    lut = np.rint(c.astype(np.float32) * scale)
    return np.clip(lut, 0, 255).astype(np.uint8)


def clahe_luminance(Y, clip_limit=2.0, tiles=(8, 8)):
    """CLAHE of a 2-D uint8 image. tiles = (rows, columns) of the tile grid."""
    H, W = Y.shape
    tiles_y, tiles_x = tiles

    # Step 1: mirror-pad bottom / right so the grid divides the image (OpenCV's rule)
    if H % tiles_y != 0 or W % tiles_x != 0:
        pad_y = tiles_y - H % tiles_y
        pad_x = tiles_x - W % tiles_x
        Y_padded = np.pad(Y, ((0, pad_y), (0, pad_x)), mode="reflect")
    else:
        Y_padded = Y
    tile_h = Y_padded.shape[0] // tiles_y                 # tile height
    tile_w = Y_padded.shape[1] // tiles_x                 # tile width

    # Steps 2-3: one lookup table per tile
    luts = np.zeros((tiles_y, tiles_x, 256), dtype=np.uint8)
    for i in range(tiles_y):
        for j in range(tiles_x):
            tile = Y_padded[i * tile_h:(i + 1) * tile_h, j * tile_w:(j + 1) * tile_w]   # tile (i, j)
            luts[i, j] = clahe_tile_lut(tile, clip_limit)

    # Step 4: bilinear interpolation between the 4 nearest tile centres
    ty = np.arange(H, dtype=np.float32) * np.float32(1 / tile_h) - np.float32(0.5)   # row position in tile units
    tx = np.arange(W, dtype=np.float32) * np.float32(1 / tile_w) - np.float32(0.5)   # column position in tile units
    y1 = np.floor(ty).astype(int)          # tile above
    x1 = np.floor(tx).astype(int)          # tile to the left
    wy = ty - y1                           # weight of the tile below (0..1)
    wx = tx - x1                           # weight of the tile to the right (0..1)
    y2 = np.minimum(y1 + 1, tiles_y - 1)   # tile below (stay inside the grid)
    x2 = np.minimum(x1 + 1, tiles_x - 1)   # tile to the right
    y1 = np.maximum(y1, 0)                 # top / left border: use the first tile
    x1 = np.maximum(x1, 0)

    # rows as a column (H x 1), columns as a row (1 x W): broadcasting pairs them
    y1, y2, wy = y1[:, None], y2[:, None], wy[:, None]
    x1, x2, wx = x1[None, :], x2[None, :], wx[None, :]

    top_left = luts[y1, x1, Y].astype(np.float32)       # each pixel through the 4 nearest tables
    top_right = luts[y1, x2, Y].astype(np.float32)
    bottom_left = luts[y2, x1, Y].astype(np.float32)
    bottom_right = luts[y2, x2, Y].astype(np.float32)

    top = top_left * (1 - wx) + top_right * wx              # blend left-right (upper pair)
    bottom = bottom_left * (1 - wx) + bottom_right * wx     # blend left-right (lower pair)
    Y_new = top * (1 - wy) + bottom * wy                    # blend up-down
    return np.clip(np.rint(Y_new), 0, 255).astype(np.uint8)


def clahe(rgb, clip_limit=2.0, tiles=(8, 8)):
    """CLAHE on the brightness of an RGB uint8 image; colours are kept."""
    Y = luminance(rgb)
    return replace_luminance(rgb, Y, clahe_luminance(Y, clip_limit, tiles))
