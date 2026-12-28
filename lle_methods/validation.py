"""Use only validation images to choose one channel and one setting per method."""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from preprocessing import load_scene
from lle_methods.histogram_equalization import histogram_equalization
from lle_methods.clahe import clahe
from lle_methods.gamma_correction import gamma_correction
from lle_methods.multi_scale_retinex import multi_scale_retinex

METHODS = {"HE": histogram_equalization, "CLAHE": clahe, "Gamma": gamma_correction, "MSR": multi_scale_retinex}

# Setting 0 is the common starting point when comparing Y and HSV V.
# Gamma = 1 would leave both channels unchanged, so we start at 0.5.
GRID = {
"HE": [{}],
    "CLAHE": [{"clip_limit": 2, "grid": 8}, {"clip_limit": 2, "grid": 4},
              {"clip_limit": 6, "grid": 4}, {"clip_limit": 6, "grid": 8}],
    "Gamma": [{"gamma": 0.5}, {"gamma": 0.3}, {"gamma": 0.7}],
    "MSR": [{"clip_pct": 1.0}, {"clip_pct": 0.5}],
}


def luminance(rgb):
    # Y assigns the largest weight to green and the smallest to blue.
    r, g, b = rgb.transpose(2, 0, 1)
    return np.rint(0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)


def enhance(rgb, method, channel, params):
    # Apply each method to one brightness channel of the original image.
    before = luminance(rgb) if channel == "Y" else rgb.max(axis = 2)
    after = METHODS[method](before, **params)

    if channel == "Y":
        # Add the same signed brightness change to R, G and B.
        change = after.astype(int) - before.astype(int)
        result = rgb + change[:, :, None]
    else:
        # HSV Value is max(R, G, B). Scale all channels together to keep their ratios.
        scale = after / np.maximum(before, 1)
        result = rgb * scale[:, :, None]
        black = before == 0
        result[black] = after[black, None]      # Originally black pixels stay neutral

    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def measure(rgb, models):
    # Match the notebook's smaller copy for BRISQUE and NIQE only.
    h, w = rgb.shape[:2]
    scale = min(1, max(288 / max(h, w), 192 / min(h, w)))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation = cv2.INTER_AREA)

    # PyIQA expects one RGB image in the order batch, channels, height, width.
    tensor = torch.from_numpy(small).permute(2, 0, 1).unsqueeze(0).float() / 255
    brisque, niqe = models
    with torch.inference_mode():
        b = brisque(tensor).item()
        n = niqe(tensor).item()
    if not np.isfinite([b, n]).all():
        raise ValueError("Undefined image quality score. Check the input image.")

    gray = luminance(rgb)                        # Full working image for both statistics
    return {"BRISQUE": b, "NIQE": n, "Brightness": gray.mean(), "Contrast": gray.std()}


def evaluate(validation, trials, models):
    # Each trial specifies a method, a brightness channel and a setting number.
    def score_image(row):
        rgb = load_scene(row)
        rows = []
        for method, channel, number in trials:
            params = GRID[method][number]
            image = enhance(rgb, method, channel, params)
            rows.append({"name": row.name, "method": method, "channel": channel,
                         "setting": number, **measure(image, models)})
        return rows

    # Process three photographs at a time. Keep only the measurements in memory.
    records = []
    with ThreadPoolExecutor(max_workers = 3) as pool:
        for rows in tqdm(pool.map(score_image, validation.itertuples()), total = len(validation)):
            records.extend(rows)
    return pd.DataFrame(records)


def rank_settings(scores):
    # Rank the two averages separately because the metrics have different scales.
    keys = ["method", "channel", "setting"]
    means = scores.groupby(keys, as_index = False)[["BRISQUE", "NIQE"]].mean()
    ranks = means.groupby("method")[["BRISQUE", "NIQE"]].rank()
    means["mean_rank"] = ranks.mean(axis = 1)     # Lower is better, both scores count equally
    return means


def select_settings(validation, models, output):
    assert len(validation) > 0 and validation.split.eq("val").all()

    # 1. Compare Y and HSV V with one identical setting per method.
    common = [(m, c, 0) for m in METHODS for c in ("Y", "HSV_V")]
    first = evaluate(validation, common, models)
    channels = rank_settings(first)
    overall = channels.groupby("channel").mean_rank.mean()
    channel = "Y" if overall["Y"] < overall["HSV_V"] else "HSV_V"   # Prefer V on a tie
    channels["overall_rank"] = channels.channel.map(overall)
    channels.to_excel(output / "channel_comparison.xlsx", sheet_name = "Channel Comparison", index = False)

    # 2. Reuse the four scores on the chosen channel and evaluate six more settings.
    extra = [(m, channel, i) for m in METHODS for i in range(1, len(GRID[m]))]
    more = evaluate(validation, extra, models)
    scores = pd.concat([first[first.channel == channel], more], ignore_index = True)
    assert len(scores) == 10 * len(validation)

    # 3. Keep one winner per method. Equal ranks favour the earlier setting in GRID.
    table = rank_settings(scores).sort_values(["method", "mean_rank", "setting"])
    table["params"] = [GRID[r.method][r.setting] for r in table.itertuples()]
    table["selected"] = ~table.method.duplicated()
    table.to_excel(output / "parameter_comparison.xlsx", sheet_name = "Parameter Comparison", index = False)
    chosen = table[table.selected]
    settings = dict(zip(chosen.method, chosen.params))
    print(chosen[["method", "channel", "params", "BRISQUE", "NIQE"]].to_string(index = False))
    return channel, settings
