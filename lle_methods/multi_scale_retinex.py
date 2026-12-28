"""MSR compares each pixel with the estimated light around it.
R = average of log((I + 1) / blurred_image) across three Gaussian scales.
A positive value means the pixel is brighter than its surroundings.
"""

import cv2
import numpy as np

SIGMAS = (15, 80, 250)                     # Small, medium and wide neighbourhoods


def gaussian_weights(sigma):
    # Closer pixels get more weight. Keep four standard deviations on each side.
    distance = np.arange(-4 * sigma, 4 * sigma + 1)
    weights = np.exp(-distance ** 2 / (2 * sigma ** 2))
    return weights / weights.sum()         # A constant area should keep its brightness


def msr_response(image):
    # 1. Add one so that even a black pixel has a valid logarithm.
    intensity = image.astype(np.float32) + 1
    response = np.zeros_like(intensity)

    for sigma in SIGMAS:
        # 2. Apply our weights horizontally and vertically to estimate illumination.
        weights = gaussian_weights(sigma)
        light = cv2.sepFilter2D(intensity, -1, weights, weights, borderType = cv2.BORDER_REFLECT)

        # 3. A pixel twice as bright as its surroundings contributes log(2).
        response += np.log(intensity / light)

    return response / len(SIGMAS)           # Give all three scales equal weight


def multi_scale_retinex(image, clip_pct = 1.0):
    # 4. Clip extreme responses at both ends so they do not dominate the contrast.
    response = msr_response(image)
    low, high = np.percentile(response, [clip_pct, 100 - clip_pct])
    if high - low < 1e-6:
        return image.copy()                 # A flat scene has no detail to enhance

    # 5. Stretch the remaining range to fill the 8-bit brightness scale.
    scaled = (response - low) / (high - low)
    return np.rint(255 * np.clip(scaled, 0, 1)).astype(np.uint8)


if __name__ == "__main__":
    from scipy.ndimage import gaussian_filter

    # Verify the illumination estimates independently with SciPy and the log difference.
    image = np.random.default_rng(42).integers(0, 100, (93, 128), dtype = np.uint8)
    values = image.astype(float) + 1
    reference = np.zeros_like(values)
    for sigma in SIGMAS:
        blurred = gaussian_filter(values, sigma, mode = "reflect")
        reference += np.log(values) - np.log(blurred)
    reference /= len(SIGMAS)
    np.testing.assert_allclose(msr_response(image), reference, atol = 1e-5, rtol = 0)

    for clip in (0.5, 1.0):
        bounds = np.percentile(reference, [clip, 100 - clip])
        expected = np.rint(np.interp(reference, bounds, [0, 255]))
        error = np.abs(multi_scale_retinex(image, clip) - expected)
        print(f"Clipping {clip}% per end, maximum difference from reference {error.max()}")
        assert error.max() <= 1
