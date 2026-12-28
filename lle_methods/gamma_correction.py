"""Gamma changes brightness with a power curve. Output = 255 × (input / 255)^γ.
For γ = 0.5, a normalized input of 0.25 becomes 0.50. Black and white stay fixed.
"""

import numpy as np


def gamma_correction(image, gamma = 0.5):
    # 1. There are only 256 possible inputs. Compute the curve once for all of them.
    levels = np.arange(256) / 255.0

    # 2. Exponents below 1 brighten the dark levels more strongly.
    corrected = levels ** gamma

    # 3. Return to 8 bits and look up the new brightness of each pixel.
    table = np.rint(255 * corrected).astype(np.uint8)
    return table[image]


if __name__ == "__main__":
    from skimage.exposure import adjust_gamma

    # Check all 256 levels. Gamma = 1 must also reproduce the original input.
    image = np.arange(256, dtype = np.uint8)
    for gamma in (0.3, 0.5, 0.7, 1.0):
        result = gamma_correction(image, gamma)
        reference = adjust_gamma(image, gamma = gamma)
        np.testing.assert_array_equal(result, reference)
        print(f"Gamma {gamma}, input 64 becomes {result[64]}, all levels match scikit-image")
