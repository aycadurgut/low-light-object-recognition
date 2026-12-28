"""HE uses the same brightness curve everywhere in the image.
T(k) = 255 × [CDF(k) - CDF_min] / [1 - CDF_min]
"""

import numpy as np


def histogram_equalization(image):
    # 1. Count the pixels at each brightness level from 0 to 255.
    histogram = np.bincount(image.ravel(), minlength = 256)

    # 2. Divide by the number of pixels to obtain probabilities.
    probability = histogram / image.size

    # 3. CDF[k] is the fraction of pixels with brightness at most k.
    cdf = np.cumsum(probability)
    darkest = np.flatnonzero(histogram)[0]
    minimum = cdf[darkest]

    # A flat image has no contrast to stretch and would cause division by zero.
    if minimum == 1:
        return image.copy()

    # 4. Map the darkest occupied level to 0 and the brightest to 255.
    table = 255 * (cdf - minimum) / (1 - minimum)
    table = np.clip(np.rint(table), 0, 255).astype(np.uint8)
    return table[image]                     # Replace each pixel by its new value


if __name__ == "__main__":
    import cv2

    # The four pixels have three levels. The two 10s must map to the same output.
    image = np.array([[10, 10], [20, 30]], dtype = np.uint8)
    result = histogram_equalization(image)
    print("Original", image, "After HE", result, sep = "\n")
    reference = cv2.equalizeHist(image)
    print("Maximum difference from OpenCV", cv2.absdiff(result, reference).max())
    np.testing.assert_array_equal(result, reference)
