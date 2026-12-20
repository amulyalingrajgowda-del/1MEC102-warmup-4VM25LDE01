import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.filters import gaussian, median, threshold_otsu
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

img = cv2.imread(
    "/content/drive/MyDrive/mammo.pgm",
    cv2.IMREAD_GRAYSCALE
)

if img is None:
    raise FileNotFoundError("Check your image path.")

gaussian_img = gaussian(img, sigma=1, preserve_range=True)

median_img = median(img)

threshold = threshold_otsu(img)
otsu_img = img > threshold

gaussian_img = np.uint8(gaussian_img)
median_img = np.uint8(median_img)

results = []

for name, enhanced in [
    ("Gaussian", gaussian_img),
    ("Median", median_img)
]:
    psnr = peak_signal_noise_ratio(
        img, enhanced, data_range=255
    )

    ssim = structural_similarity(
        img, enhanced, data_range=255
    )

    results.append([name, psnr, ssim])

plt.figure(figsize=(12, 5))

plt.subplot(1, 4, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")

plt.subplot(1, 4, 2)
plt.imshow(gaussian_img, cmap="gray")
plt.title("Gaussian")

plt.subplot(1, 4, 3)
plt.imshow(median_img, cmap="gray")
plt.title("Median")

plt.subplot(1, 4, 4)
plt.imshow(otsu_img, cmap="gray")
plt.title("Otsu")

plt.tight_layout()
plt.show()

table = pd.DataFrame(
    results,
    columns=["Filter", "PSNR", "SSIM"]
)

print(table)