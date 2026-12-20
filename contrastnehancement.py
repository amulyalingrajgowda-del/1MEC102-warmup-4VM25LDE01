import cv2
import matplotlib.pyplot as plt

img = cv2.imread(
    "/content/drive/MyDrive/mammo.pgm",
    cv2.IMREAD_GRAYSCALE
)

if img is None:
    raise FileNotFoundError("Check your mammogram image path.")

plt.figure(figsize=(6, 4))
plt.hist(img.ravel(), bins=256)
plt.title("Original Histogram")
plt.show()

equalized = cv2.equalizeHist(img)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

clahe_img = clahe.apply(img)

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")

plt.subplot(1, 3, 2)
plt.imshow(equalized, cmap="gray")
plt.title("Histogram Equalization")

plt.subplot(1, 3, 3)
plt.imshow(clahe_img, cmap="gray")
plt.title("CLAHE")

plt.tight_layout()
plt.savefig("contrast_enhancement.png")
plt.show()