import cv2
import matplotlib.pyplot as plt

path = "/content/drive/MyDrive/mammo.pgm"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found. Check the image path.")
else:
    print("Image Shape:", img.shape)
    print("Data Type:", img.dtype)
    print("Minimum Pixel:", img.min())
    print("Maximum Pixel:", img.max())

    plt.imshow(img, cmap="gray")
    plt.title("Original Mammogram")
    plt.axis("off")
    plt.show()

    resized = cv2.resize(img, (512, 512))

    cropped = img[50:250, 50:250]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(resized, cmap="gray")
    plt.title("Resized Image")

    plt.subplot(1, 2, 2)
    plt.imshow(cropped, cmap="gray")
    plt.title("Cropped Image")

    plt.show()