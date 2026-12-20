import pydicom
import numpy as np
import matplotlib.pyplot as plt

path = "/content/drive/MyDrive/mammogram.dcm"

ds = pydicom.dcmread(path)

print("Rows:", ds.Rows)
print("Columns:", ds.Columns)
print("Bits Allocated:", ds.BitsAllocated)
print("View Position:", getattr(ds, "ViewPosition", "Not available"))

pixel_array = ds.pixel_array

print("Pixel Array Shape:", pixel_array.shape)
print("Data Type:", pixel_array.dtype)

pixel = pixel_array.astype(np.float32)

pixel = (
    (pixel - pixel.min()) /
    (pixel.max() - pixel.min() + 1e-8) * 255
).astype(np.uint8)

plt.imshow(pixel, cmap="gray")
plt.title("DICOM Mammogram")
plt.axis("off")
plt.show()

plt.imsave("mammogram.png", pixel, cmap="gray")

print("8-bit PNG saved successfully")