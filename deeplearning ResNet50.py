import argparse
import importlib

import numpy as np

try:
    tensorflow = importlib.import_module("tensorflow")
except ImportError as exc:
    raise SystemExit(
        "TensorFlow is not installed. Use a Python version supported by TensorFlow."
    ) from exc

keras_applications = tensorflow.keras.applications
resnet50 = importlib.import_module("tensorflow.keras.applications.resnet50")
keras_utils = tensorflow.keras.utils

model = keras_applications.ResNet50(weights="imagenet")

print("Total Parameters:", model.count_params())

parser = argparse.ArgumentParser()
parser.add_argument("image", nargs="?", help="Path to an input image")
args = parser.parse_args()

if args.image:
    img_path = args.image
else:
    try:
        colab_files = importlib.import_module("google.colab.files")
        uploaded = colab_files.upload()
        img_path = list(uploaded.keys())[0]
    except ImportError as exc:
        raise SystemExit(
            "Provide an image path as an argument, or run this notebook in Google Colab."
        ) from exc

img = keras_utils.load_img(
    img_path,
    target_size=(224, 224)
)

img_array = keras_utils.img_to_array(img)

img_array = np.expand_dims(img_array, axis=0)

img_array = resnet50.preprocess_input(img_array)

predictions = model.predict(img_array)

top_3 = resnet50.decode_predictions(predictions, top=3)

print("\nTop 3 Predictions:")

for i, prediction in enumerate(top_3[0], 1):
    print(
        i,
        prediction[1],
        "Probability:",
        round(prediction[2] * 100, 2),
        "%"
    )