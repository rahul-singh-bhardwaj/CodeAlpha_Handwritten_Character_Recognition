import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

MODEL_PATH = "saved_model/handwritten_model.keras"
IMAGE_PATH = "digit.png"

if not os.path.exists(MODEL_PATH):
    print(f"Model not found: {MODEL_PATH}")
    exit()

print("Current Folder:", os.getcwd())

if not os.path.exists(IMAGE_PATH):
    print(f"Image not found: {IMAGE_PATH}")
    exit()

model = load_model(MODEL_PATH)

image = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

if image is None:
    print("Unable to read image.")
    exit()

plt.imshow(image, cmap="gray")
plt.axis("off")
plt.show()

image = cv2.resize(image, (28, 28))
image = 255 - image
image = image.astype("float32") / 255.0
image = image.reshape(1, 28, 28, 1)

prediction = model.predict(image, verbose=0)

digit = np.argmax(prediction)
confidence = np.max(prediction) * 100

print(f"Predicted Digit: {digit}")
print(f"Confidence: {confidence:.2f}%")