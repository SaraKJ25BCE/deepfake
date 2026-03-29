import cv2 as cv
import numpy as np

frames = []

for i in range(10):
    path = f"frame_{i}.jpg"

    img = cv.imread(path)
    if img is None:
        continue

    # Resize to 224x224
    img = cv.resize(img, (224, 224))

    # Convert BGR to RGB cuz numpy, matplotlib, pytorch, tensorflow expects rgb
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

    frames.append(img)

frames_tensor = np.array(frames) # (10,224,224,3)