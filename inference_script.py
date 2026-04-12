import tensorflow as tf
import numpy as np
import os
import pandas as pd
import cv2


# PATHS

MODEL_PATH = "/content/drive/MyDrive/deepfake/model_v2.keras"
FACES_TEST = "/content/drive/MyDrive/deepfake/faces/test"
OUTPUT_CSV = "/content/drive/MyDrive/deepfake/output.csv"

IMG_SIZE = (224, 224)


# LOAD MODEL

model = tf.keras.models.load_model(MODEL_PATH)


# HELPER FUNCTION

def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    return img


# GROUP IMAGES BY VIDEO

video_faces = {}

for file in os.listdir(FACES_TEST):
    if not file.endswith(".jpg"):
        continue

    # format: videoname_0.jpg
    video_name = file.rsplit("_", 1)[0]

    if video_name not in video_faces:
        video_faces[video_name] = []

    video_faces[video_name].append(os.path.join(FACES_TEST, file))


# PREDICT PER VIDEO

results = []

for video, paths in video_faces.items():
    faces = []

    for path in paths:
        img = preprocess_image(path)
        faces.append(img)

    faces = np.array(faces)

    preds = model.predict(faces, verbose=0).flatten()

    # Average prediction across faces
    avg_prob = np.mean(preds)   # probability of FAKE

    # Label based on threshold
    if avg_prob > 0.5:
        label = "Fake"
    else:
        label = "Real"

    # probability = probability of FAKE (no inversion)
    results.append([video + ".mp4", label, avg_prob])


# SAVE CSV

df = pd.DataFrame(results, columns=["video_name", "output", "probability"])
df.to_csv(OUTPUT_CSV, index=False)

print("Predictions saved to:", OUTPUT_CSV)