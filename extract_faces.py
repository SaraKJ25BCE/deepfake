import cv2 as cv
import numpy as np
import os
from mtcnn.mtcnn import MTCNN

BASE_PATH = "/data"

TRAIN_DIR = BASE_PATH + "/train"
TEST_DIR = BASE_PATH + "/test"

FACES_TRAIN = "/faces/train"
FACES_TEST = "/faces/test"

IMG_SIZE = 224
FRAMES_PER_VIDEO = 8

detector = MTCNN()

def process_video(video_path, save_dir, video_name):
    cap = cv.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Cannot open: {video_name}")
        return

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print(f"No frames: {video_name}")
        cap.release()
        return

    indices = np.linspace(0, total_frames - 1, FRAMES_PER_VIDEO, dtype=int)

    current = 0
    count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if current in indices:
                try:
                    if frame is None:
                        current += 1
                        continue

                    frame = cv.resize(frame, (640, 480))
                    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

                    detections = detector.detect_faces(rgb)

                    if not detections:
                        current += 1
                        continue

                    for det in detections:
                        x, y, w, h = det['box']

                        if w <= 0 or h <= 0:
                            continue

                        x, y = max(0, x), max(0, y)

                        face = rgb[y:y+h, x:x+w]

                        if face.size == 0:
                            continue

                        face = cv.resize(face, (IMG_SIZE, IMG_SIZE))

                        filename = f"{video_name}_{count}.jpg"
                        path = os.path.join(save_dir, filename)

                        cv.imwrite(path, cv.cvtColor(face, cv.COLOR_RGB2BGR))
                        count += 1

                except Exception as e:
                    print(f"Skipping frame in {video_name}: {e}")

            current += 1

    except Exception as e:
        print(f"Skipping video {video_name}: {e}")

    cap.release()
    print(f"{video_name} -> saved {count} faces")


# TRAIN
for label in ["real", "fake"]:
    folder = os.path.join(TRAIN_DIR, label)

    for video in os.listdir(folder):
        process_video(
            os.path.join(folder, video),
            FACES_TRAIN + f"/{label}",
            os.path.splitext(video)[0]
        )

# TEST
for video in os.listdir(TEST_DIR):
    process_video(
        os.path.join(TEST_DIR, video),
        FACES_TEST,
        os.path.splitext(video)[0]
    )