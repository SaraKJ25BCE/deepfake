import cv2 as cv
capture = cv.VideoCapture("Videos/vid.mp4")

total_frames = int(capture.get(cv.CAP_PROP_FRAME_COUNT))

# 10 evenly spaced indices
save_indices = set(np.linspace(0, total_frames - 1, 10, dtype=int))

current_frame = 0
saved_count = 0

while True:
    isTrue, frame = capture.read()

    if not isTrue:
        break
    
    cv.imshow("Video", frame)
    if cv.waitKey(20) & 0xFF==ord('d'):
        break

    if current_frame in save_indices:
        cv.imwrite(f"frames/frame_{saved_count}.jpg", frame)
        saved_count += 1

    current_frame += 1

capture.release()
cv.destroyAllWindows()

cv.waitKey(0)