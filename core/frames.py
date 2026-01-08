import cv2
import os

video_path = "/home/intern-tech/Downloads/WhatsApp Video 2025-07-30 at 1.05.11 PM.mp4"
frames_folder = "demo_images"
os.makedirs(frames_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(f"{frames_folder}/frame_{count:05d}.jpg", frame)
    count += 1

cap.release()
print(f"Extracted {count} frames.")
