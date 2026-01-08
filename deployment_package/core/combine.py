import cv2
import os

frames_folder = "output_images"
video_out = "output_video_new.mp4"

frame_files = sorted([f for f in os.listdir(frames_folder) if f.endswith('.jpg')])
frame0 = cv2.imread(os.path.join(frames_folder, frame_files[0]))
height, width, _ = frame0.shape

out = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*'mp4v'), 30, (width, height))

for f in frame_files:
    img = cv2.imread(os.path.join(frames_folder, f))
    out.write(img)

out.release()
print("Video saved:", video_out)
