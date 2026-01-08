import cv2
import os

# -----------------------------
# CONFIGURATION
# -----------------------------
VIDEO_PATHS = [
    "/home/intern-tech/Downloads/db_chestpress_frontview.mp4",
]
OUTPUT_FOLDER = "./extracted_frames_new"
FRAME_PREFIX = "frame"
EXTENSION = "jpg"

FPS_SAVE = 25   # save ALL frames (25 FPS typical)

# -----------------------------
# CREATE OUTPUT FOLDER
# -----------------------------
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ----------------------------------------------------------------
# GLOBAL FRAME COUNTER (continuous across all videos)
# ----------------------------------------------------------------
global_frame_id = 0

# -----------------------------
# PROCESS EACH VIDEO
# -----------------------------
for video_path in VIDEO_PATHS:

    print(f"\n====================================")
    print(f"▶ Processing Video: {video_path}")
    print(f"▶ Saving frames to: {OUTPUT_FOLDER}")
    print("====================================\n")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Error: Could not open: {video_path}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps}")

    # Save every frame → interval = 1
    frame_interval = 1  

    frame_count = 0

    # -----------------------------
    # FRAME EXTRACTION LOOP
    # -----------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            filename = f"{FRAME_PREFIX}_{global_frame_id:05d}.{EXTENSION}"
            save_path = os.path.join(OUTPUT_FOLDER, filename)
            cv2.imwrite(save_path, frame)
            print("Saved:", save_path)
            global_frame_id += 1

        frame_count += 1

    cap.release()

print("\n================================================")
print(f"✅ All videos processed!")
print(f"📸 Total frames saved: {global_frame_id}")
print(f"📁 Output folder: {OUTPUT_FOLDER}")
print("================================================\n")
