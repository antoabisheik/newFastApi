import os
import cv2
import csv
import time
import signal
import queue
import threading
from datetime import datetime
import numpy as np
from ultralytics import YOLO

# =========================
# Configuration
# =========================
# RTSP camera auth
IP        = "192.168.0.113"
USERNAME  = "admin"
PASSWORD  = "admin@123"
CHANNEL   = 1      # adjust if needed
SUBTYPE   = 0      # 0=main stream, 1=sub stream (Dahua/Hikvision style)

# Processing
TARGET_FPS         = 25                    # how many frames per second to sample
CONF_THRESHOLD     = 0.35                  # YOLO bbox confidence threshold
KPT_CONF_THRESHOLD = 0.35                  # keypoint confidence threshold (for drawing lines)
SAVE_ANNOTATED     = True                  # save annotated full-frame image
MAX_QUEUE_SIZE     = 100                   # capture queue size

# Crops save options
SAVE_CROP_WITH_SKELETON = True            # save crop with skeleton lines
SAVE_PLAIN_CROPS        = False           # also save a plain crop image (no skeleton)

# Output
OUT_ROOT           = "./rtsp_yolo_output"
RAW_FRAMES_DIR     = os.path.join(OUT_ROOT, "raw_frames")
ANNOTATED_DIR      = os.path.join(OUT_ROOT, "annotated_frames")
CROPS_DIR          = os.path.join(OUT_ROOT, "person_crops")
PLAIN_CROPS_DIR    = os.path.join(OUT_ROOT, "person_crops_plain")
CSV_PATH           = os.path.join(OUT_ROOT, "crops_log.csv")

# Video save (optional off by default)
SAVE_VIDEO         = False
VIDEO_PATH         = os.path.join(OUT_ROOT, "annotated_video.mp4")
VIDEO_CODEC        = "mp4v"                # for OpenCV VideoWriter
VIDEO_FPS          = TARGET_FPS

# =========================
# Utilities
# =========================
def build_rtsp_url(username, password, ip, channel=1, subtype=0):
    # Common Dahua/Hikvision pattern. Change to your device path if different.
    return f"rtsp://{username}:{password}@{ip}:554/cam/realmonitor?channel={channel}&subtype={subtype}"

def ensure_dirs():
    dirs = [OUT_ROOT, RAW_FRAMES_DIR, CROPS_DIR]
    if SAVE_ANNOTATED:
        dirs.append(ANNOTATED_DIR)
    if SAVE_PLAIN_CROPS:
        dirs.append(PLAIN_CROPS_DIR)
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def now_ts():
    return time.time()

def ts_string():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# --- skeleton util (COCO-17 edges; 1-based indices in many refs) ---
SKELETON_EDGES = [
    (16,14), (14,12), (17,15), (15,13), (12,13),
    (6,12),  (7,13),  (6,7),   (6,8),   (7,9),
    (8,10),  (9,11),  (2,3),   (1,2),   (1,3),
    (2,4),   (3,5),   (4,6),   (5,7)
]
# convert to 0-based once
SKELETON_EDGES = [(a-1, b-1) for a,b in SKELETON_EDGES]

def draw_skeleton_lines(img, kpts_xy, kpts_conf=None, color=(0,255,0), thickness=2, conf_thr=0.35):
    """
    Draw only skeleton lines (no circles) given:
      - kpts_xy: (17,2) absolute pixel coords
      - kpts_conf: (17,) confidence or None
    """
    for i1, i2 in SKELETON_EDGES:
        if i1 >= len(kpts_xy) or i2 >= len(kpts_xy):
            continue
        x1, y1 = kpts_xy[i1]
        x2, y2 = kpts_xy[i2]
        if x1 <= 0 or y1 <= 0 or x2 <= 0 or y2 <= 0:
            continue
        if kpts_conf is not None:
            if (kpts_conf[i1] is not None and kpts_conf[i1] < conf_thr) or \
               (kpts_conf[i2] is not None and kpts_conf[i2] < conf_thr):
                continue
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness, cv2.LINE_AA)

# =========================
# Global state
# =========================
stop_event = threading.Event()
frame_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)

# =========================
# Capture Thread
# =========================
def capture_thread(rtsp_url):
    print(f"🎥 Capture: opening RTSP {rtsp_url}")
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print("❌ Could not open RTSP stream.")
        stop_event.set()
        return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("✅ Capture started.")
    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Capture: failed to read frame, retrying...")
                time.sleep(0.05)
                continue
            timestamp = now_ts()
            item = (frame, timestamp)
            try:
                frame_queue.put(item, timeout=0.01)
            except queue.Full:
                # drop oldest to keep latency low
                try:
                    _ = frame_queue.get_nowait()
                    frame_queue.put(item, timeout=0.01)
                except Exception:
                    pass
    except Exception as e:
        print(f"❌ Capture thread error: {e}")
    finally:
        cap.release()
        print("🛑 Capture stopped.")

# =========================
# Processing (single thread)
# =========================
def process_loop():
    model = YOLO("yolov8n-pose.pt")   # pose model (persons)
    print("🤖 YOLO pose model loaded.")

    # CSV init
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "frame_index","timestamp","saved_raw_frame","person_id",
                "conf","x1","y1","x2","y2","saved_crop_path","saved_annotated_path"
            ])

    frame_interval = 1.0 / float(TARGET_FPS)
    last_emit = 0.0
    frame_index = 0

    # Video writer (optional)
    writer = None
    vw, vh = None, None
    if SAVE_VIDEO:
        # lazy init when we know size
        pass

    print("⚙️  Processing loop started.")
    try:
        while not stop_event.is_set():
            try:
                frame, ts = frame_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            # FPS gate
            if ts - last_emit < frame_interval:
                continue
            last_emit = ts

            # Run YOLO on this frame
            results = model.predict(
                source=frame,  # numpy array
                verbose=False,
                conf=CONF_THRESHOLD
            )
            r = results[0]

            # Prepare save paths
            raw_name = f"frame_{frame_index:06d}.jpg"
            raw_path = os.path.join(RAW_FRAMES_DIR, raw_name)
            cv2.imwrite(raw_path, frame)

            # Prepare annotated image
            annotated = frame.copy()
            saved_annotated_path = ""
            persons = []

            # Extract detections and keypoints
            xyxy = None
            confs = None
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
            # Keypoints (N,17,2) and (N,17)
            kpts_xy = None
            kpts_conf = None
            if getattr(r, "keypoints", None) is not None:
                try:
                    kpts_xy = r.keypoints.xy.cpu().numpy()          # (N,17,2)
                except Exception:
                    kpts_xy = None
                try:
                    # not always present in older versions
                    kpts_conf = r.keypoints.conf.cpu().numpy()      # (N,17)
                except Exception:
                    kpts_conf = None

            if xyxy is not None:
                for i, bb in enumerate(xyxy):
                    cf = float(confs[i]) if confs is not None else 1.0
                    x1, y1, x2, y2 = [int(v) for v in bb]
                    x1 = max(0, x1); y1 = max(0, y1)
                    x2 = min(frame.shape[1]-1, x2); y2 = min(frame.shape[0]-1, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    # Crop (we will draw skeleton on the crop)
                    crop = frame[y1:y2, x1:x2].copy()

                    # Get this person's keypoints (if available)
                    k_xy = kpts_xy[i] if kpts_xy is not None and i < len(kpts_xy) else None
                    k_cf = kpts_conf[i] if kpts_conf is not None and i < len(kpts_conf) else None

                    # Draw skeleton on FULL annotated frame
                    if k_xy is not None:
                        draw_skeleton_lines(
                            annotated, k_xy, k_cf,
                            color=(0,255,0), thickness=2, conf_thr=KPT_CONF_THRESHOLD
                        )

                    # Draw bbox+label on annotated full frame
                    if SAVE_ANNOTATED:
                        cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,255,0), 2)
                        cv2.putText(annotated, f"id:{i} conf:{cf:.2f}", (x1, max(y1-6, 0)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

                    # Draw skeleton on the CROP (shift coords by top-left of bbox)
                    if k_xy is not None and SAVE_CROP_WITH_SKELETON:
                        crop_kxy = k_xy.copy()
                        crop_kxy[:, 0] -= x1
                        crop_kxy[:, 1] -= y1
                        draw_skeleton_lines(
                            crop, crop_kxy, k_cf,
                            color=(0,255,0), thickness=2, conf_thr=KPT_CONF_THRESHOLD
                        )

                    # Save crop(s)
                    crop_name = f"frame_{frame_index:06d}_person_{i:02d}.jpg"
                    crop_path = os.path.join(CROPS_DIR, crop_name)
                    cv2.imwrite(crop_path, crop)

                    if SAVE_PLAIN_CROPS:
                        plain = frame[y1:y2, x1:x2]
                        plain_name = f"frame_{frame_index:06d}_person_{i:02d}_plain.jpg"
                        plain_path = os.path.join(PLAIN_CROPS_DIR, plain_name)
                        cv2.imwrite(plain_path, plain)

                    persons.append((i, cf, x1, y1, x2, y2, crop_path))

                # save annotated full-frame (optional)
                if SAVE_ANNOTATED:
                    ann_name = f"frame_{frame_index:06d}_ann.jpg"
                    saved_annotated_path = os.path.join(ANNOTATED_DIR, ann_name)
                    cv2.imwrite(saved_annotated_path, annotated)

                    # init video writer lazily
                    if SAVE_VIDEO and writer is None:
                        h, w = annotated.shape[:2]
                        vw, vh = w, h
                        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
                        writer = cv2.VideoWriter(VIDEO_PATH, fourcc, VIDEO_FPS, (vw, vh))
                    if SAVE_VIDEO and writer is not None:
                        if annotated.shape[1] != vw or annotated.shape[0] != vh:
                            annotated = cv2.resize(annotated, (vw, vh))
                        writer.write(annotated)

            # Write CSV rows (one per person; if none, write one row with blanks)
            with open(CSV_PATH, "a", newline="") as f:
                w = csv.writer(f)
                if len(persons) == 0:
                    w.writerow([frame_index, ts, raw_path, "", "", "", "", "", "", "", saved_annotated_path])
                else:
                    for pid, cf, x1, y1, x2, y2, cp in persons:
                        w.writerow([frame_index, ts, raw_path, pid, f"{cf:.4f}", x1, y1, x2, y2, cp, saved_annotated_path])

            frame_index += 1

    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        print("🛑 Processing loop stopped.")

# =========================
# Main
# =========================
def main():
    ensure_dirs()
    rtsp_url = build_rtsp_url(USERNAME, PASSWORD, IP, CHANNEL, SUBTYPE)

    # Handle Ctrl+C gracefully
    def handle_sig(sig, frm):
        print("\n🛑 Signal received, shutting down…")
        stop_event.set()
    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    t_cap = threading.Thread(target=capture_thread, args=(rtsp_url,), daemon=True)
    t_cap.start()

    # Processing in main thread (simpler shutdown)
    process_loop()

    # Join capture if still alive
    if t_cap.is_alive():
        t_cap.join(timeout=3.0)

    print("\n✅ Done.")
    print(f"• Raw frames:       {RAW_FRAMES_DIR}")
    print(f"• Person crops:     {CROPS_DIR}")
    if SAVE_PLAIN_CROPS:
        print(f"• Plain crops:      {PLAIN_CROPS_DIR}")
    if SAVE_ANNOTATED:
        print(f"• Annotated frames: {ANNOTATED_DIR}")
    print(f"• CSV log:          {CSV_PATH}")
    if SAVE_VIDEO:
        print(f"• Video:            {VIDEO_PATH}")

if __name__ == "__main__":
    main()
