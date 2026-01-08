import os
import cv2
import json
import base64
import asyncio
import numpy as np
import torch
import websockets
from concurrent.futures import ThreadPoolExecutor
from mesh_estimator import HumanMeshEstimator

# =====================================================
# CONFIG
# =====================================================
HOST = "0.0.0.0"
PORT = 8765

OUTPUT_DIR = "./smpl_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_WORKERS = 2   # GPU-safe threads

# =====================================================
# INITIALIZE SMPL MODEL (ONCE)
# =====================================================
print("Initializing SMPL model...")
estimator = HumanMeshEstimator()
estimator.model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
estimator.model.to(device)
print(f"SMPL running on {device}")

executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

# =====================================================
# SMPL WORKER FUNCTION (THREAD SAFE)
# =====================================================
def run_smpl(frame, bbox, meta):
    try:
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]

        # Clamp bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            print("Empty crop, skipping")
            return

        # Optional resize (recommended)
        crop = cv2.resize(crop, (224, 224))

        # CameraHMR expects image path
        temp_path = f"/tmp/frame_{meta['camera_id']}_{meta['entry_index']}.jpg"
        cv2.imwrite(temp_path, crop)

        with torch.no_grad():
            result = estimator.run_single_image(temp_path)

        if result is None:
            print("No SMPL detected")
            return

        vertices = result["vertices"][0].cpu().numpy()

        out_path = os.path.join(
            OUTPUT_DIR,
            f"cam{meta['camera_id']}_entry{meta['entry_index']}.obj"
        )

        with open(out_path, "w") as f:
            for v in vertices:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")

        print(f"✓ SMPL saved → {out_path}")

    except Exception as e:
        print("SMPL error:", e)

# =====================================================
# WEBSOCKET FRAME RECEIVER
# =====================================================
async def receive_frames(websocket):
    print("Client connected")

    async for message in websocket:
        try:
            data = json.loads(message)

            frame_b64 = data.get("frame")
            bbox = data.get("bbox")

            if frame_b64 is None or bbox is None:
                print("Missing frame or bbox")
                continue

            # Fix base64 padding
            frame_b64 += "=" * (-len(frame_b64) % 4)

            jpg = base64.b64decode(frame_b64)
            np_arr = np.frombuffer(jpg, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                print("Frame decode failed")
                continue

            meta = {
                "camera_id": data.get("camera_id", -1),
                "entry_index": data.get("entry_index", -1),
            }

            # Submit SMPL job
            asyncio.get_event_loop().run_in_executor(
                executor,
                run_smpl,
                frame.copy(),
                bbox,
                meta
            )

            # Optional visualization
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.imshow("Received Frame", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

        except Exception as e:
            print("WebSocket error:", e)

# =====================================================
# MAIN
# =====================================================
async def main():
    async with websockets.serve(
        receive_frames,
        HOST,
        PORT,
        max_size=None
    ):
        print(f"🚀 WebSocket SMPL server running on {HOST}:{PORT}")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
