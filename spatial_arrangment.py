#!/usr/bin/env python3
"""
spatial_arrangement_patterned.py
---------------------------------
Visualize the SMPL mesh (spatial structure) by subsampling vertices
in a defined pattern (e.g., 0, 2, 4, 6...).

Inputs:
  • IMAGE_PATH - RGB frame
  • JSON_PATH  - Reference JSON
Outputs:
  • OBJ file (reduced vertices)
  • Overlay visualization
  • Vertex count summary
"""

import os
import json
import time
import cv2
import numpy as np
from mesh_estimator import HumanMeshEstimator

# ============================================================
# CONFIGURATION
# ============================================================
IMAGE_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images_new"
JSON_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/your_file_oddpattern.json"
OUTPUT_DIR = "./smpl_pattern_output"

# Pattern step: 2 means skip every alternate vertex (0, 2, 4, 6, ...)
STEP = 0

os.makedirs(OUTPUT_DIR, exist_ok=True)
OBJ_PATH = os.path.join(OUTPUT_DIR, "smpl_pattern_vertices.obj")
OVERLAY_PATH = os.path.join(OUTPUT_DIR, "smpl_pattern_overlay.png")

# ============================================================
# FUNCTIONS
# ============================================================
def project_vertices(vertices_xyz, cam_t, cam_int):
    """Project SMPL 3D vertices to 2D image coordinates."""
    V = np.asarray(vertices_xyz).reshape(-1, 3) + np.asarray(cam_t).reshape(3)
    cam_int = np.asarray(cam_int).reshape(3, 3)
    Z = V[:, 2]
    valid = Z > 1e-6
    proj = V @ cam_int.T
    xy = np.zeros((len(V), 2), dtype=np.float32)
    xy[valid, 0] = proj[valid, 0] / Z[valid]
    xy[valid, 1] = proj[valid, 1] / Z[valid]
    return xy, valid


def save_obj(path, vertices):
    """Save all sampled SMPL vertices to an OBJ file."""
    with open(path, "w") as f:
        f.write("# Patterned SMPL vertex sampling OBJ\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    print(f"[INFO] OBJ saved → {path}")


# ============================================================
# MAIN
# ============================================================
def main():
    with open(JSON_PATH, "r") as f:
        meta = json.load(f)
    print(f"[INFO] Loaded JSON from {JSON_PATH}")
    print(f"[INFO] Image reference: {meta.get('image_path', 'N/A')}")

    print("[INFO] Running SMPL estimation...")
    estimator = HumanMeshEstimator()
    t0 = time.time()
    result = estimator.run_single_image(IMAGE_PATH)
    t1 = time.time()
    print(f"[TIME] SMPL estimation completed in {t1 - t0:.2f}s")

    verts = result["vertices"].detach().cpu().numpy().squeeze()
    cam_t = result["cam_trans"].numpy().reshape(-1)
    cam_int = np.asarray(result["cam_int"])

    total_vertices = len(verts)
    sampled_verts = verts[::STEP]  # subsample pattern
    reduced_count = len(sampled_verts)

    # Save OBJ
    save_obj(OBJ_PATH, sampled_verts)

    # Overlay visualization
    img = cv2.imread(IMAGE_PATH)
    proj_xy, _ = project_vertices(sampled_verts, cam_t, cam_int)
    for (u, v) in proj_xy.astype(int):
        if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
            cv2.circle(img, (u, v), 1, (0, 255, 0), -1)
    cv2.imwrite(OVERLAY_PATH, img)

    print("\n================ SUMMARY ================")
    print(f"Original vertices: {total_vertices}")
    print(f"Sampled every {STEP}th vertex → {reduced_count} vertices")
    print(f"Reduction: {(1 - reduced_count / total_vertices) * 100:.2f}%")
    print(f"OBJ saved → {OBJ_PATH}")
    print(f"Overlay saved → {OVERLAY_PATH}")
    print("=========================================")


if __name__ == "__main__":
    main()
