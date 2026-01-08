
# import os
# import cv2
# import csv
# import json
# import argparse
# import numpy as np
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # ----------------------------
# # COCO keypoints and skeleton
# # ----------------------------
# KPT_NAMES = [
#     'nose','left_eye','right_eye','left_ear','right_ear',
#     'left_shoulder','right_shoulder','left_elbow','right_elbow',
#     'left_wrist','right_wrist','left_hip','right_hip',
#     'left_knee','right_knee','left_ankle','right_ankle'
# ]

# SKELETON = [
#     [16,14],[14,12],[17,15],[15,13],[12,13],
#     [6,12],[7,13],[6,7],[6,8],[7,9],
#     [8,10],[9,11],[2,3],[1,2],[1,3],
#     [2,4],[3,5],[4,6],[5,7]
# ]
# SKELETON = [(a-1, b-1) for a,b in SKELETON]

# PALETTE = [
#     (255, 99, 71),(135,206,235),(60,179,113),(238,130,238),(255,215,0),
#     (255,165,0),(64,224,208),(123,104,238),(220,20,60),(50,205,50),
#     (30,144,255),(255,105,180),(154,205,50),(0,191,255),
#     (199,21,133),(205,133,63),(176,196,222)
# ]

# # ----------------------------
# # Utilities
# # ----------------------------
# def project_vertices_perspective(vertices_xyz, cam_trans, cam_int):
#     """Project SMPL vertices to pixel coordinates."""
#     vertices_xyz = np.asarray(vertices_xyz).reshape(-1, 3)
#     cam_trans = np.asarray(cam_trans).reshape(3)
#     cam_int = np.asarray(cam_int).reshape(3, 3)

#     V = vertices_xyz + cam_trans
#     Z = V[:, 2]
#     valid = Z > 1e-6
#     Vproj = V @ cam_int.T
#     xy = np.zeros((len(V), 2), dtype=np.float32)
#     xy[valid, 0] = Vproj[valid, 0] / Z[valid]
#     xy[valid, 1] = Vproj[valid, 1] / Z[valid]
#     return xy, valid


# def draw_skeleton(img, kpts, conf_thr):
#     out = img.copy()
#     for i, j in SKELETON:
#         if 0 <= i < 17 and 0 <= j < 17:
#             xi, yi, ci = kpts[i]
#             xj, yj, cj = kpts[j]
#             if ci >= conf_thr and cj >= conf_thr:
#                 cv2.line(out, (int(xi), int(yi)), (int(xj), int(yj)), (255, 255, 255), 2, cv2.LINE_AA)
#     for k, (x, y, c) in enumerate(kpts):
#         if c >= conf_thr:
#             cv2.circle(out, (int(x), int(y)), 4, PALETTE[k], -1, cv2.LINE_AA)
#     return out


# def put_legend(img, used_kpts):
#     out = img.copy()
#     x0, y0 = 15, 20
#     for idx in used_kpts:
#         color = PALETTE[idx]
#         name = KPT_NAMES[idx]
#         cv2.circle(out, (x0, y0), 7, color, -1)
#         cv2.putText(out, f"{idx:02d}:{name}", (x0 + 15, y0 + 6),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
#         y0 += 18
#     return out


# def save_obj_points(path, points_xyz, colors_rgb=None, group_name=None):
#     with open(path, "w") as f:
#         f.write("# Clustered SMPL vertices\n")
#         if group_name:
#             f.write(f"g {group_name}\n")
#         for p in points_xyz:
#             if colors_rgb:
#                 r, g, b = colors_rgb
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} # {r},{g},{b}\n")
#             else:
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


# # ----------------------------
# # Main Pipeline
# # ----------------------------
# def main():
#     ap = argparse.ArgumentParser(description="Cluster SMPL vertices near YOLO keypoints (non-overlapping).")
#     ap.add_argument("--image", required=True)
#     ap.add_argument("--out_dir", default="./cluster_output")
#     ap.add_argument("--radius_px", type=float, default=25.0)
#     ap.add_argument("--kpt_thr", type=float, default=0.5)
#     ap.add_argument("--yolo_weights", default="yolov8n-pose.pt")
#     ap.add_argument("--save_all_obj", action="store_true")
#     args = ap.parse_args()

#     os.makedirs(args.out_dir, exist_ok=True)
#     img_bgr = cv2.imread(args.image)
#     if img_bgr is None:
#         raise FileNotFoundError(f"Cannot open {args.image}")
#     img_h, img_w = img_bgr.shape[:2]

#     # --- YOLO pose ---
#     print("[INFO] Running YOLO pose detection...")
#     yolo = YOLO(args.yolo_weights)
#     yres = yolo(args.image)
#     if not yres or yres[0].keypoints is None or len(yres[0].keypoints.data) == 0:
#         raise RuntimeError("No keypoints found.")
#     kpts = yres[0].keypoints.data[0].cpu().numpy()
#     print("[INFO] YOLO keypoints detected.")

#     # --- SMPL mesh ---
#     print("[INFO] Running SMPL mesh estimation...")
#     estimator = HumanMeshEstimator()
#     result = estimator.run_single_image(args.image)
#     if result is None:
#         raise RuntimeError("No SMPL output found.")
#     verts = result["vertices"].detach().cpu().numpy().squeeze()
#     cam_t = result["cam_trans"].numpy().reshape(-1)
#     cam_int = np.asarray(result["cam_int"])
#     rendered = result["rendered_img"]

#     # --- Projection ---
#     proj_xy, valid_mask = project_vertices_perspective(verts, cam_t, cam_int)
#     total_valid = np.sum(valid_mask)
#     print(f"[INFO] Projected {total_valid} valid vertices (out of {len(verts)}).")

#     # --- Cluster Formation ---
#     R = args.radius_px
#     px, py = proj_xy[:, 0], proj_xy[:, 1]
#     clusters, clusters_xyz, used_kpts = {}, {}, []
#     used_mask = np.zeros(len(verts), dtype=bool)

#     for k, (x, y, c) in enumerate(kpts):
#         if c < args.kpt_thr or x <= 0 or y <= 0:
#             continue
#         dx, dy = px - x, py - y
#         dist2 = dx**2 + dy**2
#         sel = (dist2 <= R**2) & valid_mask & (~used_mask)
#         idxs = np.where(sel)[0]
#         if len(idxs) == 0:
#             continue
#         clusters[k] = idxs.tolist()
#         clusters_xyz[k] = verts[idxs]
#         used_kpts.append(k)
#         used_mask[idxs] = True  # prevent reuse

#     # --- Visualization ---
#     overlay = draw_skeleton(img_bgr, kpts, args.kpt_thr)
#     for k in used_kpts:
#         color = PALETTE[k]
#         pts = proj_xy[clusters[k]].astype(int)
#         for (u, v) in pts:
#             if 0 <= u < img_w and 0 <= v < img_h:
#                 cv2.circle(overlay, (u, v), 1, color, -1)
#         x, y, _ = kpts[k]
#         cv2.circle(overlay, (int(x), int(y)), int(R), color, 1, cv2.LINE_AA)
#     overlay = put_legend(overlay, used_kpts)
#     cv2.imwrite(os.path.join(args.out_dir, "overlay_clusters.png"), overlay)

#     vis = np.concatenate([img_bgr, overlay], axis=1)
#     cv2.imwrite(os.path.join(args.out_dir, "compare_side_by_side.png"), vis)

#     # --- Save OBJ + CSV ---
#     idx_csv = os.path.join(args.out_dir, "cluster_indices.csv")
#     with open(idx_csv, "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow(["kpt_index", "kpt_name", "count", "vertex_indices"])
#         for k in used_kpts:
#             w.writerow([k, KPT_NAMES[k], len(clusters[k]), json.dumps(clusters[k])])
#             save_obj_points(
#                 os.path.join(args.out_dir, f"cluster_kpt_{k:02d}_{KPT_NAMES[k]}.obj"),
#                 clusters_xyz[k],
#                 colors_rgb=PALETTE[k],
#                 group_name=f"kpt_{k:02d}_{KPT_NAMES[k]}"
#             )

#     if args.save_all_obj:
#         all_xyz = np.concatenate([clusters_xyz[k] for k in used_kpts], axis=0)
#         save_obj_points(os.path.join(args.out_dir, "clusters.obj"), all_xyz)
#         print("[INFO] Saved merged clusters.obj")

#     # --- Summary ---
#     print("\n[SUMMARY]")
#     total_sum = 0
#     for k in used_kpts:
#         count = len(clusters[k])
#         total_sum += count
#         print(f" - {k:02d} {KPT_NAMES[k]:<14}: {count:5d} vertices")
#     print(f"\n[INFO] Total clustered vertices: {total_sum} / 6890")
#     print(f"[INFO] Overlay → {os.path.join(args.out_dir, 'overlay_clusters.png')}")

# if __name__ == "__main__":
#     main()













######################### two folders ############################33








# import os
# import csv
# import time
# import json
# import cv2
# import numpy as np
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # ============================================================
# # CONFIGURATION
# # ============================================================
# BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_cluster_new"
# CORRECT_FOLDER = os.path.join(BASE_FOLDER, "correct")
# INCORRECT_FOLDER = os.path.join(BASE_FOLDER, "incorrect")
# OUTPUT_FOLDER = "./cluster_output_dataset_train_new"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# CSV_PATH = os.path.join(OUTPUT_FOLDER, "cluster_frame_data.csv")
# MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "clusters_merged.obj")

# RADIUS_PX = 10.0
# CONF_THR = 0.5
# YOLO_MODEL = "yolov8n-pose.pt"

# # ============================================================
# # CONSTANTS
# # ============================================================
# KPT_NAMES = [
#     'nose','left_eye','right_eye','left_ear','right_ear',
#     'left_shoulder','right_shoulder','left_elbow','right_elbow',
#     'left_wrist','right_wrist','left_hip','right_hip',
#     'left_knee','right_knee','left_ankle','right_ankle'
# ]

# PALETTE = [
#     (255, 99, 71),(135,206,235),(60,179,113),(238,130,238),(255,215,0),
#     (255,165,0),(64,224,208),(123,104,238),(220,20,60),(50,205,50),
#     (30,144,255),(255,105,180),(154,205,50),(0,191,255),
#     (199,21,133),(205,133,63),(176,196,222)
# ]

# # ============================================================
# # UTILITY FUNCTIONS
# # ============================================================
# def project_vertices_perspective(vertices_xyz, cam_trans, cam_int):
#     """Project SMPL vertices into pixel space."""
#     vertices_xyz = np.asarray(vertices_xyz).reshape(-1, 3)
#     cam_trans = np.asarray(cam_trans).reshape(3)
#     cam_int = np.asarray(cam_int).reshape(3, 3)

#     V = vertices_xyz + cam_trans
#     Z = V[:, 2]
#     valid = Z > 1e-6
#     Vproj = V @ cam_int.T
#     xy = np.zeros((len(V), 2), dtype=np.float32)
#     xy[valid, 0] = Vproj[valid, 0] / Z[valid]
#     xy[valid, 1] = Vproj[valid, 1] / Z[valid]
#     return xy, valid


# def cluster_vertices(verts, cam_t, cam_int, kpts, conf_thr, radius_px):
#     """Cluster SMPL vertices around YOLO keypoints."""
#     proj_xy, valid_mask = project_vertices_perspective(verts, cam_t, cam_int)
#     px, py = proj_xy[:, 0], proj_xy[:, 1]
#     clusters = {}
#     for k, (x, y, c) in enumerate(kpts):
#         if c < conf_thr or x <= 0 or y <= 0:
#             continue
#         dx, dy = px - x, py - y
#         dist2 = dx**2 + dy**2
#         sel = (dist2 <= radius_px**2) & valid_mask
#         idxs = np.where(sel)[0]
#         if len(idxs) > 0:
#             clusters[k] = verts[idxs]
#     return clusters


# def cluster_mean_features(clusters):
#     """Compute mean (x,y,z) for each cluster, else (0,0,0)."""
#     means = []
#     for k in range(len(KPT_NAMES)):
#         if k in clusters:
#             mean_xyz = np.mean(clusters[k], axis=0)
#             means.extend(mean_xyz.tolist())
#         else:
#             means.extend([0.0, 0.0, 0.0])
#     return means


# def save_obj_points(path, points_xyz, colors_rgb=None):
#     with open(path, "w") as f:
#         f.write("# Clustered SMPL vertices\n")
#         for p in points_xyz:
#             if colors_rgb:
#                 r, g, b = colors_rgb
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} # {r},{g},{b}\n")
#             else:
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


# # ============================================================
# # MAIN PIPELINE
# # ============================================================
# def main():
#     start_time = time.time()

#     # --- Initialize models ---
#     print("[INFO] Loading YOLO + SMPL models...")
#     yolo = YOLO(YOLO_MODEL)
#     estimator = HumanMeshEstimator()

#     # --- Prepare CSV header ---
#     header = ["frame_number", "label"]
#     for name in KPT_NAMES:
#         header += [f"yolo_{name}_x", f"yolo_{name}_y", f"yolo_{name}_conf"]
#     for name in KPT_NAMES:
#         header += [f"cluster_{name}_x", f"cluster_{name}_y", f"cluster_{name}_z"]

#     all_rows, all_cluster_xyz = [], []

#     # --- Collect all images ---
#     all_images = []
#     for label, folder in [(1, CORRECT_FOLDER), (0, INCORRECT_FOLDER)]:
#         if not os.path.exists(folder):
#             print(f"[WARN] Folder not found: {folder}")
#             continue
#         files = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
#         for fname in files:
#             all_images.append((os.path.join(folder, fname), label, fname))

#     print(f"[INFO] Found {len(all_images)} total images.\n")

#     # --- Process Loop ---
#     for idx, (img_path, label, fname) in enumerate(all_images):
#         print(f"\n[{idx+1}/{len(all_images)}] Processing: {fname} ({'Correct' if label==1 else 'Incorrect'})")

#         img = cv2.imread(img_path)
#         if img is None:
#             print(f"[WARN] Could not read image {img_path}")
#             continue

#         # YOLO pose
#         yres = yolo(img_path)
#         if not yres or yres[0].keypoints is None or len(yres[0].keypoints.data) == 0:
#             print("[WARN] No YOLO keypoints found.")
#             continue
#         kpts = yres[0].keypoints.data[0].cpu().numpy()

#         # SMPL mesh
#         result = estimator.run_single_image(img_path)
#         if result is None:
#             print("[WARN] No SMPL result for this image.")
#             continue
#         verts = result["vertices"].detach().cpu().numpy().squeeze()
#         cam_t = result["cam_trans"].numpy().reshape(-1)
#         cam_int = np.asarray(result["cam_int"])

#         # Cluster near YOLO keypoints
#         clusters = cluster_vertices(verts, cam_t, cam_int, kpts, CONF_THR, RADIUS_PX)
#         mean_feats = cluster_mean_features(clusters)

#         # Collect all cluster vertices (for merged OBJ)
#         for k in clusters:
#             all_cluster_xyz.append(clusters[k])

#         # Prepare CSV row
#         row = [idx, label]
#         for (x, y, c) in kpts:
#             row += [float(x), float(y), float(c)]
#         row += mean_feats
#         all_rows.append(row)

#         # Visualization
#         vis = img.copy()
#         for k, (x, y, c) in enumerate(kpts):
#             if c >= CONF_THR:
#                 color = PALETTE[k]
#                 cv2.circle(vis, (int(x), int(y)), 3, color, -1)
#                 if k in clusters:
#                     proj_xy, _ = project_vertices_perspective(clusters[k], cam_t, cam_int)
#                     for (u, v) in proj_xy.astype(int):
#                         if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
#                             cv2.circle(vis, (u, v), 1, color, -1)
#         out_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_{'correct' if label==1 else 'incorrect'}_overlay.png")
#         cv2.imwrite(out_path, vis)

#     # --- Save CSV ---
#     with open(CSV_PATH, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header)
#         writer.writerows(all_rows)

#     # --- Save merged OBJ ---
#     if all_cluster_xyz:
#         merged = np.concatenate(all_cluster_xyz, axis=0)
#         save_obj_points(MERGED_OBJ_PATH, merged)
#         print(f"[INFO] Saved merged OBJ → {MERGED_OBJ_PATH}")

#     total_time = time.time() - start_time
#     print("\n================ SUMMARY ================")
#     print(f"Processed {len(all_rows)} images")
#     print(f"Output CSV: {CSV_PATH}")
#     print(f"Total time: {total_time:.2f}s ({total_time/60:.2f} min)")
#     print(f"Cluster radius: {RADIUS_PX}px, Conf≥{CONF_THR}")
#     print(f"CSV Columns: {len(header)}")
#     print("=========================================")


# if __name__ == "__main__":
#     main()



















######################## single folder #########################################





import os
import csv
import time
import cv2
import numpy as np
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator

# ============================================================
# CONFIGURATION
# ============================================================
BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images_new"
IMAGE_FOLDER = os.path.join(BASE_FOLDER)  # single folder of images
OUTPUT_FOLDER = "./cluster_output_dataset_unlabeled"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CSV_PATH = os.path.join(OUTPUT_FOLDER, "cluster_frame_data.csv")
MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "clusters_merged.obj")

YOLO_MODEL = "yolov8n-pose.pt"
RADIUS_PX = 10.0
CONF_THR = 0.5

# ============================================================
# CONSTANTS
# ============================================================
KPT_NAMES = [
    'nose','left_eye','right_eye','left_ear','right_ear',
    'left_shoulder','right_shoulder','left_elbow','right_elbow',
    'left_wrist','right_wrist','left_hip','right_hip',
    'left_knee','right_knee','left_ankle','right_ankle'
]

PALETTE = [
    (255, 99, 71),(135,206,235),(60,179,113),(238,130,238),(255,215,0),
    (255,165,0),(64,224,208),(123,104,238),(220,20,60),(50,205,50),
    (30,144,255),(255,105,180),(154,205,50),(0,191,255),
    (199,21,133),(205,133,63),(176,196,222)
]

# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def project_vertices_perspective(vertices_xyz, cam_trans, cam_int):
    """Project SMPL vertices into pixel space."""
    vertices_xyz = np.asarray(vertices_xyz).reshape(-1, 3)
    cam_trans = np.asarray(cam_trans).reshape(3)
    cam_int = np.asarray(cam_int).reshape(3, 3)
    V = vertices_xyz + cam_trans
    Z = V[:, 2]
    valid = Z > 1e-6
    Vproj = V @ cam_int.T
    xy = np.zeros((len(V), 2), dtype=np.float32)
    xy[valid, 0] = Vproj[valid, 0] / Z[valid]
    xy[valid, 1] = Vproj[valid, 1] / Z[valid]
    return xy, valid


def cluster_vertices(verts, cam_t, cam_int, kpts, conf_thr, radius_px):
    """Cluster SMPL vertices around YOLO keypoints."""
    proj_xy, valid_mask = project_vertices_perspective(verts, cam_t, cam_int)
    px, py = proj_xy[:, 0], proj_xy[:, 1]
    clusters = {}
    for k, (x, y, c) in enumerate(kpts):
        if c < conf_thr or x <= 0 or y <= 0:
            continue
        dx, dy = px - x, py - y
        dist2 = dx**2 + dy**2
        sel = (dist2 <= radius_px**2) & valid_mask
        idxs = np.where(sel)[0]
        if len(idxs) > 0:
            clusters[k] = verts[idxs]
    return clusters


def cluster_mean_features(clusters):
    """Compute mean (x,y,z) for each cluster, else (0,0,0)."""
    means = []
    for k in range(len(KPT_NAMES)):
        if k in clusters:
            mean_xyz = np.mean(clusters[k], axis=0)
            means.extend(mean_xyz.tolist())
        else:
            means.extend([0.0, 0.0, 0.0])
    return means


def save_obj_points(path, points_xyz):
    """Save a merged .obj with all clustered vertices."""
    with open(path, "w") as f:
        f.write("# Clustered SMPL vertices\n")
        for p in points_xyz:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    total_start = time.time()
    print("[INFO] Loading YOLO + SMPL models...")
    yolo = YOLO(YOLO_MODEL)
    estimator = HumanMeshEstimator()

    # CSV header
    header = ["frame_number", "label"]
    for name in KPT_NAMES:
        header += [f"yolo_{name}_x", f"yolo_{name}_y", f"yolo_{name}_conf"]
    for name in KPT_NAMES:
        header += [f"cluster_{name}_x", f"cluster_{name}_y", f"cluster_{name}_z"]

    all_rows, all_cluster_xyz = [], []

    # Collect images
    files = sorted([f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    total_frames = len(files)
    print(f"[INFO] Found {total_frames} images in {IMAGE_FOLDER}\n")

    if total_frames == 0:
        print("[ERROR] No images found! Exiting.")
        return

    frame_times = []

    # Process each frame
    for idx, fname in enumerate(files):
        frame_start = time.time()
        print(f"[{idx+1}/{total_frames}] Processing {fname}...")

        img_path = os.path.join(IMAGE_FOLDER, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] Could not read {fname}")
            continue

        # YOLO pose estimation
        yres = yolo(img_path)
        if not yres or yres[0].keypoints is None or len(yres[0].keypoints.data) == 0:
            print("[WARN] No keypoints detected.")
            continue
        kpts = yres[0].keypoints.data[0].cpu().numpy()

        # SMPL mesh estimation
        result = estimator.run_single_image(img_path)
        if result is None:
            print("[WARN] SMPL estimation failed.")
            continue

        verts = result["vertices"].detach().cpu().numpy().squeeze()
        cam_t = result["cam_trans"].numpy().reshape(-1)
        cam_int = np.asarray(result["cam_int"])

        # Cluster vertices
        clusters = cluster_vertices(verts, cam_t, cam_int, kpts, CONF_THR, RADIUS_PX)
        mean_feats = cluster_mean_features(clusters)

        for k in clusters:
            all_cluster_xyz.append(clusters[k])

        label = -1  # Unlabeled
        row = [idx, label]
        for (x, y, c) in kpts:
            row += [float(x), float(y), float(c)]
        row += mean_feats
        all_rows.append(row)

        # Visualization overlay
        vis = img.copy()
        for k, (x, y, c) in enumerate(kpts):
            if c >= CONF_THR:
                color = PALETTE[k]
                cv2.circle(vis, (int(x), int(y)), 3, color, -1)
                if k in clusters:
                    proj_xy, _ = project_vertices_perspective(clusters[k], cam_t, cam_int)
                    for (u, v) in proj_xy.astype(int):
                        if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                            cv2.circle(vis, (u, v), 1, color, -1)
        out_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_overlay.png")
        cv2.imwrite(out_path, vis)

        # Log per-frame time
        frame_time = time.time() - frame_start
        frame_times.append(frame_time)
        print(f"   ↳ Frame time: {frame_time:.2f}s")

    # Save CSV
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(all_rows)

    # Save merged OBJ
    if all_cluster_xyz:
        merged = np.concatenate(all_cluster_xyz, axis=0)
        save_obj_points(MERGED_OBJ_PATH, merged)
        print(f"[INFO] Saved merged OBJ → {MERGED_OBJ_PATH}")

    # =============================
    # PERFORMANCE SUMMARY
    # =============================
    total_end = time.time()
    total_time = total_end - total_start
    avg_frame_time = np.mean(frame_times) if frame_times else 0
    fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
    frames_per_min = (60.0 / avg_frame_time) if avg_frame_time > 0 else 0

    print("\n=========== SUMMARY ===========")
    print(f"Total Frames Processed: {len(all_rows)} / {total_frames}")
    print(f"Cluster Radius: {RADIUS_PX}px | Confidence ≥ {CONF_THR}")
    print(f"Average Time per Frame: {avg_frame_time:.2f}s ({fps:.2f} FPS)")
    print(f"Frames per Minute: {frames_per_min:.2f}")
    print(f"Total Time: {total_time:.2f}s ({total_time/60:.2f} min)")
    print(f"CSV Path: {CSV_PATH}")
    print("===============================")


if __name__ == "__main__":
    main()
