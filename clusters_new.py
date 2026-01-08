# import os
# import csv
# import time
# import cv2
# import h5py
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # ============================================================
# # CONFIGURATION
# # ============================================================
# CORRECT_VIDEO = "/home/intern-tech/Downloads/correct_train.mp4"
# INCORRECT_VIDEO = "/home/intern-tech/Downloads/incorrect_train.mp4"

# OUTPUT_FOLDER = "./cluster_output_video_pipeline"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# FRAMES_CORRECT = os.path.join(OUTPUT_FOLDER, "frames_correct")
# FRAMES_INCORRECT = os.path.join(OUTPUT_FOLDER, "frames_incorrect")
# CSV_PATH = os.path.join(OUTPUT_FOLDER, "cluster_frame_data.csv")
# H5_PATH = os.path.join(OUTPUT_FOLDER, "cluster_frame_data.h5")
# MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "clusters_merged.obj")
# SUMMARY_PATH = os.path.join(OUTPUT_FOLDER, "summary.txt")

# YOLO_MODEL = "yolov8n-pose.pt"
# RADIUS_PX = 10.0
# CONF_THR = 0.5
# TARGET_FPS = 25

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
# # UTILITIES
# # ============================================================
# def ensure_dir(path):
#     os.makedirs(path, exist_ok=True)

# def extract_frames(video_path, out_dir, target_fps=25):
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print(f"[ERROR] Could not open video: {video_path}")
#         return 0
#     video_fps = cap.get(cv2.CAP_PROP_FPS)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     stride = max(1, int(round(video_fps / target_fps)))
#     ensure_dir(out_dir)

#     count, saved = 0, 0
#     pbar = tqdm(total=total_frames, desc=f"Extracting {os.path.basename(video_path)}", unit="frame")
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         if count % stride == 0:
#             frame_name = os.path.join(out_dir, f"frame_{saved:06d}.jpg")
#             cv2.imwrite(frame_name, frame)
#             saved += 1
#         count += 1
#         pbar.update(1)
#     pbar.close()
#     cap.release()
#     print(f"[INFO] {saved} frames saved → {out_dir}")
#     return saved

# def project_vertices_perspective(vertices_xyz, cam_trans, cam_int):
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
#     means = []
#     for k in range(len(KPT_NAMES)):
#         if k in clusters:
#             mean_xyz = np.mean(clusters[k], axis=0)
#             means.extend(mean_xyz.tolist())
#         else:
#             means.extend([0.0, 0.0, 0.0])
#     return means

# def save_obj_points(path, points_xyz, colors=None):
#     with open(path, "w") as f:
#         for i, p in enumerate(points_xyz):
#             if colors is not None:
#                 r, g, b = colors[i % len(colors)]
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r/255:.3f} {g/255:.3f} {b/255:.3f}\n")
#             else:
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

# # ============================================================
# # MAIN PIPELINE
# # ============================================================
# def process_dataset():
#     start_time = time.time()
#     print("\n[STEP 1] Extracting frames...")
#     extract_frames(CORRECT_VIDEO, FRAMES_CORRECT, TARGET_FPS)
#     extract_frames(INCORRECT_VIDEO, FRAMES_INCORRECT, TARGET_FPS)

#     print("\n[STEP 2] Loading YOLO + SMPL models...")
#     yolo = YOLO(YOLO_MODEL)
#     estimator = HumanMeshEstimator()

#     header = ["frame_number", "label"]
#     for name in KPT_NAMES:
#         header += [f"yolo_{name}_x", f"yolo_{name}_y", f"yolo_{name}_conf"]
#     for name in KPT_NAMES:
#         header += [f"cluster_{name}_x", f"cluster_{name}_y", f"cluster_{name}_z"]

#     all_rows, all_cluster_xyz = [], []
#     # yolo_data, cluster_data, labels = [], []
#     yolo_data, cluster_data, labels = [], [], []

#     for label, folder in [(1, FRAMES_CORRECT), (0, FRAMES_INCORRECT)]:
#         if not os.path.exists(folder):
#             continue
#         files = sorted([f for f in os.listdir(folder) if f.endswith(".jpg")])
#         print(f"\n[STEP 3] Processing {len(files)} {'Correct' if label else 'Incorrect'} frames...")

#         for idx, fname in enumerate(tqdm(files)):
#             img_path = os.path.join(folder, fname)
#             img = cv2.imread(img_path)
#             if img is None:
#                 continue

#             # YOLO
#             yres = yolo(img_path)
#             if not yres or yres[0].keypoints is None or len(yres[0].keypoints.data) == 0:
#                 continue
#             kpts = yres[0].keypoints.data[0].cpu().numpy()

#             # SMPL
#             result = estimator.run_single_image(img_path)
#             if result is None:
#                 continue
#             verts = result["vertices"].detach().cpu().numpy().squeeze()
#             cam_t = result["cam_trans"].numpy().reshape(-1)
#             cam_int = np.asarray(result["cam_int"])

#             # Clustering
#             clusters = cluster_vertices(verts, cam_t, cam_int, kpts, CONF_THR, RADIUS_PX)
#             mean_feats = cluster_mean_features(clusters)

#             # Merge all cluster vertices for this frame
#             merged_frame_points = np.concatenate(list(clusters.values()), axis=0) if len(clusters) > 0 else np.zeros((0, 3))

#             # Save per-frame OBJ
#             frame_obj_dir = os.path.join(folder, "objs")
#             ensure_dir(frame_obj_dir)
#             frame_obj_path = os.path.join(frame_obj_dir, f"{fname[:-4]}.obj")
#             save_obj_points(frame_obj_path, merged_frame_points)

#             # Save overlay
#             vis = img.copy()
#             for k, (x, y, c) in enumerate(kpts):
#                 if c >= CONF_THR:
#                     color = PALETTE[k]
#                     cv2.circle(vis, (int(x), int(y)), 4, color, -1)
#                     if k in clusters:
#                         proj_xy, _ = project_vertices_perspective(clusters[k], cam_t, cam_int)
#                         for (u, v) in proj_xy.astype(int):
#                             if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
#                                 cv2.circle(vis, (u, v), 1, color, -1)
#             overlay_path = os.path.join(folder, f"{fname[:-4]}_overlay.png")
#             cv2.imwrite(overlay_path, vis)

#             # CSV + memory accumulation
#             row = [fname, label]
#             for (x, y, c) in kpts:
#                 row += [float(x), float(y), float(c)]
#             row += mean_feats
#             all_rows.append(row)
#             all_cluster_xyz.append(merged_frame_points)

#             # For .h5
#             yolo_data.append(kpts)
#             cluster_data.append(mean_feats)
#             labels.append(label)

#     # Save CSV
#     pd.DataFrame(all_rows, columns=header).to_csv(CSV_PATH, index=False)
#     print(f"[INFO] CSV saved → {CSV_PATH}")

#     # Save merged OBJ
#     if all_cluster_xyz:
#         merged = np.concatenate(all_cluster_xyz, axis=0)
#         save_obj_points(MERGED_OBJ_PATH, merged)
#         print(f"[INFO] Merged OBJ saved → {MERGED_OBJ_PATH}")

#     # Save H5
#     print("[STEP 4] Writing H5 file...")
#     with h5py.File(H5_PATH, "w") as f:
#         f.create_dataset("yolo_keypoints", data=np.array(yolo_data), compression="gzip")
#         f.create_dataset("cluster_features", data=np.array(cluster_data), compression="gzip")
#         f.create_dataset("labels", data=np.array(labels), compression="gzip")
#     print(f"[INFO] H5 dataset saved → {H5_PATH}")

#     # Summary
#     total_time = time.time() - start_time
#     with open(SUMMARY_PATH, "w") as f:
#         f.write("========== CLUSTER VIDEO PIPELINE SUMMARY ==========\n")
#         f.write(f"Total Frames Processed : {len(all_rows)}\n")
#         f.write(f"Output CSV             : {CSV_PATH}\n")
#         f.write(f"Output H5              : {H5_PATH}\n")
#         f.write(f"Merged OBJ             : {MERGED_OBJ_PATH}\n")
#         f.write(f"Cluster Radius (px)    : {RADIUS_PX}\n")
#         f.write(f"Confidence Threshold    : {CONF_THR}\n")
#         f.write(f"Frames Correct          : {len(os.listdir(FRAMES_CORRECT)) if os.path.exists(FRAMES_CORRECT) else 0}\n")
#         f.write(f"Frames Incorrect        : {len(os.listdir(FRAMES_INCORRECT)) if os.path.exists(FRAMES_INCORRECT) else 0}\n")
#         f.write(f"Total Time (minutes)    : {total_time/60:.2f}\n")
#         f.write("===================================================\n")

#     print(f"[INFO] Summary written → {SUMMARY_PATH}")
#     print("\n✅ Pipeline complete!\n")

# # ============================================================
# # ENTRY POINT
# # ============================================================
# if __name__ == "__main__":
#     process_dataset()









############################# multiple exercises #####################################










import os
import csv
import time
import cv2
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator

# ============================================================
# CONFIGURATION
# ============================================================
CORRECT_DIR = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/correct_videos"
INCORRECT_DIR = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/incorrect_videos"

OUTPUT_FOLDER = "./cluster_output_video_pipeline"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CSV_PATH = os.path.join(OUTPUT_FOLDER, "cluster_frame_data.csv")
H5_PATH = os.path.join(OUTPUT_FOLDER, "cluster_frame_data.h5")
MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "clusters_merged.obj")
SUMMARY_PATH = os.path.join(OUTPUT_FOLDER, "summary.txt")

YOLO_MODEL = "yolov8n-pose.pt"
RADIUS_PX = 10.0
CONF_THR = 0.5
TARGET_FPS = 25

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
# UTILITIES
# ============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def extract_frames(video_path, out_dir, target_fps=25):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return 0
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(video_fps / target_fps)))
    ensure_dir(out_dir)

    count, saved = 0, 0
    pbar = tqdm(total=total_frames, desc=f"Extracting {os.path.basename(video_path)}", unit="frame")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % stride == 0:
            frame_name = os.path.join(out_dir, f"frame_{saved:06d}.jpg")
            cv2.imwrite(frame_name, frame)
            saved += 1
        count += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    print(f"[INFO] {saved} frames saved → {out_dir}")
    return saved

def project_vertices_perspective(vertices_xyz, cam_trans, cam_int):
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
    means = []
    for k in range(len(KPT_NAMES)):
        if k in clusters:
            mean_xyz = np.mean(clusters[k], axis=0)
            means.extend(mean_xyz.tolist())
        else:
            means.extend([0.0, 0.0, 0.0])
    return means

def save_obj_points(path, points_xyz, colors=None):
    with open(path, "w") as f:
        for i, p in enumerate(points_xyz):
            if colors is not None:
                r, g, b = colors[i % len(colors)]
                f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r/255:.3f} {g/255:.3f} {b/255:.3f}\n")
            else:
                f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

# ============================================================
# MAIN PIPELINE
# ============================================================
def process_dataset():
    start_time = time.time()
    print("\n[STEP 1] Scanning all videos...")

    video_sets = []
    for label, directory in [(1, CORRECT_DIR), (0, INCORRECT_DIR)]:
        if not os.path.exists(directory):
            continue
        for fname in sorted(os.listdir(directory)):
            if fname.endswith(".mp4"):
                exercise = os.path.splitext(fname)[0]
                video_path = os.path.join(directory, fname)
                frame_dir = os.path.join(OUTPUT_FOLDER, f"frames_{'correct' if label else 'incorrect'}_{exercise}")
                video_sets.append((label, exercise, video_path, frame_dir))

    print(f"[INFO] Found {len(video_sets)} videos total ({len([v for v in video_sets if v[0]==1])} correct, {len([v for v in video_sets if v[0]==0])} incorrect)")

    print("\n[STEP 2] Loading YOLO + SMPL models...")
    yolo = YOLO(YOLO_MODEL)
    estimator = HumanMeshEstimator()

    header = ["frame_number", "label", "exercise_name"]
    for name in KPT_NAMES:
        header += [f"yolo_{name}_x", f"yolo_{name}_y", f"yolo_{name}_conf"]
    for name in KPT_NAMES:
        header += [f"cluster_{name}_x", f"cluster_{name}_y", f"cluster_{name}_z"]

    all_rows, all_cluster_xyz = [], []
    yolo_data, cluster_data, labels, exercise_names = [], [], [], []

    for label, exercise, video_path, frame_dir in video_sets:
        print(f"\n[PROCESSING] {exercise} ({'Correct' if label else 'Incorrect'})")
        extract_frames(video_path, frame_dir, TARGET_FPS)

        files = sorted([f for f in os.listdir(frame_dir) if f.endswith(".jpg")])
        for idx, fname in enumerate(tqdm(files, desc=f"Processing {exercise}")):
            img_path = os.path.join(frame_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue

            yres = yolo(img_path)
            if not yres or yres[0].keypoints is None or len(yres[0].keypoints.data) == 0:
                continue
            kpts = yres[0].keypoints.data[0].cpu().numpy()

            result = estimator.run_single_image(img_path)
            if result is None:
                continue
            verts = result["vertices"].detach().cpu().numpy().squeeze()
            cam_t = result["cam_trans"].numpy().reshape(-1)
            cam_int = np.asarray(result["cam_int"])

            clusters = cluster_vertices(verts, cam_t, cam_int, kpts, CONF_THR, RADIUS_PX)
            mean_feats = cluster_mean_features(clusters)
            merged_frame_points = np.concatenate(list(clusters.values()), axis=0) if len(clusters) > 0 else np.zeros((0, 3))

            frame_obj_dir = os.path.join(frame_dir, "objs")
            ensure_dir(frame_obj_dir)
            save_obj_points(os.path.join(frame_obj_dir, f"{fname[:-4]}.obj"), merged_frame_points)

            vis = img.copy()
            for k, (x, y, c) in enumerate(kpts):
                if c >= CONF_THR:
                    color = PALETTE[k]
                    cv2.circle(vis, (int(x), int(y)), 4, color, -1)
                    if k in clusters:
                        proj_xy, _ = project_vertices_perspective(clusters[k], cam_t, cam_int)
                        for (u, v) in proj_xy.astype(int):
                            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                                cv2.circle(vis, (u, v), 1, color, -1)
            cv2.imwrite(os.path.join(frame_dir, f"{fname[:-4]}_overlay.png"), vis)

            row = [fname, label, exercise]
            for (x, y, c) in kpts:
                row += [float(x), float(y), float(c)]
            row += mean_feats
            all_rows.append(row)
            all_cluster_xyz.append(merged_frame_points)

            yolo_data.append(kpts)
            cluster_data.append(mean_feats)
            labels.append(label)
            exercise_names.append(exercise)

    # Save CSV
    pd.DataFrame(all_rows, columns=header).to_csv(CSV_PATH, index=False)
    print(f"[INFO] CSV saved → {CSV_PATH}")

    # Save merged OBJ
    if all_cluster_xyz:
        merged = np.concatenate(all_cluster_xyz, axis=0)
        save_obj_points(MERGED_OBJ_PATH, merged)
        print(f"[INFO] Merged OBJ saved → {MERGED_OBJ_PATH}")

    # Save H5 with exercise names
    print("[STEP 4] Writing H5 file...")
    with h5py.File(H5_PATH, "w") as f:
        f.create_dataset("yolo_keypoints", data=np.array(yolo_data), compression="gzip")
        f.create_dataset("cluster_features", data=np.array(cluster_data), compression="gzip")
        f.create_dataset("labels", data=np.array(labels), compression="gzip")
        f.create_dataset("exercise_names", data=np.string_(exercise_names))
    print(f"[INFO] H5 dataset saved → {H5_PATH}")

    total_time = time.time() - start_time
    with open(SUMMARY_PATH, "w") as f:
        f.write("========== CLUSTER VIDEO PIPELINE SUMMARY ==========\n")
        f.write(f"Total Frames Processed : {len(all_rows)}\n")
        f.write(f"Total Videos            : {len(video_sets)}\n")
        f.write(f"Output CSV             : {CSV_PATH}\n")
        f.write(f"Output H5              : {H5_PATH}\n")
        f.write(f"Merged OBJ             : {MERGED_OBJ_PATH}\n")
        f.write(f"Cluster Radius (px)    : {RADIUS_PX}\n")
        f.write(f"Confidence Threshold   : {CONF_THR}\n")
        f.write(f"Total Time (minutes)   : {total_time/60:.2f}\n")
        f.write("===================================================\n")

    print(f"[INFO] Summary written → {SUMMARY_PATH}")
    print("\n✅ Pipeline complete!\n")

# ============================================================
if __name__ == "__main__":
    process_dataset()
