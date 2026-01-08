# import os
# import time
# import pickle
# import numpy as np
# from fast_simplification import simplify
# from mesh_estimator import HumanMeshEstimator

# # ============================================================
# # CONFIGURATION
# # ============================================================
# IMAGE_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_cluster/correct/frame_000011.jpg"
# SMPL_MODEL_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/models/SMPL_NEUTRAL.pkl"
# OUTPUT_DIR = "./mesh_surface_decimation_custom_vertices"
# TARGET_VERTEX_COUNT = 5000  # 👈 set desired number of vertices here
# os.makedirs(OUTPUT_DIR, exist_ok=True)


# # ============================================================
# # HELPERS
# # ============================================================
# def save_obj(path, vertices, faces=None):
#     """Save vertices (and optional faces) to OBJ."""
#     with open(path, "w") as f:
#         f.write("# Simplified SMPL mesh\n")
#         for v in vertices:
#             f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
#         if faces is not None:
#             for tri in faces:
#                 f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
#     print(f"[SAVED] {path}")


# def load_smpl_faces(pkl_path):
#     """Load SMPL faces from pkl file."""
#     with open(pkl_path, "rb") as f:
#         data = pickle.load(f, encoding="latin1")
#     if isinstance(data, dict):
#         if "f" in data:
#             return np.array(data["f"])
#         elif "faces" in data:
#             return np.array(data["faces"])
#     raise ValueError("No face topology found in SMPL file.")


# # ============================================================
# # MAIN PIPELINE
# # ============================================================
# def main():
#     print("\n========================================")
#     print(" Surface-Preserving Mesh Decimator (Vertex Count Mode)")
#     print("========================================")

#     # Step 1: Run SMPL estimation
#     print("[INFO] Running SMPL estimation...")
#     estimator = HumanMeshEstimator()
#     t0 = time.time()
#     result = estimator.run_single_image(IMAGE_PATH)
#     t1 = time.time()
#     print(f"[TIME] SMPL estimation completed in {t1 - t0:.2f}s")

#     verts = result["vertices"]
#     if hasattr(verts, "detach"):
#         verts = verts.detach().cpu().numpy().squeeze()

#     faces = result.get("faces", None)
#     if faces is None or len(faces) == 0:
#         print("[WARN] No faces returned — loading from SMPL_NEUTRAL.pkl ...")
#         faces = load_smpl_faces(SMPL_MODEL_PATH)

#     print(f"[INFO] Original mesh: {len(verts)} vertices, {len(faces)} faces")

#     # Step 2: Compute reduction ratio automatically
#     reduction_ratio = 1.0 - (TARGET_VERTEX_COUNT / len(verts))
#     reduction_ratio = max(0.0, min(reduction_ratio, 0.99))  # Clamp safe range
#     print(f"[INFO] Target vertex count: {TARGET_VERTEX_COUNT}")
#     print(f"[INFO] Applying reduction ratio: {reduction_ratio:.4f}")

#     # Step 3: Simplify the mesh using fast_simplification
#     simp_verts, simp_faces = simplify(verts, faces, target_reduction=reduction_ratio)
#     print(f"[INFO] Simplified → {len(simp_verts)} vertices, {len(simp_faces)} faces")

#     # Step 4: Save OBJ files
#     obj_vertices = os.path.join(OUTPUT_DIR, f"simplified_vertices_{TARGET_VERTEX_COUNT}.obj")
#     obj_mesh = os.path.join(OUTPUT_DIR, f"simplified_mesh_{TARGET_VERTEX_COUNT}.obj")
#     save_obj(obj_vertices, simp_verts)
#     save_obj(obj_mesh, simp_verts, simp_faces)

#     # Step 5: Summary
#     print("\n================ SUMMARY ================")
#     print(f"Input: {IMAGE_PATH}")
#     print(f"Original → {len(verts)} vertices, {len(faces)} faces")
#     print(f"Simplified → {len(simp_verts)} vertices, {len(simp_faces)} faces")
#     print(f"Target Vertex Count: {TARGET_VERTEX_COUNT}")
#     print(f"Reduction Ratio Used: {reduction_ratio:.4f}")
#     print(f"Output Folder: {OUTPUT_DIR}")
#     print("=========================================")


# if __name__ == "__main__":
#     main()














##################### two folders #########################


# import os
# import pickle
# import json
# import csv
# import numpy as np
# import torch
# import cv2
# from scipy.spatial import cKDTree
# from fast_simplification import simplify
# from mesh_estimator import HumanMeshEstimator
# from smpl_part_seg import build_part_color_map

# # ============================================================
# # CONFIGURATION
# # ============================================================
# INPUT_DIRS = {
#     "correct": "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_cluster_new/correct",
#     "incorrect": "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_cluster_new/incorrect",
# }
# SMPL_MODEL_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/models/SMPL_NEUTRAL.pkl"
# SEG_JSON_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/models/smpl_vert_segmentation.json"

# OUTPUT_ROOT = "./batch_segmented_results_fixed_overlay_consistent"
# os.makedirs(OUTPUT_ROOT, exist_ok=True)

# TARGET_VERTEX_COUNT = 3500
# CSV_PATH = os.path.join(OUTPUT_ROOT, "frame_summary.csv")
# TRAIN_CSV_PATH = os.path.join(OUTPUT_ROOT, "frame_data_fixed3500.csv")

# FIXED_VERTICES_JSON = os.path.join(OUTPUT_ROOT, "fixed_vertices.json")
# FIXED_MESH_JSON = os.path.join(OUTPUT_ROOT, "fixed_vertices_mesh.json")

# GLOBAL_POINTS_OBJ = os.path.join(OUTPUT_ROOT, f"fixed_vertices_points_{TARGET_VERTEX_COUNT}.obj")
# GLOBAL_MESH_OBJ = os.path.join(OUTPUT_ROOT, f"fixed_vertices_mesh_{TARGET_VERTEX_COUNT}.obj")
# GLOBAL_SIMPLIFIED_VERTS_OBJ = os.path.join(OUTPUT_ROOT, f"simplified_vertices_{TARGET_VERTEX_COUNT}.obj")
# GLOBAL_SIMPLIFIED_MESH_OBJ = os.path.join(OUTPUT_ROOT, f"simplified_mesh_{TARGET_VERTEX_COUNT}.obj")

# # ============================================================
# # HELPERS
# # ============================================================
# def load_smpl_faces(pkl_path):
#     with open(pkl_path, "rb") as f:
#         data = pickle.load(f, encoding="latin1")
#     if "f" in data:
#         return np.array(data["f"], dtype=np.int32)
#     elif "faces" in data:
#         return np.array(data["faces"], dtype=np.int32)
#     raise ValueError("No face topology found in SMPL file.")

# def to_numpy_first(x):
#     if torch.is_tensor(x):
#         x = x.detach().cpu().numpy()
#     x = np.asarray(x)
#     if x.ndim == 3:
#         x = x[0]
#     return x.astype(np.float32)

# def build_original_colors_bgr(num_verts, seg_json_path):
#     with open(seg_json_path, "r") as f:
#         vert_groups = json.load(f)
#     part_names = list(vert_groups.keys())
#     color_map_bgr = build_part_color_map(part_names)
#     colors = np.zeros((num_verts, 3), dtype=np.uint8)
#     for part, ids in vert_groups.items():
#         b, g, r = color_map_bgr[part]
#         colors[np.array(ids, dtype=np.int32), :] = [b, g, r]
#     return colors

# def save_points_obj(path, vertices):
#     with open(path, "w") as f:
#         for v in vertices:
#             f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
#     print(f"[SAVED] {path}")

# def save_mesh_obj(path, vertices, faces):
#     with open(path, "w") as f:
#         for v in vertices:
#             f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
#         for tri in faces:
#             f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
#     print(f"[SAVED] {path}")

# def overlay_projection(image_path, vertices, cam_t, cam_K, colors_bgr, out_path):
#     img = cv2.imread(image_path)
#     if img is None:
#         print(f"[WARN] Cannot open image: {image_path}")
#         return
#     h, w = img.shape[:2]
#     verts = vertices.copy()
#     verts[:, 2] *= -1
#     verts_cam = verts + cam_t.reshape(1, 3)
#     proj = verts_cam @ cam_K.T
#     z = np.clip(proj[:, 2], 1e-5, None)
#     u = (proj[:, 0] / z).astype(int)
#     v = (proj[:, 1] / z).astype(int)
#     mask = (u >= 0) & (v >= 0) & (u < w) & (v < h)
#     overlay = img.copy()
#     for (x, y), color in zip(zip(u[mask], v[mask]), colors_bgr[mask]):
#         cv2.circle(overlay, (x, y), 2, tuple(int(t) for t in color.tolist()), -1)
#     blended = cv2.addWeighted(img, 0.6, overlay, 0.7, 0)
#     cv2.imwrite(out_path, blended)

# # ============================================================
# # FIXED SUBSET CREATION (SURFACE-PRESERVING)
# # ============================================================
# def create_fixed_indices_via_decimation(estimator, faces_full):
#     correct_dir = INPUT_DIRS["correct"]
#     ref_img = sorted([f for f in os.listdir(correct_dir) if f.lower().endswith((".jpg", ".png"))])[0]
#     ref_path = os.path.join(correct_dir, ref_img)
#     print(f"[INFO] Reference frame → {ref_path}")

#     result = estimator.run_single_image(ref_path)
#     verts_ref = to_numpy_first(result["vertices"])
#     reduction_ratio = 1.0 - (TARGET_VERTEX_COUNT / len(verts_ref))
#     simp_v, simp_f = simplify(verts_ref, faces_full, target_reduction=reduction_ratio)
#     save_points_obj(GLOBAL_SIMPLIFIED_VERTS_OBJ, simp_v)
#     save_mesh_obj(GLOBAL_SIMPLIFIED_MESH_OBJ, simp_v, simp_f)

#     tree = cKDTree(verts_ref)
#     _, nn_idx = tree.query(simp_v, k=1)
#     unique_idx = np.unique(nn_idx.astype(np.int32))

#     if unique_idx.size > TARGET_VERTEX_COUNT:
#         unique_idx = unique_idx[:TARGET_VERTEX_COUNT]
#     elif unique_idx.size < TARGET_VERTEX_COUNT:
#         missing = TARGET_VERTEX_COUNT - unique_idx.size
#         remaining = np.setdiff1d(np.arange(len(verts_ref)), unique_idx)
#         add = np.random.choice(remaining, missing, replace=False)
#         unique_idx = np.concatenate([unique_idx, add])

#     idx_map = {old: new for new, old in enumerate(unique_idx)}
#     mask = np.all(np.isin(faces_full, unique_idx), axis=1)
#     faces_subset = faces_full[mask]
#     remapped_faces = np.vectorize(idx_map.get)(faces_subset)

#     verts_subset = verts_ref[unique_idx]
#     save_points_obj(GLOBAL_POINTS_OBJ, verts_subset)
#     save_mesh_obj(GLOBAL_MESH_OBJ, verts_subset, remapped_faces)

#     with open(FIXED_VERTICES_JSON, "w") as f:
#         json.dump(unique_idx.tolist(), f, indent=2)
#     with open(FIXED_MESH_JSON, "w") as f:
#         json.dump({"vertices": verts_subset.tolist(), "faces": remapped_faces.tolist()}, f, indent=2)

#     print(f"[SAVED ✅] Fixed subset of {TARGET_VERTEX_COUNT} vertices created.")
#     return unique_idx

# # ============================================================
# # MAIN FRAME PROCESSING
# # ============================================================
# def process_and_generate_csv(estimator, fixed_indices):
#     print("\n[STEP 2] Processing all frames & creating labeled CSV...")
#     csv_rows = []
#     header = ["frame_number", "label"] + [f"smpl_v{i}" for i in range(len(fixed_indices))]
#     frame_id = 0

#     for label, folder in [(1, INPUT_DIRS["correct"]), (0, INPUT_DIRS["incorrect"])]:
#         for file in sorted(os.listdir(folder)):
#             if not file.lower().endswith((".jpg", ".png")):
#                 continue
#             img_path = os.path.join(folder, file)
#             result = estimator.run_single_image(img_path)
#             verts = to_numpy_first(result["vertices"])
#             pts = verts[fixed_indices]

#             csv_row = [frame_id, label] + [f"({v[0]:.6f},{v[1]:.6f},{v[2]:.6f})" for v in pts]
#             csv_rows.append(csv_row)
#             frame_id += 1
#             print(f"[{frame_id}] {file} → {len(pts)} vertices | label={label}")

#     with open(TRAIN_CSV_PATH, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header)
#         writer.writerows(csv_rows)

#     print(f"\n✅ Training CSV saved: {TRAIN_CSV_PATH}")
#     print(f"Total frames: {len(csv_rows)} rows")

# # ============================================================
# # MAIN
# # ============================================================
# def main():
#     print("\n===============================================")
#     print("Surface-Preserving Mesh Decimator → Fixed 3,500 Vertices + Training CSV")
#     print("===============================================\n")

#     estimator = HumanMeshEstimator()
#     faces_full = load_smpl_faces(SMPL_MODEL_PATH)
#     fixed_indices = create_fixed_indices_via_decimation(estimator, faces_full)
#     process_and_generate_csv(estimator, fixed_indices)

#     print("\n✅ Done — consistent 3500 vertices used for all frames.")
#     print(f"→ Output CSV: {TRAIN_CSV_PATH}")
#     print(f"→ Output folder: {OUTPUT_ROOT}")

# if __name__ == "__main__":
#     main()













################## single folder ##########################################


import os
import pickle
import json
import csv
import numpy as np
import torch
import cv2
from scipy.spatial import cKDTree
from fast_simplification import simplify
from mesh_estimator import HumanMeshEstimator
from smpl_part_seg import build_part_color_map

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_DIR = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images_new"  # <--- single folder
SMPL_MODEL_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/models/SMPL_NEUTRAL.pkl"
SEG_JSON_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/models/smpl_vert_segmentation.json"

OUTPUT_ROOT = "./batch_segmented_results_fixed_single"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

TARGET_VERTEX_COUNT = 3500
TRAIN_CSV_PATH = os.path.join(OUTPUT_ROOT, "frame_data_fixed5000_single.csv")

FIXED_VERTICES_JSON = os.path.join(OUTPUT_ROOT, "fixed_vertices.json")
FIXED_MESH_JSON = os.path.join(OUTPUT_ROOT, "fixed_vertices_mesh.json")

GLOBAL_POINTS_OBJ = os.path.join(OUTPUT_ROOT, f"fixed_vertices_points_{TARGET_VERTEX_COUNT}.obj")
GLOBAL_MESH_OBJ = os.path.join(OUTPUT_ROOT, f"fixed_vertices_mesh_{TARGET_VERTEX_COUNT}.obj")
GLOBAL_SIMPLIFIED_VERTS_OBJ = os.path.join(OUTPUT_ROOT, f"simplified_vertices_{TARGET_VERTEX_COUNT}.obj")
GLOBAL_SIMPLIFIED_MESH_OBJ = os.path.join(OUTPUT_ROOT, f"simplified_mesh_{TARGET_VERTEX_COUNT}.obj")

# ============================================================
# HELPERS
# ============================================================
def load_smpl_faces(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    if "f" in data:
        return np.array(data["f"], dtype=np.int32)
    elif "faces" in data:
        return np.array(data["faces"], dtype=np.int32)
    raise ValueError("No face topology found in SMPL file.")

def to_numpy_first(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    if x.ndim == 3:
        x = x[0]
    return x.astype(np.float32)

def build_original_colors_bgr(num_verts, seg_json_path):
    with open(seg_json_path, "r") as f:
        vert_groups = json.load(f)
    part_names = list(vert_groups.keys())
    color_map_bgr = build_part_color_map(part_names)
    colors = np.zeros((num_verts, 3), dtype=np.uint8)
    for part, ids in vert_groups.items():
        b, g, r = color_map_bgr[part]
        colors[np.array(ids, dtype=np.int32), :] = [b, g, r]
    return colors

def save_points_obj(path, vertices):
    with open(path, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    print(f"[SAVED] {path}")

def save_mesh_obj(path, vertices, faces):
    with open(path, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in faces:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
    print(f"[SAVED] {path}")

# ============================================================
# FIXED SUBSET CREATION
# ============================================================
def create_fixed_indices_via_decimation(estimator, faces_full):
    files = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".jpg", ".png"))])
    ref_path = os.path.join(INPUT_DIR, files[0])
    print(f"[INFO] Reference frame → {ref_path}")

    result = estimator.run_single_image(ref_path)
    verts_ref = to_numpy_first(result["vertices"])
    reduction_ratio = 1.0 - (TARGET_VERTEX_COUNT / len(verts_ref))
    simp_v, simp_f = simplify(verts_ref, faces_full, target_reduction=reduction_ratio)
    save_points_obj(GLOBAL_SIMPLIFIED_VERTS_OBJ, simp_v)
    save_mesh_obj(GLOBAL_SIMPLIFIED_MESH_OBJ, simp_v, simp_f)

    tree = cKDTree(verts_ref)
    _, nn_idx = tree.query(simp_v, k=1)
    unique_idx = np.unique(nn_idx.astype(np.int32))

    if unique_idx.size > TARGET_VERTEX_COUNT:
        unique_idx = unique_idx[:TARGET_VERTEX_COUNT]
    elif unique_idx.size < TARGET_VERTEX_COUNT:
        missing = TARGET_VERTEX_COUNT - unique_idx.size
        remaining = np.setdiff1d(np.arange(len(verts_ref)), unique_idx)
        add = np.random.choice(remaining, missing, replace=False)
        unique_idx = np.concatenate([unique_idx, add])

    idx_map = {old: new for new, old in enumerate(unique_idx)}
    mask = np.all(np.isin(faces_full, unique_idx), axis=1)
    faces_subset = faces_full[mask]
    remapped_faces = np.vectorize(idx_map.get)(faces_subset)

    verts_subset = verts_ref[unique_idx]
    save_points_obj(GLOBAL_POINTS_OBJ, verts_subset)
    save_mesh_obj(GLOBAL_MESH_OBJ, verts_subset, remapped_faces)

    with open(FIXED_VERTICES_JSON, "w") as f:
        json.dump(unique_idx.tolist(), f, indent=2)
    with open(FIXED_MESH_JSON, "w") as f:
        json.dump({"vertices": verts_subset.tolist(), "faces": remapped_faces.tolist()}, f, indent=2)

    print(f"[SAVED ✅] Fixed subset of {TARGET_VERTEX_COUNT} vertices created.")
    return unique_idx

# ============================================================
# MAIN FRAME PROCESSING
# ============================================================
def process_and_generate_csv(estimator, fixed_indices):
    print("\n[STEP 2] Processing all frames in single folder...")
    csv_rows = []
    header = ["frame_number"] + [f"smpl_v{i}" for i in range(len(fixed_indices))]
    frame_id = 0

    for file in sorted(os.listdir(INPUT_DIR)):
        if not file.lower().endswith((".jpg", ".png")):
            continue
        img_path = os.path.join(INPUT_DIR, file)
        result = estimator.run_single_image(img_path)
        verts = to_numpy_first(result["vertices"])
        pts = verts[fixed_indices]

        csv_row = [frame_id] + [f"({v[0]:.6f},{v[1]:.6f},{v[2]:.6f})" for v in pts]
        csv_rows.append(csv_row)
        frame_id += 1
        print(f"[{frame_id}] {file} → {len(pts)} vertices")

    with open(TRAIN_CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(csv_rows)

    print(f"\n✅ CSV saved (no labels): {TRAIN_CSV_PATH}")
    print(f"Total frames processed: {len(csv_rows)}")

# ============================================================
# MAIN
# ============================================================
def main():
    print("\n===============================================")
    print("Surface-Preserving Mesh Decimator → Fixed 3,500 Vertices (Single Folder, No Labels)")
    print("===============================================\n")

    estimator = HumanMeshEstimator()
    faces_full = load_smpl_faces(SMPL_MODEL_PATH)
    fixed_indices = create_fixed_indices_via_decimation(estimator, faces_full)
    process_and_generate_csv(estimator, fixed_indices)

    print("\n✅ Done — consistent 3500 vertices per frame (no label column).")
    print(f"→ CSV: {TRAIN_CSV_PATH}")
    print(f"→ Output folder: {OUTPUT_ROOT}")

if __name__ == "__main__":
    main()
