





####################################33 2 folders #####################################################







# import os
# import pickle
# import json
# import csv
# import numpy as np
# import torch
# import cv2
# from scipy.spatial import cKDTree
# from fast_simplification import simplify
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # ============================================================
# # CONFIGURATION
# # ============================================================
# INPUT_DIRS = {
#     "correct": "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_cluster_new/correct",
#     "incorrect": "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_cluster_new/incorrect",
# }
# SMPL_MODEL_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/models/SMPL_NEUTRAL.pkl"

# OUTPUT_ROOT = "./yolo_smpl_clustering_results"
# os.makedirs(OUTPUT_ROOT, exist_ok=True)

# TARGET_VERTEX_COUNT = 3500
# RADIUS_PX = 10.0  # Pixel radius around YOLO keypoints
# YOLO_MODEL = "yolov8n-pose.pt"

# # Output files
# KEYPOINT_CLUSTERS_JSON = os.path.join(OUTPUT_ROOT, "yolo_keypoint_clusters.json")
# DOWNSAMPLED_INDICES_JSON = os.path.join(OUTPUT_ROOT, "downsampled_vertices.json")
# CLUSTER_CSV_PATH = os.path.join(OUTPUT_ROOT, "frame_cluster_data.csv")
# MERGED_CLUSTERS_OBJ = os.path.join(OUTPUT_ROOT, "merged_clusters.obj")

# FRAME_OVERLAYS_DIR = os.path.join(OUTPUT_ROOT, "frame_overlays")
# FRAME_OBJ_DIR = os.path.join(OUTPUT_ROOT, "frame_obj_files")
# os.makedirs(FRAME_OVERLAYS_DIR, exist_ok=True)
# os.makedirs(FRAME_OBJ_DIR, exist_ok=True)

# # ============================================================
# # KEYPOINT NAMES & COLORS
# # ============================================================
# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# PALETTE = [
#     (255, 99, 71), (135, 206, 235), (60, 179, 113), (238, 130, 238), (255, 215, 0),
#     (255, 165, 0), (64, 224, 208), (123, 104, 238), (220, 20, 60), (50, 205, 50),
#     (30, 144, 255), (255, 105, 180), (154, 205, 50), (0, 191, 255),
#     (199, 21, 133), (205, 133, 63), (176, 196, 222)
# ]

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

# def save_obj_points(path, vertices, colors=None):
#     with open(path, "w") as f:
#         f.write("# SMPL vertex clusters from YOLO keypoints\n")
#         for i, v in enumerate(vertices):
#             if colors is not None and i < len(colors):
#                 r, g, b = colors[i]
#                 f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {r/255:.3f} {g/255:.3f} {b/255:.3f}\n")
#             else:
#                 f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

# # ============================================================
# # STEP 1: CREATE DOWNSAMPLED VERTICES
# # ============================================================
# def create_downsampled_vertices(estimator, faces_full):
#     """Create a fixed set of downsampled vertices from reference frame."""
#     print("\n[STEP 1] Creating downsampled vertex set...")
    
#     correct_dir = INPUT_DIRS["correct"]
#     ref_img = sorted([f for f in os.listdir(correct_dir) 
#                      if f.lower().endswith((".jpg", ".png"))])[0]
#     ref_path = os.path.join(correct_dir, ref_img)
#     print(f"[INFO] Reference frame → {ref_path}")

#     result = estimator.run_single_image(ref_path)
#     verts_ref = to_numpy_first(result["vertices"])
    
#     reduction_ratio = 1.0 - (TARGET_VERTEX_COUNT / len(verts_ref))
#     simp_v, simp_f = simplify(verts_ref, faces_full, target_reduction=reduction_ratio)
    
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

#     with open(DOWNSAMPLED_INDICES_JSON, "w") as f:
#         json.dump([int(x) for x in unique_idx.tolist()], f, indent=2)
    
#     print(f"[✓] Created {len(unique_idx)} downsampled vertices")
#     print(f"[✓] Saved to: {DOWNSAMPLED_INDICES_JSON}")
    
#     return unique_idx, verts_ref, ref_path

# # ============================================================
# # STEP 2: USE YOLO TO DEFINE KEYPOINT CLUSTERS
# # ============================================================
# def create_yolo_based_clusters(yolo_model, estimator, ref_img_path, downsampled_indices):
#     """Use YOLO keypoints to define which vertices belong to each keypoint."""
#     print("\n[STEP 2] Using YOLO to define keypoint clusters...")
#     print(f"[INFO] Running YOLO on reference image: {ref_img_path}")
    
#     # Run YOLO
#     yolo_results = yolo_model(ref_img_path)
#     if not yolo_results or yolo_results[0].keypoints is None or len(yolo_results[0].keypoints.data) == 0:
#         raise ValueError("No YOLO keypoints detected in reference image!")
    
#     yolo_kpts = yolo_results[0].keypoints.data[0].cpu().numpy()  # Shape: (17, 3) - x, y, conf
#     print(f"[✓] YOLO detected {len(yolo_kpts)} keypoints")
    
#     # Run SMPL
#     smpl_result = estimator.run_single_image(ref_img_path)
#     verts_full = to_numpy_first(smpl_result["vertices"])
#     cam_trans = smpl_result["cam_trans"].detach().cpu().numpy().reshape(-1)
#     cam_int = np.asarray(smpl_result["cam_int"])
    
#     # Get downsampled vertices
#     verts_downsampled = verts_full[downsampled_indices]
    
#     # Project downsampled vertices to 2D
#     proj_xy, valid_mask = project_vertices_perspective(verts_downsampled, cam_trans, cam_int)
    
#     print(f"[✓] Projected {len(verts_downsampled)} downsampled vertices to 2D")
    
#     # For each YOLO keypoint, find nearby downsampled vertices
#     keypoint_clusters = {}
    
#     for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
#         yolo_x, yolo_y, yolo_conf = yolo_kpts[kp_idx]
        
#         if yolo_conf < 0.5 or yolo_x <= 0 or yolo_y <= 0:
#             print(f"  {kp_name:20s}: SKIPPED (low confidence or invalid)")
#             keypoint_clusters[kp_name] = {
#                 "yolo_position": [float(yolo_x), float(yolo_y), float(yolo_conf)],
#                 "local_indices": [],
#                 "global_indices": [],
#                 "vertex_count": 0
#             }
#             continue
        
#         # Find vertices within radius
#         dx = proj_xy[:, 0] - yolo_x
#         dy = proj_xy[:, 1] - yolo_y
#         dist = np.sqrt(dx**2 + dy**2)
        
#         within_radius = (dist <= RADIUS_PX) & valid_mask
#         local_indices = np.where(within_radius)[0]
#         global_indices = downsampled_indices[local_indices]
        
#         keypoint_clusters[kp_name] = {
#             "yolo_position": [float(yolo_x), float(yolo_y), float(yolo_conf)],
#             "local_indices": [int(x) for x in local_indices.tolist()],
#             "global_indices": [int(x) for x in global_indices.tolist()],
#             "vertex_count": int(len(local_indices))
#         }
        
#         print(f"  {kp_name:20s}: {len(local_indices):4d} vertices within {RADIUS_PX}px radius")
    
#     # Save to JSON
#     with open(KEYPOINT_CLUSTERS_JSON, "w") as f:
#         json.dump(keypoint_clusters, f, indent=2)
    
#     print(f"\n[✓] Saved keypoint clusters to: {KEYPOINT_CLUSTERS_JSON}")
    
#     # Create visualization
#     img = cv2.imread(ref_img_path)
#     vis = img.copy()
    
#     for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
#         cluster = keypoint_clusters[kp_name]
#         if cluster["vertex_count"] == 0:
#             continue
        
#         color = PALETTE[kp_idx]
#         yolo_x, yolo_y, _ = cluster["yolo_position"]
        
#         # Draw YOLO keypoint
#         cv2.circle(vis, (int(yolo_x), int(yolo_y)), 5, color, -1)
#         cv2.circle(vis, (int(yolo_x), int(yolo_y)), int(RADIUS_PX), color, 2)
        
#         # Draw clustered vertices
#         local_idxs = cluster["local_indices"]
#         for local_idx in local_idxs:
#             px, py = proj_xy[local_idx]
#             cv2.circle(vis, (int(px), int(py)), 2, color, -1)
    
#     blended = cv2.addWeighted(img, 0.4, vis, 0.6, 0)
#     ref_vis_path = os.path.join(OUTPUT_ROOT, "reference_yolo_clusters.png")
#     cv2.imwrite(ref_vis_path, blended)
#     print(f"[✓] Saved reference visualization: {ref_vis_path}")
    
#     return keypoint_clusters

# # ============================================================
# # STEP 3: PROCESS ALL FRAMES USING CLUSTER DEFINITION
# # ============================================================
# def save_frame_cluster_obj(frame_id, label, vertices, clusters, keypoint_clusters):
#     """Save OBJ file for a single frame with colored clusters."""
#     filename = f"frame_{frame_id:04d}_{'correct' if label == 1 else 'incorrect'}_clusters.obj"
#     filepath = os.path.join(FRAME_OBJ_DIR, filename)
    
#     all_verts = []
#     all_colors = []
    
#     for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
#         global_indices = keypoint_clusters[kp_name]["global_indices"]
#         if len(global_indices) == 0:
#             continue
        
#         cluster_verts = vertices[global_indices]
#         color = PALETTE[kp_idx]
        
#         for vert in cluster_verts:
#             all_verts.append(vert)
#             all_colors.append(color)
    
#     if len(all_verts) > 0:
#         save_obj_points(filepath, np.array(all_verts), all_colors)
    
#     return filepath

# def save_frame_overlay(frame_id, label, img_path, vertices, cam_trans, cam_int, keypoint_clusters):
#     """Create and save overlay visualization for a single frame."""
#     img = cv2.imread(img_path)
#     if img is None:
#         print(f"[WARN] Cannot read image: {img_path}")
#         return None
    
#     vis = img.copy()
#     h, w = img.shape[:2]
    
#     for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
#         global_indices = keypoint_clusters[kp_name]["global_indices"]
#         if len(global_indices) == 0:
#             continue
        
#         color = PALETTE[kp_idx]
#         cluster_verts = vertices[global_indices]
        
#         # Project to 2D
#         proj_xy, valid = project_vertices_perspective(cluster_verts, cam_trans, cam_int)
        
#         for j, (u, v) in enumerate(proj_xy.astype(int)):
#             if valid[j] and 0 <= u < w and 0 <= v < h:
#                 cv2.circle(vis, (u, v), 2, color, -1)
        
#         # Draw keypoint center (mean of cluster)
#         if len(cluster_verts) > 0:
#             center = np.mean(cluster_verts, axis=0).reshape(1, 3)
#             center_proj, center_valid = project_vertices_perspective(center, cam_trans, cam_int)
            
#             if center_valid[0]:
#                 cx, cy = int(center_proj[0, 0]), int(center_proj[0, 1])
#                 if 0 <= cx < w and 0 <= cy < h:
#                     cv2.circle(vis, (cx, cy), 6, color, -1)
#                     cv2.circle(vis, (cx, cy), 8, (255, 255, 255), 2)
#                     cv2.putText(vis, kp_name[:4], (cx+10, cy), 
#                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    
#     blended = cv2.addWeighted(img, 0.4, vis, 0.6, 0)
    
#     filename = f"frame_{frame_id:04d}_{'correct' if label == 1 else 'incorrect'}_overlay.png"
#     filepath = os.path.join(FRAME_OVERLAYS_DIR, filename)
#     cv2.imwrite(filepath, blended)
    
#     return filepath

# def process_all_frames(estimator, downsampled_indices, keypoint_clusters):
#     """Process all frames using the predefined cluster mapping."""
#     print("\n[STEP 3] Processing all frames with predefined clusters...")
    
#     # Determine max cluster size for CSV
#     max_sizes = {}
#     for kp_name in KEYPOINT_NAMES:
#         max_sizes[kp_name] = keypoint_clusters[kp_name]["vertex_count"]
    
#     # CSV header
#     header = ["frame_number", "label"]
#     for kp_name in KEYPOINT_NAMES:
#         for i in range(max_sizes[kp_name]):
#             header.append(f"{kp_name}_v{i}_xyz")
    
#     csv_rows = []
#     all_cluster_vertices = []
#     frame_id = 0
    
#     for label, folder in [(1, INPUT_DIRS["correct"]), (0, INPUT_DIRS["incorrect"])]:
#         if not os.path.exists(folder):
#             print(f"[WARN] Folder not found: {folder}")
#             continue
            
#         files = sorted([f for f in os.listdir(folder) 
#                        if f.lower().endswith((".jpg", ".png", ".jpeg"))])
        
#         for file in files:
#             img_path = os.path.join(folder, file)
#             print(f"[Frame {frame_id+1}] {file}...")
            
#             try:
#                 result = estimator.run_single_image(img_path)
#                 verts = to_numpy_first(result["vertices"])
#                 cam_trans = result["cam_trans"].detach().cpu().numpy().reshape(-1)
#                 cam_int = np.asarray(result["cam_int"])
                
#                 # Save per-frame outputs
#                 obj_path = save_frame_cluster_obj(frame_id, label, verts, verts, keypoint_clusters)
#                 print(f"  ✓ OBJ: {os.path.basename(obj_path)}")
                
#                 overlay_path = save_frame_overlay(frame_id, label, img_path, verts, 
#                                                  cam_trans, cam_int, keypoint_clusters)
#                 print(f"  ✓ Overlay: {os.path.basename(overlay_path)}")
                
#                 # Build CSV row
#                 csv_row = [frame_id, label]
                
#                 for kp_name in KEYPOINT_NAMES:
#                     global_indices = keypoint_clusters[kp_name]["global_indices"]
#                     cluster_coords = verts[global_indices] if len(global_indices) > 0 else []
                    
#                     # Collect for merged OBJ
#                     if len(cluster_coords) > 0:
#                         all_cluster_vertices.append(cluster_coords)
                    
#                     # Add to CSV
#                     for coord in cluster_coords:
#                         csv_row.append(f"({coord[0]:.6f},{coord[1]:.6f},{coord[2]:.6f})")
                    
#                     # Pad with zeros
#                     for _ in range(max_sizes[kp_name] - len(cluster_coords)):
#                         csv_row.append("(0.0,0.0,0.0)")
                
#                 csv_rows.append(csv_row)
                
#                 total_verts = sum(keypoint_clusters[kp]["vertex_count"] for kp in KEYPOINT_NAMES)
#                 print(f"  ✓ Total cluster vertices: {total_verts}")
                
#                 frame_id += 1
                
#             except Exception as e:
#                 print(f"[ERROR] {file}: {e}")
#                 import traceback
#                 traceback.print_exc()
#                 continue
    
#     # Save CSV
#     with open(CLUSTER_CSV_PATH, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header)
#         writer.writerows(csv_rows)
    
#     print(f"\n[✓] CSV: {CLUSTER_CSV_PATH}")
#     print(f"    Columns: {len(header)}")
#     print(f"    Rows: {len(csv_rows)}")
    
#     # Save merged OBJ
#     if all_cluster_vertices:
#         merged = np.concatenate(all_cluster_vertices, axis=0)
#         save_obj_points(MERGED_CLUSTERS_OBJ, merged)
#         print(f"[✓] Merged OBJ: {MERGED_CLUSTERS_OBJ}")
    
#     return csv_rows

# # ============================================================
# # MAIN
# # ============================================================
# def main():
#     print("\n" + "="*70)
#     print("YOLO-Based SMPL Vertex Clustering")
#     print("="*70)
#     print(f"Target vertices: {TARGET_VERTEX_COUNT}")
#     print(f"YOLO radius: {RADIUS_PX} pixels")
#     print(f"Method: YOLO keypoints → Vertex clusters")
#     print("="*70)
    
#     # Initialize models
#     print("\n[INFO] Loading models...")
#     yolo = YOLO(YOLO_MODEL)
#     estimator = HumanMeshEstimator()
#     faces_full = load_smpl_faces(SMPL_MODEL_PATH)
    
#     # Step 1: Downsample
#     downsampled_indices, ref_vertices, ref_img_path = create_downsampled_vertices(estimator, faces_full)
    
#     # Step 2: Use YOLO to define clusters
#     keypoint_clusters = create_yolo_based_clusters(yolo, estimator, ref_img_path, downsampled_indices)
    
#     # Step 3: Process all frames
#     csv_rows = process_all_frames(estimator, downsampled_indices, keypoint_clusters)
    
#     print("\n" + "="*70)
#     print("✅ COMPLETE")
#     print("="*70)
#     print(f"Keypoint clusters JSON: {KEYPOINT_CLUSTERS_JSON}")
#     print(f"  → Vertices for each of 17 YOLO keypoints")
#     print(f"Downsampled vertices: {DOWNSAMPLED_INDICES_JSON}")
#     print(f"CSV: {CLUSTER_CSV_PATH}")
#     print(f"  → Format: frame_number, label, (x,y,z) vertices")
#     print(f"Overlays: {FRAME_OVERLAYS_DIR}/")
#     print(f"OBJ files: {FRAME_OBJ_DIR}/")
#     print(f"Total frames: {len(csv_rows)}")
#     print("="*70 + "\n")

# if __name__ == "__main__":
#     main()








############################################# single folder and no label #################################################

import os
import pickle
import json
import csv
import numpy as np
import torch
import cv2
from scipy.spatial import cKDTree
from fast_simplification import simplify
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_DIR = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images_new"
SMPL_MODEL_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/models/SMPL_NEUTRAL.pkl"

OUTPUT_ROOT = "./yolo_smpl_clustering_results_single"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

TARGET_VERTEX_COUNT = 3500
RADIUS_PX = 10.0  # Pixel radius around YOLO keypoints
YOLO_MODEL = "yolov8n-pose.pt"

# Output files
KEYPOINT_CLUSTERS_JSON = os.path.join(OUTPUT_ROOT, "yolo_keypoint_clusters.json")
DOWNSAMPLED_INDICES_JSON = os.path.join(OUTPUT_ROOT, "downsampled_vertices.json")
CLUSTER_CSV_PATH = os.path.join(OUTPUT_ROOT, "frame_cluster_data.csv")
MERGED_CLUSTERS_OBJ = os.path.join(OUTPUT_ROOT, "merged_clusters.obj")

FRAME_OVERLAYS_DIR = os.path.join(OUTPUT_ROOT, "frame_overlays")
FRAME_OBJ_DIR = os.path.join(OUTPUT_ROOT, "frame_obj_files")
os.makedirs(FRAME_OVERLAYS_DIR, exist_ok=True)
os.makedirs(FRAME_OBJ_DIR, exist_ok=True)

# ============================================================
# KEYPOINT NAMES & COLORS
# ============================================================
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

PALETTE = [
    (255, 99, 71), (135, 206, 235), (60, 179, 113), (238, 130, 238), (255, 215, 0),
    (255, 165, 0), (64, 224, 208), (123, 104, 238), (220, 20, 60), (50, 205, 50),
    (30, 144, 255), (255, 105, 180), (154, 205, 50), (0, 191, 255),
    (199, 21, 133), (205, 133, 63), (176, 196, 222)
]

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

def save_obj_points(path, vertices, colors=None):
    with open(path, "w") as f:
        f.write("# SMPL vertex clusters from YOLO keypoints\n")
        for i, v in enumerate(vertices):
            if colors is not None and i < len(colors):
                r, g, b = colors[i]
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {r/255:.3f} {g/255:.3f} {b/255:.3f}\n")
            else:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

# ============================================================
# STEP 1: CREATE DOWNSAMPLED VERTICES
# ============================================================
def create_downsampled_vertices(estimator, faces_full):
    """Create a fixed set of downsampled vertices from reference frame."""
    print("\n[STEP 1] Creating downsampled vertex set...")
    
    ref_img = sorted([f for f in os.listdir(INPUT_DIR) 
                     if f.lower().endswith((".jpg", ".png", ".jpeg"))])[0]
    ref_path = os.path.join(INPUT_DIR, ref_img)
    print(f"[INFO] Reference frame → {ref_path}")

    result = estimator.run_single_image(ref_path)
    verts_ref = to_numpy_first(result["vertices"])
    
    reduction_ratio = 1.0 - (TARGET_VERTEX_COUNT / len(verts_ref))
    simp_v, simp_f = simplify(verts_ref, faces_full, target_reduction=reduction_ratio)
    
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

    with open(DOWNSAMPLED_INDICES_JSON, "w") as f:
        json.dump([int(x) for x in unique_idx.tolist()], f, indent=2)
    
    print(f"[✓] Created {len(unique_idx)} downsampled vertices")
    print(f"[✓] Saved to: {DOWNSAMPLED_INDICES_JSON}")
    
    return unique_idx, verts_ref, ref_path

# ============================================================
# STEP 2: USE YOLO TO DEFINE KEYPOINT CLUSTERS
# ============================================================
def create_yolo_based_clusters(yolo_model, estimator, ref_img_path, downsampled_indices):
    """Use YOLO keypoints to define which vertices belong to each keypoint."""
    print("\n[STEP 2] Using YOLO to define keypoint clusters...")
    print(f"[INFO] Running YOLO on reference image: {ref_img_path}")
    
    # Run YOLO
    yolo_results = yolo_model(ref_img_path)
    if not yolo_results or yolo_results[0].keypoints is None or len(yolo_results[0].keypoints.data) == 0:
        raise ValueError("No YOLO keypoints detected in reference image!")
    
    yolo_kpts = yolo_results[0].keypoints.data[0].cpu().numpy()  # Shape: (17, 3) - x, y, conf
    print(f"[✓] YOLO detected {len(yolo_kpts)} keypoints")
    
    # Run SMPL
    smpl_result = estimator.run_single_image(ref_img_path)
    verts_full = to_numpy_first(smpl_result["vertices"])
    cam_trans = smpl_result["cam_trans"].detach().cpu().numpy().reshape(-1)
    cam_int = np.asarray(smpl_result["cam_int"])
    
    # Get downsampled vertices
    verts_downsampled = verts_full[downsampled_indices]
    
    # Project downsampled vertices to 2D
    proj_xy, valid_mask = project_vertices_perspective(verts_downsampled, cam_trans, cam_int)
    
    print(f"[✓] Projected {len(verts_downsampled)} downsampled vertices to 2D")
    
    # For each YOLO keypoint, find nearby downsampled vertices
    keypoint_clusters = {}
    
    for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
        yolo_x, yolo_y, yolo_conf = yolo_kpts[kp_idx]
        
        if yolo_conf < 0.5 or yolo_x <= 0 or yolo_y <= 0:
            print(f"  {kp_name:20s}: SKIPPED (low confidence or invalid)")
            keypoint_clusters[kp_name] = {
                "yolo_position": [float(yolo_x), float(yolo_y), float(yolo_conf)],
                "local_indices": [],
                "global_indices": [],
                "vertex_count": 0
            }
            continue
        
        # Find vertices within radius
        dx = proj_xy[:, 0] - yolo_x
        dy = proj_xy[:, 1] - yolo_y
        dist = np.sqrt(dx**2 + dy**2)
        
        within_radius = (dist <= RADIUS_PX) & valid_mask
        local_indices = np.where(within_radius)[0]
        global_indices = downsampled_indices[local_indices]
        
        keypoint_clusters[kp_name] = {
            "yolo_position": [float(yolo_x), float(yolo_y), float(yolo_conf)],
            "local_indices": [int(x) for x in local_indices.tolist()],
            "global_indices": [int(x) for x in global_indices.tolist()],
            "vertex_count": int(len(local_indices))
        }
        
        print(f"  {kp_name:20s}: {len(local_indices):4d} vertices within {RADIUS_PX}px radius")
    
    # Save to JSON
    with open(KEYPOINT_CLUSTERS_JSON, "w") as f:
        json.dump(keypoint_clusters, f, indent=2)
    
    print(f"\n[✓] Saved keypoint clusters to: {KEYPOINT_CLUSTERS_JSON}")
    
    # Create visualization
    img = cv2.imread(ref_img_path)
    vis = img.copy()
    
    for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
        cluster = keypoint_clusters[kp_name]
        if cluster["vertex_count"] == 0:
            continue
        
        color = PALETTE[kp_idx]
        yolo_x, yolo_y, _ = cluster["yolo_position"]
        
        # Draw YOLO keypoint
        cv2.circle(vis, (int(yolo_x), int(yolo_y)), 5, color, -1)
        cv2.circle(vis, (int(yolo_x), int(yolo_y)), int(RADIUS_PX), color, 2)
        
        # Draw clustered vertices
        local_idxs = cluster["local_indices"]
        for local_idx in local_idxs:
            px, py = proj_xy[local_idx]
            cv2.circle(vis, (int(px), int(py)), 2, color, -1)
    
    blended = cv2.addWeighted(img, 0.4, vis, 0.6, 0)
    ref_vis_path = os.path.join(OUTPUT_ROOT, "reference_yolo_clusters.png")
    cv2.imwrite(ref_vis_path, blended)
    print(f"[✓] Saved reference visualization: {ref_vis_path}")
    
    return keypoint_clusters

# ============================================================
# STEP 3: PROCESS ALL FRAMES USING CLUSTER DEFINITION
# ============================================================
def save_frame_cluster_obj(frame_id, vertices, keypoint_clusters):
    """Save OBJ file for a single frame with colored clusters."""
    filename = f"frame_{frame_id:04d}_clusters.obj"
    filepath = os.path.join(FRAME_OBJ_DIR, filename)
    
    all_verts = []
    all_colors = []
    
    for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
        global_indices = keypoint_clusters[kp_name]["global_indices"]
        if len(global_indices) == 0:
            continue
        
        cluster_verts = vertices[global_indices]
        color = PALETTE[kp_idx]
        
        for vert in cluster_verts:
            all_verts.append(vert)
            all_colors.append(color)
    
    if len(all_verts) > 0:
        save_obj_points(filepath, np.array(all_verts), all_colors)
    
    return filepath

def save_frame_overlay(frame_id, img_path, vertices, cam_trans, cam_int, keypoint_clusters):
    """Create and save overlay visualization for a single frame."""
    img = cv2.imread(img_path)
    if img is None:
        print(f"[WARN] Cannot read image: {img_path}")
        return None
    
    vis = img.copy()
    h, w = img.shape[:2]
    
    for kp_idx, kp_name in enumerate(KEYPOINT_NAMES):
        global_indices = keypoint_clusters[kp_name]["global_indices"]
        if len(global_indices) == 0:
            continue
        
        color = PALETTE[kp_idx]
        cluster_verts = vertices[global_indices]
        
        # Project to 2D
        proj_xy, valid = project_vertices_perspective(cluster_verts, cam_trans, cam_int)
        
        for j, (u, v) in enumerate(proj_xy.astype(int)):
            if valid[j] and 0 <= u < w and 0 <= v < h:
                cv2.circle(vis, (u, v), 2, color, -1)
        
        # Draw keypoint center (mean of cluster)
        if len(cluster_verts) > 0:
            center = np.mean(cluster_verts, axis=0).reshape(1, 3)
            center_proj, center_valid = project_vertices_perspective(center, cam_trans, cam_int)
            
            if center_valid[0]:
                cx, cy = int(center_proj[0, 0]), int(center_proj[0, 1])
                if 0 <= cx < w and 0 <= cy < h:
                    cv2.circle(vis, (cx, cy), 6, color, -1)
                    cv2.circle(vis, (cx, cy), 8, (255, 255, 255), 2)
                    cv2.putText(vis, kp_name[:4], (cx+10, cy), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    
    blended = cv2.addWeighted(img, 0.4, vis, 0.6, 0)
    
    filename = f"frame_{frame_id:04d}_overlay.png"
    filepath = os.path.join(FRAME_OVERLAYS_DIR, filename)
    cv2.imwrite(filepath, blended)
    
    return filepath

def process_all_frames(estimator, downsampled_indices, keypoint_clusters):
    """Process all frames using the predefined cluster mapping."""
    print("\n[STEP 3] Processing all frames with predefined clusters...")
    
    # Determine max cluster size for CSV
    max_sizes = {}
    for kp_name in KEYPOINT_NAMES:
        max_sizes[kp_name] = keypoint_clusters[kp_name]["vertex_count"]
    
    # CSV header (without label column)
    header = ["frame_number"]
    for kp_name in KEYPOINT_NAMES:
        for i in range(max_sizes[kp_name]):
            header.append(f"{kp_name}_v{i}_xyz")
    
    csv_rows = []
    all_cluster_vertices = []
    
    if not os.path.exists(INPUT_DIR):
        print(f"[ERROR] Input directory not found: {INPUT_DIR}")
        return csv_rows
    
    files = sorted([f for f in os.listdir(INPUT_DIR) 
                   if f.lower().endswith((".jpg", ".png", ".jpeg"))])
    
    for frame_id, file in enumerate(files):
        img_path = os.path.join(INPUT_DIR, file)
        print(f"[Frame {frame_id+1}/{len(files)}] {file}...")
        
        try:
            result = estimator.run_single_image(img_path)
            verts = to_numpy_first(result["vertices"])
            cam_trans = result["cam_trans"].detach().cpu().numpy().reshape(-1)
            cam_int = np.asarray(result["cam_int"])
            
            # Save per-frame outputs
            obj_path = save_frame_cluster_obj(frame_id, verts, keypoint_clusters)
            print(f"  ✓ OBJ: {os.path.basename(obj_path)}")
            
            overlay_path = save_frame_overlay(frame_id, img_path, verts, 
                                             cam_trans, cam_int, keypoint_clusters)
            print(f"  ✓ Overlay: {os.path.basename(overlay_path)}")
            
            # Build CSV row (without label)
            csv_row = [frame_id]
            
            for kp_name in KEYPOINT_NAMES:
                global_indices = keypoint_clusters[kp_name]["global_indices"]
                cluster_coords = verts[global_indices] if len(global_indices) > 0 else []
                
                # Collect for merged OBJ
                if len(cluster_coords) > 0:
                    all_cluster_vertices.append(cluster_coords)
                
                # Add to CSV
                for coord in cluster_coords:
                    csv_row.append(f"({coord[0]:.6f},{coord[1]:.6f},{coord[2]:.6f})")
                
                # Pad with zeros
                for _ in range(max_sizes[kp_name] - len(cluster_coords)):
                    csv_row.append("(0.0,0.0,0.0)")
            
            csv_rows.append(csv_row)
            
            total_verts = sum(keypoint_clusters[kp]["vertex_count"] for kp in KEYPOINT_NAMES)
            print(f"  ✓ Total cluster vertices: {total_verts}")
            
        except Exception as e:
            print(f"[ERROR] {file}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save CSV
    with open(CLUSTER_CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(csv_rows)
    
    print(f"\n[✓] CSV: {CLUSTER_CSV_PATH}")
    print(f"    Columns: {len(header)}")
    print(f"    Rows: {len(csv_rows)}")
    
    # Save merged OBJ
    if all_cluster_vertices:
        merged = np.concatenate(all_cluster_vertices, axis=0)
        save_obj_points(MERGED_CLUSTERS_OBJ, merged)
        print(f"[✓] Merged OBJ: {MERGED_CLUSTERS_OBJ}")
    
    return csv_rows

# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "="*70)
    print("YOLO-Based SMPL Vertex Clustering (Single Folder)")
    print("="*70)
    print(f"Input directory: {INPUT_DIR}")
    print(f"Target vertices: {TARGET_VERTEX_COUNT}")
    print(f"YOLO radius: {RADIUS_PX} pixels")
    print(f"Method: YOLO keypoints → Vertex clusters")
    print("="*70)
    
    # Initialize models
    print("\n[INFO] Loading models...")
    yolo = YOLO(YOLO_MODEL)
    estimator = HumanMeshEstimator()
    faces_full = load_smpl_faces(SMPL_MODEL_PATH)
    
    # Step 1: Downsample
    downsampled_indices, ref_vertices, ref_img_path = create_downsampled_vertices(estimator, faces_full)
    
    # Step 2: Use YOLO to define clusters
    keypoint_clusters = create_yolo_based_clusters(yolo, estimator, ref_img_path, downsampled_indices)
    
    # Step 3: Process all frames
    csv_rows = process_all_frames(estimator, downsampled_indices, keypoint_clusters)
    
    print("\n" + "="*70)
    print("✅ COMPLETE")
    print("="*70)
    print(f"Input folder: {INPUT_DIR}")
    print(f"Keypoint clusters JSON: {KEYPOINT_CLUSTERS_JSON}")
    print(f"  → Vertices for each of 17 YOLO keypoints")
    print(f"Downsampled vertices: {DOWNSAMPLED_INDICES_JSON}")
    print(f"CSV: {CLUSTER_CSV_PATH}")
    print(f"  → Format: frame_number, (x,y,z) vertices (no label)")
    print(f"Overlays: {FRAME_OVERLAYS_DIR}/")
    print(f"OBJ files: {FRAME_OBJ_DIR}/")
    print(f"Total frames: {len(csv_rows)}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()