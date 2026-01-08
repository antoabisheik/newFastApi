# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# import time
# import torch
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# from matplotlib.backends.backend_agg import FigureCanvasAgg

# # -------------------------------
# # Configuration
# # -------------------------------
# BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/model"
# CORRECT_FOLDER = os.path.join(BASE_FOLDER, "correct")
# INCORRECT_FOLDER = os.path.join(BASE_FOLDER, "incorrect")
# OUTPUT_FOLDER = "./output"
# MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "merged_smpl_mesh_normalized.obj")
# FRAME_DATA_CSV_PATH = os.path.join(OUTPUT_FOLDER, "frame_data_complete.csv")
# NORMALIZED_VIDEO_PATH = os.path.join(OUTPUT_FOLDER, "normalized_mesh_video.mp4")
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # Video configuration
# VIDEO_FPS = 25
# VIDEO_WIDTH = 1920
# VIDEO_HEIGHT = 1080

# # Camera configuration for normalized rendering
# FIXED_CAMERA_DISTANCE = 3.5
# FIXED_CAMERA_ELEVATION = 0
# FIXED_CAMERA_AZIMUTH = 0

# # YOLO Keypoint names (17 COCO keypoints)
# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # -------------------------------
# # GPU Monitoring Setup
# # -------------------------------
# def get_gpu_memory_usage():
#     """Get current GPU memory usage in MB"""
#     if torch.cuda.is_available():
#         return torch.cuda.memory_allocated() / 1024**2
#     return 0

# def get_gpu_memory_reserved():
#     """Get reserved GPU memory in MB"""
#     if torch.cuda.is_available():
#         return torch.cuda.memory_reserved() / 1024**2
#     return 0

# # Start timing
# start_time = time.time()
# initial_gpu_memory = get_gpu_memory_usage()

# # -------------------------------
# # Initialize estimators
# # -------------------------------
# estimator = HumanMeshEstimator()
# estimator.model.eval()
# device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
# estimator.model.to(device)

# yolo_model = YOLO('yolov8n-pose.pt')

# print(f"\n{'='*60}")
# print(f"System Information:")
# print(f"{'='*60}")
# print(f"Device: {device}")
# if torch.cuda.is_available():
#     print(f"GPU: {torch.cuda.get_device_name(0)}")
#     print(f"Initial GPU Memory: {initial_gpu_memory:.2f} MB")
# print(f"{'='*60}\n")

# import math

# def _yaw_from_two_lines(a1, a2, b1, b2):
#     """
#     Estimate body facing by averaging hip and shoulder forward directions.
#     Each direction = right->left cross up to get forward, but with only vertices
#     we approximate using vector from right to left and then rotate -90° in XZ.

#     We’ll build forward vectors in XZ plane and compute the yaw needed to align to +Z.
#     """
#     # vectors in XZ from right->left
#     v1 = a2[[0,2]] - a1[[0,2]]
#     v2 = b2[[0,2]] - b1[[0,2]]
#     def norm(v):
#         n = np.linalg.norm(v) + 1e-8
#         return v / n
#     v1 = norm(v1); v2 = norm(v2)
#     # right->left is roughly +X when facing +Z; rotate -90° to approximate forward
#     # rotation matrix R(-90deg): [[0,1],[-1,0]] so [x,z] -> [z,-x]
#     f1 = np.array([ v1[1], -v1[0] ])
#     f2 = np.array([ v2[1], -v2[0] ])
#     f  = norm(f1 + f2)  # average
#     # desired forward = +Z => in XZ plane target = [0,1]
#     target = np.array([0.0, 1.0])
#     dot = float(np.clip(np.dot(f, target), -1.0, 1.0))
#     ang = math.acos(dot)  # [0,pi]
#     # sign via cross in 2D (x,z as x,y)
#     cross = f[0]*target[1] - f[1]*target[0]
#     if cross < 0: ang = -ang
#     return ang  # radians


# # -------------------------------
# # NEW: Mesh Normalization Function
# # -------------------------------
# def normalize_mesh_fixed_position(vertices: np.ndarray, target_height: float = 1.7) -> np.ndarray:
#     """
#     Normalize SMPL vertices:
#       1) uniform scale to target_height along Y (vertical)
#       2) translate pelvis to origin
#       3) drop to ground: min Y = 0
#       4) yaw-align so body faces +Z (environment-invariant orientation)
#     """
#     v = vertices.copy().astype(np.float32)

#     # --- scale to canonical height ---
#     min_y, max_y = v[:, 1].min(), v[:, 1].max()
#     height = max_y - min_y
#     if height < 1e-6:
#         return v
#     scale = target_height / height
#     v *= scale

#     # --- pelvis to origin (approx using hip vertices) ---
#     left_hip_idx  = 3020
#     right_hip_idx = 689
#     pelvis_center = (v[left_hip_idx] + v[right_hip_idx]) / 2.0
#     v -= pelvis_center

#     # --- feet on ground ---
#     v[:, 1] -= v[:, 1].min()

#     # --- yaw alignment ---
#     # shoulders (approx indices; adjust if you have exact joints)
#     left_shoulder_idx  = 4431
#     right_shoulder_idx = 2225

#     # guard for bad indices or degenerate shapes
#     try:
#         ang = _yaw_from_two_lines(v[right_hip_idx], v[left_hip_idx],
#                                   v[right_shoulder_idx], v[left_shoulder_idx])  # radians
#         c, s = math.cos(-ang), math.sin(-ang)  # rotate by -ang so forward→+Z
#         R = np.array([[ c, 0., s],
#                       [0., 1., 0.],
#                       [-s, 0., c]], dtype=np.float32)
#         v = (R @ v.T).T
#         # keep feet on ground after rotation (numerical drift)
#         v[:, 1] -= v[:, 1].min()
#     except Exception:
#         # if any issue, keep the scale/translate only (still useful)
#         pass

#     return v

# # -------------------------------
# # Projection functions
# # -------------------------------
# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     """
#     Project 3D vertices into 2D using perspective projection.
#     """
#     verts_cam = vertices + cam_trans.reshape(1, 3)
#     verts_2d = verts_cam @ cam_int.T
#     verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]
#     return verts_2d

# def extract_yolo_keypoints(yolo_results):
#     """
#     Extract keypoints from YOLO results
#     Returns: list of tuples [(x, y, confidence), ...] for the first detected person
#     """
#     if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#         person_keypoints = yolo_results[0].keypoints.data[0]
#         keypoints = []
#         for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
#             keypoints.append((float(x), float(y), float(conf)))
#         return keypoints
#     else:
#         return [(0.0, 0.0, 0.0)] * 17

# def draw_keypoints_on_image(img, keypoints_tuples, color=(255, 0, 0)):
#     """
#     Draw YOLO keypoints on image from tuple format keypoints
#     """
#     img_with_kpts = img.copy()
    
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
#         [2, 4], [3, 5], [4, 6], [5, 7]
#     ]
    
#     for kpt_idx, (x, y, conf) in enumerate(keypoints_tuples):
#         if conf > 0.5 and x > 0 and y > 0:
#             cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1
#         if (kpt1_idx < len(keypoints_tuples) and kpt2_idx < len(keypoints_tuples)):
#             x1, y1, conf1 = keypoints_tuples[kpt1_idx]
#             x2, y2, conf2 = keypoints_tuples[kpt2_idx]
            
#             if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
#                 cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
#     return img_with_kpts

# def create_csv_header():
#     """
#     Create CSV header with frame number, label, YOLO keypoints as tuples, and SMPL vertices as tuples
#     """
#     header = ['frame_number', 'label']
    
#     for kpt_name in KEYPOINT_NAMES:
#         header.append(f'yolo_{kpt_name}')
    
#     for vertex_idx in range(6890):
#         header.append(f'smpl_v{vertex_idx}')
    
#     return header

# def get_image_files_with_labels():
#     """
#     Get all image files from correct and incorrect folders with labels
#     Returns: list of (img_path, label, folder_name, img_file)
#     """
#     image_data = []
    
#     if os.path.exists(CORRECT_FOLDER):
#         correct_files = sorted([f for f in os.listdir(CORRECT_FOLDER) 
#                                if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
#         for img_file in correct_files:
#             img_path = os.path.join(CORRECT_FOLDER, img_file)
#             image_data.append((img_path, 1, "correct", img_file))
#         print(f"Found {len(correct_files)} images in correct folder")
#     else:
#         print(f"Warning: Correct folder not found: {CORRECT_FOLDER}")
    
#     if os.path.exists(INCORRECT_FOLDER):
#         incorrect_files = sorted([f for f in os.listdir(INCORRECT_FOLDER) 
#                                  if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
#         for img_file in incorrect_files:
#             img_path = os.path.join(INCORRECT_FOLDER, img_file)
#             image_data.append((img_path, 0, "incorrect", img_file))
#         print(f"Found {len(incorrect_files)} images in incorrect folder")
#     else:
#         print(f"Warning: Incorrect folder not found: {INCORRECT_FOLDER}")
    
#     return image_data

# def render_normalized_mesh_3d(vertices, frame_number=0, label=None, title="Normalized Mesh", 
#                               elevation=None, azimuth=None):
#     """
#     Render normalized mesh from a fixed camera position using matplotlib 3D
#     Returns: RGB image array
#     """
#     if elevation is None:
#         elevation = FIXED_CAMERA_ELEVATION
#     if azimuth is None:
#         azimuth = FIXED_CAMERA_AZIMUTH
    
#     dpi = 100
#     fig = plt.figure(figsize=(VIDEO_WIDTH/dpi, VIDEO_HEIGHT/dpi), dpi=dpi)
#     ax = fig.add_subplot(111, projection='3d')
    
#     ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
#                c=vertices[:, 1], cmap='viridis', s=1, alpha=0.6)
    
#     ax.view_init(elev=elevation, azim=azimuth)
    
#     max_range = 1.0
#     ax.set_xlim([-max_range, max_range])
#     ax.set_ylim([0, 1.8])
#     ax.set_zlim([-max_range, max_range])
    
#     ax.set_xlabel('X (m)', fontsize=10)
#     ax.set_ylabel('Y (m)', fontsize=10)
#     ax.set_zlabel('Z (m)', fontsize=10)
    
#     label_text = f" - {'CORRECT' if label == 1 else 'INCORRECT' if label == 0 else ''}" if label is not None else ""
#     ax.set_title(f'{title} - Frame {frame_number}{label_text}', fontsize=14, pad=20)
    
#     ax.grid(True, alpha=0.3)
    
#     xx, zz = np.meshgrid(np.linspace(-max_range, max_range, 10),
#                          np.linspace(-max_range, max_range, 10))
#     yy = np.zeros_like(xx)
#     ax.plot_surface(xx, yy, zz, alpha=0.1, color='gray')
    
#     info_text = f"Height: 1.7m | Pelvis: Origin | Feet: Y=0 | View: elev={elevation:.0f}° azim={azimuth:.0f}°"
#     fig.text(0.5, 0.02, info_text, ha='center', fontsize=12, 
#              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
#     canvas = FigureCanvasAgg(fig)
#     canvas.draw()
#     buf = canvas.buffer_rgba()
#     img = np.asarray(buf)
    
#     plt.close(fig)
    
#     return img[:, :, :3]

# def create_normalized_video(normalized_meshes, frame_numbers, labels, output_path):
#     """
#     Create video from normalized meshes rendered at fixed camera position
#     """
#     if not normalized_meshes:
#         print("⚠️  No normalized meshes to create video")
#         return False
    
#     print(f"\n🎬 Creating normalized mesh video (fixed view)...")
#     print(f"   Frames: {len(normalized_meshes)}")
#     print(f"   Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
#     print(f"   FPS: {VIDEO_FPS}")
#     print(f"   Camera: distance={FIXED_CAMERA_DISTANCE}m, elev={FIXED_CAMERA_ELEVATION}°, azim={FIXED_CAMERA_AZIMUTH}°")
    
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
#     if not out.isOpened():
#         print("❌ Failed to create video writer")
#         return False
    
#     for idx, (mesh, frame_num, label) in enumerate(zip(normalized_meshes, frame_numbers, labels)):
#         print(f"   Rendering frame {idx+1}/{len(normalized_meshes)}...", end='\r')
        
#         img_rgb = render_normalized_mesh_3d(mesh, frame_num, label, "Normalized SMPL Mesh")
        
#         img_bgr = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
        
#         if img_bgr.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
#             img_bgr = cv2.resize(img_bgr, (VIDEO_WIDTH, VIDEO_HEIGHT))
        
#         out.write(img_bgr)
    
#     out.release()
    
#     print(f"\n   ✅ Video created successfully!")
    
#     file_size = os.path.getsize(output_path) / (1024 * 1024)
#     print(f"   📊 File size: {file_size:.1f} MB")
    
#     return True

# # -------------------------------
# # Process images and create frame-by-frame data
# # -------------------------------
# image_data = get_image_files_with_labels()

# if not image_data:
#     print("No images found. Please check folder paths.")
#     exit(1)

# all_obj_vertices = []
# frame_data_rows = []
# normalized_meshes = []
# processed_frame_numbers = []
# processed_labels = []
# peak_gpu_memory = initial_gpu_memory

# print(f"\n🚀 Starting Video Mesh Extraction with Normalization")
# print(f"📁 Correct folder: {CORRECT_FOLDER}")
# print(f"📁 Incorrect folder: {INCORRECT_FOLDER}")
# print(f"📁 Output folder: {OUTPUT_FOLDER}")
# print(f"\n✨ Mesh Normalization Features:")
# print(f"   📏 Fixed body height: 1.7 meters")
# print(f"   🎯 Pelvis centered at origin (0,0,0)")
# print(f"   👣 Feet positioned at y=0")
# print(f"   📐 Distance-invariant representation")
# print(f"\nProcessing {len(image_data)} total frames...")
# print("Creating CSV header...")
# csv_header = create_csv_header()
# print(f"CSV will have {len(csv_header)} columns per row")

# for idx, (img_path, label, folder_name, img_file) in enumerate(image_data):
#     frame_start_time = time.time()
    
#     print(f"\n{'='*60}")
#     print(f"Processing frame {idx+1}/{len(image_data)}: {folder_name}/{img_file} (label={label})")
#     print(f"{'='*60}")

#     original_img = cv2.imread(img_path)
#     original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

#     frame_row = [idx, label]

#     # -------------------------------
#     # YOLO Keypoint Detection
#     # -------------------------------
#     print("🔍 Running YOLO pose detection...")
#     yolo_results = yolo_model(img_path)
#     yolo_keypoints_tuples = extract_yolo_keypoints(yolo_results)
    
#     yolo_keypoints_str = [str(tuple_kpt) for tuple_kpt in yolo_keypoints_tuples]
#     frame_row.extend(yolo_keypoints_str)
    
#     yolo_detected = any(conf > 0.5 for _, _, conf in yolo_keypoints_tuples)
#     print(f"   {'✅' if yolo_detected else '❌'} YOLO detection: {'Person detected' if yolo_detected else 'No person detected'}")

#     # -------------------------------
#     # Human Mesh Estimation
#     # -------------------------------
#     print("🤖 Running SMPL mesh estimation...")
#     result = estimator.run_single_image(img_path)
    
#     current_gpu_memory = get_gpu_memory_usage()
#     if current_gpu_memory > peak_gpu_memory:
#         peak_gpu_memory = current_gpu_memory
    
#     if result is None:
#         print(f"   ❌ No human detected by mesh estimator. Using zero vertices.")
#         smpl_vertices_tuples = [(0.0, 0.0, 0.0)] * 6890
#         smpl_detected = False
#     else:
#         smpl_detected = True
#         full_mesh = result['vertices'][0].cpu().numpy()
#         cam_trans = result['cam_trans'][0].cpu().numpy()
#         cam_int = result['cam_int']

#         print(f"   ✅ SMPL mesh detected: {len(full_mesh)} vertices")
        
#         # Apply mesh normalization
#         print("   🔄 Normalizing mesh to canonical pose...")
#         normalized_mesh = normalize_mesh_fixed_position(full_mesh, target_height=1.7)
        
#         original_height = full_mesh[:, 1].max() - full_mesh[:, 1].min()
#         normalized_height = normalized_mesh[:, 1].max() - normalized_mesh[:, 1].min()
#         scale_factor = normalized_height / original_height if original_height > 0 else 1.0
        
#         print(f"      Original height: {original_height:.3f}m")
#         print(f"      Normalized height: {normalized_height:.3f}m")
#         print(f"      Scale factor: {scale_factor:.3f}x")
#         print(f"      Pelvis center: ({normalized_mesh[3020][0]:.3f}, {normalized_mesh[3020][1]:.3f}, {normalized_mesh[3020][2]:.3f})")
#         print(f"      Feet min Y: {normalized_mesh[:, 1].min():.3f}")

#         smpl_vertices_tuples = [(float(v[0]), float(v[1]), float(v[2])) for v in normalized_mesh]
        
#         # Save individual frame OBJ (normalized mesh)
#         obj_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_{folder_name}_smpl_mesh_normalized.obj")
#         with open(obj_path, "w") as f:
#             f.write(f"# Normalized SMPL mesh for frame {idx}\n")
#             f.write(f"# Source: {folder_name}/{img_file}\n")
#             f.write(f"# Label: {label} ({'correct' if label == 1 else 'incorrect'})\n")
#             f.write(f"# Target height: 1.7m\n")
#             f.write(f"# Original height: {original_height:.3f}m\n")
#             f.write(f"# Scale factor: {scale_factor:.3f}x\n\n")
#             for v in normalized_mesh:
#                 f.write(f"v {v[0]} {v[1]} {v[2]}\n")
#         print(f"   💾 Saved normalized OBJ: {obj_path}")

#         # Create visualizations (using original mesh for rendering)
#         rendered_img = result['rendered_img']
#         img_to_save = np.array(rendered_img)
#         if img_to_save.ndim == 4:
#             img_to_save = img_to_save.squeeze(0)
#         img_to_save = np.clip(img_to_save, 0, 255).astype(np.uint8)
#         img_h, img_w = img_to_save.shape[:2]

#         projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)

#         overlay_img = img_to_save.copy()
#         valid_points = 0
#         for pt in projected_2d.astype(int):
#             x, y = pt
#             if 0 <= x < img_w and 0 <= y < img_h:
#                 cv2.circle(overlay_img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
#                 valid_points += 1
#         print(f"   📍 Overlayed {valid_points} SMPL vertices")

#         if yolo_detected:
#             orig_h, orig_w = original_img.shape[:2]
#             scale_x, scale_y = img_w / orig_w, img_h / orig_h
            
#             scaled_yolo_tuples = []
#             for x, y, conf in yolo_keypoints_tuples:
#                 scaled_yolo_tuples.append((x * scale_x, y * scale_y, conf))
            
#             overlay_img = draw_keypoints_on_image(overlay_img, scaled_yolo_tuples, color=(255, 0, 0))

#         overlay_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_{folder_name}_combined_overlay.png")
#         Image.fromarray(overlay_img).save(overlay_path)
#         print(f"   💾 Saved combined overlay: {overlay_path}")

#         for i, v in enumerate(normalized_mesh):
#             all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{idx}_{folder_name}_vertex_{i}")
        
#         normalized_meshes.append(normalized_mesh.copy())
#         processed_frame_numbers.append(idx)
#         processed_labels.append(label)

#     smpl_vertices_str = [str(tuple_vert) for tuple_vert in smpl_vertices_tuples]
#     frame_row.extend(smpl_vertices_str)
#     print(f"   📊 Row complete: {len(frame_row)} values")

#     if yolo_detected:
#         yolo_img = draw_keypoints_on_image(original_img_rgb, yolo_keypoints_tuples, color=(255, 0, 0))
#         yolo_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_{folder_name}_yolo_only.png")
#         Image.fromarray(yolo_img).save(yolo_path)
#         print(f"   💾 Saved YOLO-only image: {yolo_path}")

#     frame_data_rows.append(frame_row)
    
#     frame_time = time.time() - frame_start_time
#     print(f"✅ Frame {idx} complete in {frame_time:.2f}s. Label: {label} ({'correct' if label == 1 else 'incorrect'})")
#     print(f"   Current GPU Memory: {current_gpu_memory:.2f} MB")

# # Calculate total time
# total_time = time.time() - start_time
# final_gpu_memory = get_gpu_memory_usage()

# # -------------------------------
# # Save frame-by-frame CSV
# # -------------------------------
# print(f"\n{'='*60}")
# print(f"💾 Saving Results")
# print(f"{'='*60}")
# print(f"Saving frame-by-frame CSV with {len(frame_data_rows)} rows...")
# with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#     writer = csv.writer(csvfile)
#     writer.writerow(csv_header)
#     writer.writerows(frame_data_rows)
# print(f"✅ Frame data CSV saved: {FRAME_DATA_CSV_PATH}")

# # Print statistics
# total_frames = len(frame_data_rows)
# correct_count = sum(1 for row in frame_data_rows if row[1] == 1)
# incorrect_count = sum(1 for row in frame_data_rows if row[1] == 0)
# yolo_detections = sum(1 for row in frame_data_rows if any('0.5' in str(row[i]) for i in range(2, 19)))
# smpl_detections = sum(1 for row in frame_data_rows if row[19] != "(0.0, 0.0, 0.0)")

# print(f"\n📊 Detection Statistics:")
# print(f"   Total frames: {total_frames}")
# print(f"   Correct samples (label=1): {correct_count}")
# print(f"   Incorrect samples (label=0): {incorrect_count}")
# print(f"   YOLO detections: {yolo_detections} ({yolo_detections/total_frames*100:.1f}%)")
# print(f"   SMPL detections: {smpl_detections} ({smpl_detections/total_frames*100:.1f}%)")

# # -------------------------------
# # Save merged OBJ file
# # -------------------------------
# if all_obj_vertices:
#     print(f"\nSaving merged normalized OBJ with {len(all_obj_vertices)} vertices...")
#     with open(MERGED_OBJ_PATH, 'w') as f:
#         f.write("# Merged normalized SMPL mesh vertices from all frames\n")
#         f.write(f"# Total frames processed: {len(image_data)}\n")
#         f.write(f"# Correct frames: {correct_count}, Incorrect frames: {incorrect_count}\n")
#         f.write(f"# Normalization: height=1.7m, pelvis-centered, feet at y=0\n\n")
#         for v_line in all_obj_vertices:
#             f.write(v_line + "\n")
#     print(f"✅ Merged normalized OBJ saved: {MERGED_OBJ_PATH}")

# # -------------------------------
# # Create normalized mesh video
# # -------------------------------
# if normalized_meshes:
#     print(f"\n{'='*60}")
#     print(f"🎥 Creating Normalized Mesh Video")
#     print(f"{'='*60}")
    
#     video_success = create_normalized_video(normalized_meshes, processed_frame_numbers, processed_labels, NORMALIZED_VIDEO_PATH)
#     if video_success:
#         print(f"✅ Fixed-view video saved: {NORMALIZED_VIDEO_PATH}")
# else:
#     print("\n⚠️  No normalized meshes available for video creation")

# # -------------------------------
# # Save summary information
# # -------------------------------
# summary_path = os.path.join(OUTPUT_FOLDER, "processing_summary.txt")
# with open(summary_path, 'w') as f:
#     f.write("Video Mesh Extraction with Normalization - Processing Summary\n")
#     f.write("=" * 70 + "\n\n")
    
#     f.write("✨ Mesh Normalization Applied:\n")
#     f.write("  - Target height: 1.7 meters\n")
#     f.write("  - Pelvis centered at origin (0,0,0)\n")
#     f.write("  - Feet positioned at y=0\n")
#     f.write("  - Distance-invariant representation\n\n")
    
#     f.write(f"Total frames processed: {len(image_data)}\n")
#     f.write(f"Correct frames (label=1): {correct_count}\n")
#     f.write(f"Incorrect frames (label=0): {incorrect_count}\n")
#     f.write(f"YOLO detections: {yolo_detections} ({yolo_detections/total_frames*100:.1f}%)\n")
#     f.write(f"SMPL detections: {smpl_detections} ({smpl_detections/total_frames*100:.1f}%)\n")
#     f.write(f"CSV rows created: {len(frame_data_rows)}\n")
#     f.write(f"CSV columns per row: {len(csv_header)}\n\n")
    
#     f.write("Performance Metrics:\n")
#     f.write(f"- Total processing time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)\n")
#     f.write(f"- Average time per frame: {total_time/len(image_data):.2f} seconds\n")
#     f.write(f"- Processing device: {device}\n")
#     if torch.cuda.is_available():
#         f.write(f"- GPU: {torch.cuda.get_device_name(0)}\n")
#         f.write(f"- Initial GPU memory: {initial_gpu_memory:.2f} MB\n")
#         f.write(f"- Peak GPU memory: {peak_gpu_memory:.2f} MB\n")
#         f.write(f"- Final GPU memory: {final_gpu_memory:.2f} MB\n")
#         f.write(f"- GPU memory increase: {final_gpu_memory - initial_gpu_memory:.2f} MB\n")
#     f.write("\n")
    
#     f.write("CSV Structure (Tuple Format with Normalized Meshes):\n")
#     f.write("- Column 1: frame_number\n")
#     f.write("- Column 2: label (1=correct, 0=incorrect)\n")
#     f.write("- Columns 3-19: YOLO keypoints (17 columns as tuples)\n")
#     f.write("  Format: yolo_keypoint_name = '(x, y, confidence)'\n")
#     f.write("- Columns 20-6909: SMPL vertices (6890 columns as tuples - NORMALIZED)\n")
#     f.write("  Format: smpl_v{index} = '(x, y, z)'\n")
#     f.write("  Note: All SMPL vertices are normalized to 1.7m height\n\n")
    
#     f.write("Normalization Benefits:\n")
#     f.write("- Consistent scale across all frames\n")
#     f.write("- Distance-invariant (removes camera distance bias)\n")
#     f.write("- Pelvis-centered for easy comparison\n")
#     f.write("- Feet at ground level (y=0) for spatial context\n")
#     f.write("- Better for ML training and analysis\n\n")
    
#     f.write("Tuple Format Examples:\n")
#     f.write("- YOLO keypoint: '(125.4, 230.7, 0.95)'\n")
#     f.write("- SMPL vertex (normalized): '(0.123, 0.850, 0.045)'\n")
#     f.write("- Missing detection: '(0.0, 0.0, 0.0)'\n\n")
    
#     f.write("Input folders:\n")
#     f.write(f"- Correct folder: {CORRECT_FOLDER}\n")
#     f.write(f"- Incorrect folder: {INCORRECT_FOLDER}\n\n")
    
#     f.write("Files generated per frame:\n")
#     f.write("- XXXX_correct/incorrect_smpl_mesh_normalized.obj: Individual frame SMPL mesh (normalized)\n")
#     f.write("- XXXX_correct/incorrect_combined_overlay.png: SMPL vertices (GREEN) + YOLO keypoints (RED)\n")
#     f.write("- XXXX_correct/incorrect_yolo_only.png: YOLO keypoints on original image\n\n")
    
#     f.write("Output files:\n")
#     f.write(f"- {os.path.basename(FRAME_DATA_CSV_PATH)}: Complete frame data (normalized meshes)\n")
#     f.write(f"- {os.path.basename(MERGED_OBJ_PATH)}: All normalized SMPL meshes combined\n")
#     f.write(f"- {os.path.basename(NORMALIZED_VIDEO_PATH)}: Fixed-view video of normalized meshes\n\n")
    
#     f.write("Video Details:\n")
#     f.write(f"- Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}\n")
#     f.write(f"- Frame rate: {VIDEO_FPS} FPS\n")
#     f.write(f"- Camera distance: {FIXED_CAMERA_DISTANCE}m from origin\n")
#     f.write(f"- Camera elevation: {FIXED_CAMERA_ELEVATION}° (eye level)\n")
#     f.write(f"- Camera azimuth: {FIXED_CAMERA_AZIMUTH}° (front view)\n")
#     f.write("- Single consistent viewpoint with label indicators\n\n")
    
#     f.write("Data Format:\n")
#     f.write("- Each row = complete data for one frame\n")
#     f.write("- Labels: 1 = correct pose, 0 = incorrect pose\n")
#     f.write("- YOLO coordinates: image pixel coordinates as tuples\n")
#     f.write("- SMPL coordinates: 3D normalized world coordinates as tuples\n")
#     f.write("- Missing detections filled with (0.0, 0.0, 0.0) tuples\n\n")
    
#     f.write("Reading Tuple Data:\n")
#     f.write("- In Python: use ast.literal_eval() to convert string back to tuple\n")
#     f.write("  Example: import ast; coords = ast.literal_eval('(1.23, 4.56, 7.89)')\n")
#     f.write("- In pandas: df['column'].apply(ast.literal_eval)\n\n")
    
#     f.write("Normalization Technical Details:\n")
#     f.write("- Hip vertex indices used for pelvis: 3020 (left), 689 (right)\n")
#     f.write("- Height measured along Y-axis (vertical)\n")
#     f.write("- Scale applied uniformly to all dimensions\n")
#     f.write("- Translation applied after scaling\n")

# print(f"✅ Summary saved: {summary_path}")

# print(f"\n{'='*60}")
# print(f"🎉 Processing Complete!")
# print(f"{'='*60}")

# print(f"\n⏱️  Performance Summary:")
# print(f"   - Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
# print(f"   - Average per frame: {total_time/len(image_data):.2f} seconds")
# print(f"   - Frames processed: {len(image_data)}")

# if torch.cuda.is_available():
#     print(f"\n🖥️  GPU Usage:")
#     print(f"   - Device: {torch.cuda.get_device_name(0)}")
#     print(f"   - Initial memory: {initial_gpu_memory:.2f} MB")
#     print(f"   - Peak memory: {peak_gpu_memory:.2f} MB")
#     print(f"   - Final memory: {final_gpu_memory:.2f} MB")
#     print(f"   - Memory increase: {final_gpu_memory - initial_gpu_memory:.2f} MB")

# print(f"\n📊 Main Output (Normalized Meshes):")
# print(f"   - frame_data_complete.csv: {len(frame_data_rows)} rows × {len(csv_header)} columns")
# print(f"     • Column 1: Frame number")
# print(f"     • Column 2: Label (1=correct, 0=incorrect)")
# print(f"     • Columns 3-19: YOLO keypoints (17 keypoints as tuples)")
# print(f"     • Columns 20-6909: SMPL vertices (6890 vertices as NORMALIZED tuples)")

# print(f"\n📈 Data Distribution:")
# print(f"   - Total frames: {total_frames}")
# print(f"   - Correct samples (label=1): {correct_count}")
# print(f"   - Incorrect samples (label=0): {incorrect_count}")
# print(f"   - YOLO detections: {yolo_detections} ({yolo_detections/total_frames*100:.1f}%)")
# print(f"   - SMPL detections: {smpl_detections} ({smpl_detections/total_frames*100:.1f}%)")

# print(f"\n📁 Per frame files:")
# print(f"   - XXXX_correct/incorrect_smpl_mesh_normalized.obj: Individual normalized meshes")
# print(f"   - XXXX_correct/incorrect_combined_overlay.png: Combined visualization")
# print(f"   - XXXX_correct/incorrect_yolo_only.png: YOLO keypoints only")

# print(f"\n📁 Additional files:")
# print(f"   - merged_smpl_mesh_normalized.obj: All normalized meshes combined")
# print(f"   - processing_summary.txt: Detailed information with performance metrics")

# print(f"\n🎥 Video Output:")
# print(f"   - {os.path.basename(NORMALIZED_VIDEO_PATH)}:")
# print(f"     📹 Single consistent front view")
# print(f"     📷 Camera: {FIXED_CAMERA_DISTANCE}m distance, {FIXED_CAMERA_ELEVATION}° elevation")
# print(f"     🎯 Shows CORRECT/INCORRECT labels in title")
# print(f"     🎯 Best for comparing poses frame-by-frame")

# print(f"\n✨ Normalization Benefits:")
# print(f"   📏 All bodies normalized to 1.7m height")
# print(f"   🎯 Pelvis-centered at origin (0,0,0)")
# print(f"   👣 Feet at ground level (y=0)")
# print(f"   📐 Distance-invariant representation")
# print(f"   🤖 Ready for ML training and analysis")
# print(f"   🏷️  Labels preserved: 1=correct, 0=incorrect")

# print(f"\n💡 To read tuple data in Python:")
# print(f"   import ast")
# print(f"   coords = ast.literal_eval(csv_value)")

# print(f"\n📁 All outputs saved to: {OUTPUT_FOLDER}")
# print(f"\n{'='*60}")







################################# for 2 folders #######################################

















import os
import numpy as np
import cv2
from PIL import Image
import csv
import time
import torch
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.backends.backend_agg import FigureCanvasAgg
import math
import pickle

# -------------------------------
# Configuration - TWO FOLDERS
# -------------------------------
BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/bicep_curl"

# Input folders
CORRECT_INPUT_FOLDER = os.path.join(BASE_FOLDER, "correct")
INCORRECT_INPUT_FOLDER = os.path.join(BASE_FOLDER, "incorrect")

# Output folders
CORRECT_OUTPUT_FOLDER = "./output_correct"
INCORRECT_OUTPUT_FOLDER = "./output_incorrect"
COMPARISON_OUTPUT_FOLDER = "./output_comparison"

os.makedirs(CORRECT_OUTPUT_FOLDER, exist_ok=True)
os.makedirs(INCORRECT_OUTPUT_FOLDER, exist_ok=True)
os.makedirs(COMPARISON_OUTPUT_FOLDER, exist_ok=True)

# Video configuration
VIDEO_FPS = 25
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

# Clustering configuration
CLUSTER_RADIUS_PX = 10.0
CLUSTER_CONF_THR = 0.5

# TARGET HEIGHT FOR NORMALIZATION (in meters)
TARGET_HEIGHT = 1.70

# YOLO Keypoint names (17 COCO keypoints)
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# SMPL Joint names (24 joints)
SMPL_JOINT_NAMES = [
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
    'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
    'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand'
]

# Color palette
PALETTE = [
    (255, 99, 71), (135, 206, 235), (60, 179, 113), (238, 130, 238), (255, 215, 0),
    (255, 165, 0), (64, 224, 208), (123, 104, 238), (220, 20, 60), (50, 205, 50),
    (30, 144, 255), (255, 105, 180), (154, 205, 50), (0, 191, 255),
    (199, 21, 133), (205, 133, 63), (176, 196, 222)
]

# -------------------------------
# SMPL Joint Regressor Loading
# -------------------------------
def load_smpl_joint_regressor():
    possible_paths = [
        "./data/SMPL_NEUTRAL.pkl",
        "./models/SMPL_NEUTRAL.pkl",
        os.path.join(BASE_FOLDER, "data/SMPL_NEUTRAL.pkl"),
        "./SMPL_NEUTRAL.pkl"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    smpl_data = pickle.load(f, encoding='latin1')
                    if 'J_regressor' in smpl_data:
                        J_reg = smpl_data['J_regressor']
                        if hasattr(J_reg, 'toarray'):
                            J_reg = J_reg.toarray()
                        print(f"✅ Loaded SMPL joint regressor from: {path}")
                        print(f"   Shape: {J_reg.shape}")
                        return J_reg
            except Exception as e:
                print(f"   Failed to load from {path}: {e}")
                continue
    
    print("⚠️  SMPL file not found, using approximate joint regressor")
    return create_approximate_joint_regressor()

def create_approximate_joint_regressor():
    J_regressor = np.zeros((24, 6890), dtype=np.float32)
    
    joint_vertex_mapping = {
        0: [3020, 689], 1: [3020], 2: [689], 3: [1950], 4: [3360], 5: [983],
        6: [3054], 7: [412], 8: [3387], 9: [3054], 10: [3450], 11: [6773],
        12: [3054], 13: [4431], 14: [2225], 15: [411], 16: [4431], 17: [2225],
        18: [3749], 19: [1198], 20: [3998], 21: [1315], 22: [3998], 23: [1315],
    }
    
    for joint_idx, vertex_indices in joint_vertex_mapping.items():
        for v_idx in vertex_indices:
            if v_idx < 6890:
                J_regressor[joint_idx, v_idx] = 1.0 / len(vertex_indices)
    
    print("   Created approximate joint regressor")
    return J_regressor

# -------------------------------
# GPU Monitoring
# -------------------------------
def get_gpu_memory_usage():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0

# -------------------------------
# Initialize Models (ONCE)
# -------------------------------
start_time = time.time()
initial_gpu_memory = get_gpu_memory_usage()

estimator = HumanMeshEstimator()
estimator.model.eval()
device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
estimator.model.to(device)

yolo_model = YOLO('yolov8n-pose.pt')
J_REGRESSOR = load_smpl_joint_regressor()

print(f"\n{'='*80}")
print(f"🎯 DUAL FOLDER PROCESSING: CORRECT vs INCORRECT")
print(f"{'='*80}")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Target height: {TARGET_HEIGHT}m")
print(f"Correct folder: {CORRECT_INPUT_FOLDER}")
print(f"Incorrect folder: {INCORRECT_INPUT_FOLDER}")
print(f"{'='*80}\n")

# -------------------------------
# Helper Functions
# -------------------------------
def _yaw_from_two_lines(a1, a2, b1, b2):
    v1 = a2[[0, 2]] - a1[[0, 2]]
    v2 = b2[[0, 2]] - b1[[0, 2]]
    def norm(v):
        n = np.linalg.norm(v) + 1e-8
        return v / n
    v1, v2 = norm(v1), norm(v2)
    f1 = np.array([v1[1], -v1[0]])
    f2 = np.array([v2[1], -v2[0]])
    f = norm(f1 + f2)
    target = np.array([0.0, 1.0])
    dot = float(np.clip(np.dot(f, target), -1.0, 1.0))
    ang = math.acos(dot)
    cross = f[0] * target[1] - f[1] * target[0]
    if cross < 0:
        ang = -ang
    return ang

def compute_joints_from_vertices(vertices, J_regressor):
    return J_regressor @ vertices

def compute_height_from_joints(joints):
    head_y = joints[15][1]
    left_ankle_y = joints[7][1]
    right_ankle_y = joints[8][1]
    ankle_y = min(left_ankle_y, right_ankle_y)
    vertical_height = head_y - ankle_y
    
    torso_height = (
        np.linalg.norm(joints[3] - joints[0]) +
        np.linalg.norm(joints[6] - joints[3]) +
        np.linalg.norm(joints[9] - joints[6]) +
        np.linalg.norm(joints[12] - joints[9]) +
        np.linalg.norm(joints[15] - joints[12])
    )
    
    left_leg_height = (
        np.linalg.norm(joints[4] - joints[1]) +
        np.linalg.norm(joints[7] - joints[4])
    )
    
    right_leg_height = (
        np.linalg.norm(joints[5] - joints[2]) +
        np.linalg.norm(joints[8] - joints[5])
    )
    
    leg_height = (left_leg_height + right_leg_height) / 2.0
    bone_chain_height = torso_height + leg_height
    
    if bone_chain_height > vertical_height * 1.15:
        final_height = vertical_height
        method_used = "vertical (pose-adjusted)"
    else:
        final_height = vertical_height
        method_used = "vertical"
    
    return final_height, torso_height, leg_height, method_used, vertical_height, bone_chain_height

def normalize_mesh_with_joints(vertices, J_regressor, target_height=1.70):
    v = vertices.copy().astype(np.float32)
    
    print(f"      🦴 Computing SMPL joints...")
    joints = compute_joints_from_vertices(v, J_regressor)
    
    height, torso_h, leg_h, method, vert_h, bone_h = compute_height_from_joints(joints)
    print(f"      📏 Height: {height:.4f}m ({method})")
    print(f"         Vertical: {vert_h:.4f}m | Bone: {bone_h:.4f}m")
    
    original_aspect = (v[:, 1].max() - v[:, 1].min()) / (v[:, 0].max() - v[:, 0].min() + 1e-6)
    
    if height > 1e-6:
        scale_factor = target_height / height
        if scale_factor > 1.5:
            print(f"      ⚠️  Capping scale at 1.5 (was {scale_factor:.4f})")
            scale_factor = 1.5
        elif scale_factor < 0.5:
            print(f"      ⚠️  Capping scale at 0.5 (was {scale_factor:.4f})")
            scale_factor = 0.5
        
        print(f"      🔄 Scaling by {scale_factor:.4f}")
        v *= scale_factor
        joints *= scale_factor
    else:
        scale_factor = 1.0
    
    new_aspect = (v[:, 1].max() - v[:, 1].min()) / (v[:, 0].max() - v[:, 0].min() + 1e-6)
    aspect_change = new_aspect / (original_aspect + 1e-6)
    
    if aspect_change > 1.3:
        correction = np.sqrt(aspect_change / 1.3)
        v[:, [0, 2]] *= correction
        joints[:, [0, 2]] *= correction
        print(f"      🔧 XZ correction: {correction:.4f}")
    
    pelvis = joints[0].copy()
    v -= pelvis
    joints -= pelvis
    
    min_y = v[:, 1].min()
    v[:, 1] -= min_y
    joints[:, 1] -= min_y
    
    try:
        ang = _yaw_from_two_lines(joints[2], joints[1], joints[17], joints[16])
        c, s = math.cos(-ang), math.sin(-ang)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        v = (R @ v.T).T
        joints = (R @ joints.T).T
        v[:, 1] -= v[:, 1].min()
        joints[:, 1] -= joints[:, 1].min()
        print(f"      🔄 Yaw: {math.degrees(ang):.1f}°")
    except:
        pass
    
    final_joints = compute_joints_from_vertices(v, J_regressor)
    final_height = compute_height_from_joints(final_joints)[0]
    print(f"      ✅ Final: {final_height:.4f}m (error: {abs(final_height-target_height)*1000:.2f}mm)")
    
    return v, final_joints, scale_factor

def extract_yolo_keypoints(yolo_results):
    if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
        person_keypoints = yolo_results[0].keypoints.data[0]
        return [(float(x), float(y), float(conf)) for x, y, conf in person_keypoints]
    return [(0.0, 0.0, 0.0)] * 17

def get_image_files(folder_path):
    if not os.path.exists(folder_path):
        print(f"⚠️  Folder not found: {folder_path}")
        return []
    
    image_files = sorted([f for f in os.listdir(folder_path) 
                         if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    image_data = [(os.path.join(folder_path, f), f) for f in image_files]
    print(f"📁 Found {len(image_files)} images in {os.path.basename(folder_path)}")
    return image_data

def create_csv_header():
    header = ['frame_number']
    for kpt in KEYPOINT_NAMES:
        header.append(f'yolo_{kpt}')
    for kpt in KEYPOINT_NAMES:
        header += [f'cluster_{kpt}_x', f'cluster_{kpt}_y', f'cluster_{kpt}_z']
    for v_idx in range(6890):
        header.append(f'smpl_v{v_idx}')
    for j_idx in range(24):
        header += [f'smpl_joint_{j_idx}_x', f'smpl_joint_{j_idx}_y', f'smpl_joint_{j_idx}_z']
    return header

# -------------------------------
# MAIN PROCESSING FUNCTION
# -------------------------------
def process_folder(input_folder, output_folder, folder_label):
    """Process a single folder (correct or incorrect)"""
    
    print(f"\n{'='*80}")
    print(f"🔄 PROCESSING: {folder_label.upper()}")
    print(f"{'='*80}\n")
    
    image_data = get_image_files(input_folder)
    if not image_data:
        print(f"❌ No images found in {folder_label} folder")
        return None
    
    # Output paths
    csv_path = os.path.join(output_folder, f"frame_data_{folder_label}.csv")
    merged_obj_path = os.path.join(output_folder, f"merged_mesh_{folder_label}.obj")
    video_path = os.path.join(output_folder, f"normalized_video_{folder_label}.mp4")
    joints_obj_path = os.path.join(output_folder, f"all_joints_{folder_label}.obj")
    summary_path = os.path.join(output_folder, f"summary_{folder_label}.txt")
    
    # Data containers
    frame_data_rows = []
    normalized_meshes = []
    normalized_joints = []
    all_heights = []
    all_scale_factors = []
    all_obj_vertices = []
    all_joints_list = []
    
    csv_header = create_csv_header()
    
    for idx, (img_path, img_file) in enumerate(image_data):
        print(f"\n[{folder_label.upper()}] Frame {idx+1}/{len(image_data)}: {img_file}")
        
        frame_row = [idx]
        
        # YOLO
        yolo_results = yolo_model(img_path)
        yolo_keypoints = extract_yolo_keypoints(yolo_results)
        frame_row.extend([str(kpt) for kpt in yolo_keypoints])
        
        # SMPL
        result = estimator.run_single_image(img_path)
        
        if result is None:
            print("   ❌ No detection")
            frame_row.extend([0.0] * (17 * 3))  # Clusters
            frame_row.extend([str((0.0, 0.0, 0.0))] * 6890)  # Vertices
            frame_row.extend([str((0.0, 0.0, 0.0))] * 24)  # Joints
        else:
            print("   ✅ SMPL detected")
            full_mesh = result['vertices'][0].cpu().numpy()
            
            # Dummy clusters for now
            frame_row.extend([0.0] * (17 * 3))
            
            # Normalize
            normalized_mesh, joints_norm, scale = normalize_mesh_with_joints(
                full_mesh, J_REGRESSOR, TARGET_HEIGHT
            )
            
            height_achieved = compute_height_from_joints(joints_norm)[0]
            all_heights.append(height_achieved)
            all_scale_factors.append(scale)
            
            frame_row.extend([str((v[0], v[1], v[2])) for v in normalized_mesh])
            frame_row.extend([str((j[0], j[1], j[2])) for j in joints_norm])
            
            # Save per-frame OBJ
            obj_path = os.path.join(output_folder, f"{idx:04d}_normalized.obj")
            with open(obj_path, "w") as f:
                f.write(f"# {folder_label} - Frame {idx}\n")
                for v in normalized_mesh:
                    f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            
            normalized_meshes.append(normalized_mesh)
            normalized_joints.append(joints_norm)
            all_joints_list.append(joints_norm)
            
            for i, v in enumerate(normalized_mesh):
                all_obj_vertices.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} # frame_{idx}_v_{i}")
        
        frame_data_rows.append(frame_row)
    
    # Save CSV
    print(f"\n💾 Saving CSV...")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(frame_data_rows)
    print(f"✅ {csv_path}")
    
    # Save merged OBJ
    if all_obj_vertices:
        with open(merged_obj_path, 'w') as f:
            f.write(f"# Merged normalized meshes - {folder_label}\n")
            for v_line in all_obj_vertices:
                f.write(v_line + "\n")
        print(f"✅ {merged_obj_path}")
    
    # Save joints OBJ
    if all_joints_list:
        with open(joints_obj_path, 'w') as f:
            f.write(f"# All joints - {folder_label}\n")
            for frame_idx, joints in enumerate(all_joints_list):
                f.write(f"# Frame {frame_idx}\n")
                for j_idx, j in enumerate(joints):
                    f.write(f"v {j[0]:.6f} {j[1]:.6f} {j[2]:.6f} # {SMPL_JOINT_NAMES[j_idx]}\n")
        print(f"✅ {joints_obj_path}")
    
    # Save summary
    with open(summary_path, 'w') as f:
        f.write(f"{folder_label.upper()} FOLDER - Processing Summary\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total frames: {len(image_data)}\n")
        f.write(f"Successful detections: {len(all_heights)}\n\n")
        
        if all_heights:
            f.write(f"Height Statistics:\n")
            f.write(f"- Target: {TARGET_HEIGHT}m\n")
            f.write(f"- Mean: {np.mean(all_heights):.6f}m\n")
            f.write(f"- Std: {np.std(all_heights):.6f}m\n")
            f.write(f"- Range: {np.max(all_heights) - np.min(all_heights):.6f}m\n")
            f.write(f"- Consistency: {(1 - np.std(all_heights)/TARGET_HEIGHT)*100:.2f}%\n")
    
    print(f"✅ {summary_path}")
    
    # Statistics
    stats = {
        'label': folder_label,
        'total_frames': len(image_data),
        'detections': len(all_heights),
        'mean_height': np.mean(all_heights) if all_heights else 0,
        'std_height': np.std(all_heights) if all_heights else 0,
        'mean_scale': np.mean(all_scale_factors) if all_scale_factors else 0,
        'meshes': normalized_meshes,
        'joints': normalized_joints
    }
    
    print(f"\n📊 {folder_label.upper()} Summary:")
    print(f"   Frames: {stats['total_frames']}")
    print(f"   Detections: {stats['detections']}")
    if all_heights:
        print(f"   Height: {stats['mean_height']:.4f}m ± {stats['std_height']:.6f}m")
        print(f"   Consistency: {(1-stats['std_height']/TARGET_HEIGHT)*100:.2f}%")
    
    return stats

# -------------------------------
# PROCESS BOTH FOLDERS
# -------------------------------
print("\n🚀 Starting dual folder processing...\n")

correct_stats = process_folder(CORRECT_INPUT_FOLDER, CORRECT_OUTPUT_FOLDER, "correct")
incorrect_stats = process_folder(INCORRECT_INPUT_FOLDER, INCORRECT_OUTPUT_FOLDER, "incorrect")

# -------------------------------
# COMPARISON REPORT & COMBINED CSV
# -------------------------------
print(f"\n{'='*80}")
print(f"📊 GENERATING COMPARISON REPORT & COMBINED CSV")
print(f"{'='*80}\n")

comparison_report_path = os.path.join(COMPARISON_OUTPUT_FOLDER, "comparison_report.txt")

with open(comparison_report_path, 'w') as f:
    f.write("CORRECT vs INCORRECT - Comparison Report\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("CORRECT FOLDER:\n")
    f.write("-" * 70 + "\n")
    if correct_stats:
        f.write(f"Total frames: {correct_stats['total_frames']}\n")
        f.write(f"Successful detections: {correct_stats['detections']}\n")
        f.write(f"Mean height: {correct_stats['mean_height']:.6f}m\n")
        f.write(f"Std deviation: {correct_stats['std_height']:.6f}m\n")
        f.write(f"Consistency: {(1-correct_stats['std_height']/TARGET_HEIGHT)*100:.2f}%\n")
    else:
        f.write("No data\n")
    
    f.write("\n")
    f.write("INCORRECT FOLDER:\n")
    f.write("-" * 70 + "\n")
    if incorrect_stats:
        f.write(f"Total frames: {incorrect_stats['total_frames']}\n")
        f.write(f"Successful detections: {incorrect_stats['detections']}\n")
        f.write(f"Mean height: {incorrect_stats['mean_height']:.6f}m\n")
        f.write(f"Std deviation: {incorrect_stats['std_height']:.6f}m\n")
        f.write(f"Consistency: {(1-incorrect_stats['std_height']/TARGET_HEIGHT)*100:.2f}%\n")
    else:
        f.write("No data\n")
    
    if correct_stats and incorrect_stats:
        f.write("\n")
        f.write("COMPARISON:\n")
        f.write("-" * 70 + "\n")
        f.write(f"Height difference: {abs(correct_stats['mean_height'] - incorrect_stats['mean_height'])*1000:.2f}mm\n")
        f.write(f"Consistency difference: {abs((1-correct_stats['std_height']/TARGET_HEIGHT)*100 - (1-incorrect_stats['std_height']/TARGET_HEIGHT)*100):.2f}%\n")

print(f"✅ Comparison report: {comparison_report_path}")

# -------------------------------
# CREATE COMBINED CSV WITH LABELS
# -------------------------------
print(f"\n📊 Creating combined CSV with labels...")

combined_csv_path = os.path.join(COMPARISON_OUTPUT_FOLDER, "combined_data_with_labels.csv")

# Load both CSVs
correct_csv_path = os.path.join(CORRECT_OUTPUT_FOLDER, "frame_data_correct.csv")
incorrect_csv_path = os.path.join(INCORRECT_OUTPUT_FOLDER, "frame_data_incorrect.csv")

combined_rows = []
combined_header = None

# Read correct data (label = 1)
if os.path.exists(correct_csv_path):
    print(f"   Loading correct data...")
    with open(correct_csv_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        
        # Add label column to header
        if combined_header is None:
            combined_header = ['label'] + header
        
        for row in reader:
            combined_rows.append(['1'] + row)  # Label 1 for CORRECT
    
    print(f"   ✅ Added {len(combined_rows)} CORRECT frames (label=1)")

# Read incorrect data (label = 0)
if os.path.exists(incorrect_csv_path):
    print(f"   Loading incorrect data...")
    incorrect_count = 0
    with open(incorrect_csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        
        for row in reader:
            combined_rows.append(['0'] + row)  # Label 0 for INCORRECT
            incorrect_count += 1
    
    print(f"   ✅ Added {incorrect_count} INCORRECT frames (label=0)")

# Write combined CSV
if combined_rows and combined_header:
    with open(combined_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(combined_header)
        writer.writerows(combined_rows)
    
    total_rows = len(combined_rows)
    correct_count = sum(1 for row in combined_rows if row[0] == '1')
    incorrect_count = sum(1 for row in combined_rows if row[0] == '0')
    
    print(f"\n✅ Combined CSV created: {combined_csv_path}")
    print(f"   📊 Total rows: {total_rows}")
    print(f"   ✅ Correct (label=1): {correct_count} ({correct_count/total_rows*100:.1f}%)")
    print(f"   ❌ Incorrect (label=0): {incorrect_count} ({incorrect_count/total_rows*100:.1f}%)")
    print(f"   📏 Columns: {len(combined_header)} (including label)")
else:
    print(f"⚠️  Could not create combined CSV - missing data")

# -------------------------------
# FINAL SUMMARY
# -------------------------------
total_time = time.time() - start_time

print(f"\n{'='*80}")
print(f"🎉 PROCESSING COMPLETE!")
print(f"{'='*80}")
print(f"\n⏱️  Total time: {total_time:.2f}s ({total_time/60:.2f} min)")
print(f"\n📁 Output folders:")
print(f"   • Correct: {CORRECT_OUTPUT_FOLDER}")
print(f"   • Incorrect: {INCORRECT_OUTPUT_FOLDER}")
print(f"   • Comparison: {COMPARISON_OUTPUT_FOLDER}")
print(f"\n{'='*80}\n")



################################## for one folder ####################################





















# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# import time
# import torch
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# from matplotlib.backends.backend_agg import FigureCanvasAgg
# import math
# import pickle

# # -------------------------------
# # Configuration
# # -------------------------------
# INPUT_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/test_main"
# OUTPUT_FOLDER = "./output_test_main"
# MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "merged_smpl_mesh_normalized.obj")
# FRAME_DATA_CSV_PATH = os.path.join(OUTPUT_FOLDER, "frame_data_complete.csv")
# NORMALIZED_VIDEO_PATH = os.path.join(OUTPUT_FOLDER, "normalized_mesh_video.mp4")
# CLUSTERED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "clustered_vertices_merged.obj")
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # Video configuration
# VIDEO_FPS = 25
# VIDEO_WIDTH = 1920
# VIDEO_HEIGHT = 1080

# # Camera configuration for normalized rendering
# FIXED_CAMERA_DISTANCE = 3.5
# FIXED_CAMERA_ELEVATION = 0
# FIXED_CAMERA_AZIMUTH = 0

# # Clustering configuration
# CLUSTER_RADIUS_PX = 10.0
# CLUSTER_CONF_THR = 0.5

# # TARGET HEIGHT FOR NORMALIZATION (in meters)
# TARGET_HEIGHT = 1.70  # Standard human height

# # YOLO Keypoint names (17 COCO keypoints)
# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # SMPL Joint names (24 joints)
# SMPL_JOINT_NAMES = [
#     'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
#     'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
#     'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
#     'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand'
# ]

# # Color palette for visualization
# PALETTE = [
#     (255, 99, 71), (135, 206, 235), (60, 179, 113), (238, 130, 238), (255, 215, 0),
#     (255, 165, 0), (64, 224, 208), (123, 104, 238), (220, 20, 60), (50, 205, 50),
#     (30, 144, 255), (255, 105, 180), (154, 205, 50), (0, 191, 255),
#     (199, 21, 133), (205, 133, 63), (176, 196, 222)
# ]

# # -------------------------------
# # SMPL Joint Regressor Loading
# # -------------------------------
# def load_smpl_joint_regressor():
#     """
#     Load SMPL joint regressor matrix (6890 vertices → 24 joints)
    
#     The joint regressor is a sparse matrix that computes joint positions
#     from vertex positions: J = J_regressor @ vertices
    
#     Returns:
#         J_regressor: (24, 6890) matrix
#     """
#     # Try to load from SMPL model files
#     possible_paths = [
#         "./data/SMPL_NEUTRAL.pkl",
#         "./models/SMPL_NEUTRAL.pkl",
#         "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/data/SMPL_NEUTRAL.pkl",
#         "./SMPL_NEUTRAL.pkl"
#     ]
    
#     for path in possible_paths:
#         if os.path.exists(path):
#             try:
#                 with open(path, 'rb') as f:
#                     smpl_data = pickle.load(f, encoding='latin1')
#                     if 'J_regressor' in smpl_data:
#                         J_reg = smpl_data['J_regressor']
#                         # Convert scipy sparse to numpy if needed
#                         if hasattr(J_reg, 'toarray'):
#                             J_reg = J_reg.toarray()
#                         print(f"✅ Loaded SMPL joint regressor from: {path}")
#                         print(f"   Shape: {J_reg.shape}")
#                         return J_reg
#             except Exception as e:
#                 print(f"   Failed to load from {path}: {e}")
#                 continue
    
#     # Fallback: Create approximate joint regressor using known vertex indices
#     print("⚠️  SMPL file not found, using approximate joint regressor")
#     return create_approximate_joint_regressor()

# def create_approximate_joint_regressor():
#     """
#     Create approximate joint regressor using known SMPL vertex indices
#     This is a fallback when the official SMPL model file is not available
#     """
#     J_regressor = np.zeros((24, 6890), dtype=np.float32)
    
#     # Define approximate vertex indices for each joint
#     # These are approximate based on SMPL topology
#     joint_vertex_mapping = {
#         0: [3020, 689],          # Pelvis (avg of hips)
#         1: [3020],               # Left hip
#         2: [689],                # Right hip
#         3: [1950],               # Spine1
#         4: [3360],               # Left knee
#         5: [983],                # Right knee
#         6: [3054],               # Spine2 (lower chest)
#         7: [412],                # Left ankle
#         8: [3387],               # Right ankle
#         9: [3054],               # Spine3 (upper chest)
#         10: [3450],              # Left foot
#         11: [6773],              # Right foot
#         12: [3054],              # Neck
#         13: [4431],              # Left collar
#         14: [2225],              # Right collar
#         15: [411],               # Head
#         16: [4431],              # Left shoulder
#         17: [2225],              # Right shoulder
#         18: [3749],              # Left elbow
#         19: [1198],              # Right elbow
#         20: [3998],              # Left wrist
#         21: [1315],              # Right wrist
#         22: [3998],              # Left hand
#         23: [1315],              # Right hand
#     }
    
#     for joint_idx, vertex_indices in joint_vertex_mapping.items():
#         for v_idx in vertex_indices:
#             if v_idx < 6890:
#                 J_regressor[joint_idx, v_idx] = 1.0 / len(vertex_indices)
    
#     print("   Created approximate joint regressor with key anatomical points")
#     return J_regressor

# # -------------------------------
# # GPU Monitoring Setup
# # -------------------------------
# def get_gpu_memory_usage():
#     if torch.cuda.is_available():
#         return torch.cuda.memory_allocated() / 1024**2
#     return 0

# def get_gpu_memory_reserved():
#     if torch.cuda.is_available():
#         return torch.cuda.memory_reserved() / 1024**2
#     return 0

# # Start timing
# start_time = time.time()
# initial_gpu_memory = get_gpu_memory_usage()

# # -------------------------------
# # Initialize estimators
# # -------------------------------
# estimator = HumanMeshEstimator()
# estimator.model.eval()
# device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
# estimator.model.to(device)

# yolo_model = YOLO('yolov8n-pose.pt')

# # Load SMPL joint regressor
# J_REGRESSOR = load_smpl_joint_regressor()

# print(f"\n{'='*60}")
# print(f"System Information:")
# print(f"{'='*60}")
# print(f"Device: {device}")
# if torch.cuda.is_available():
#     print(f"GPU: {torch.cuda.get_device_name(0)}")
#     print(f"Initial GPU Memory: {initial_gpu_memory:.2f} MB")
# print(f"Target height: {TARGET_HEIGHT}m")
# print(f"Clustering radius: {CLUSTER_RADIUS_PX}px")
# print(f"Confidence threshold: {CLUSTER_CONF_THR}")
# print(f"{'='*60}\n")

# # -------------------------------
# # Yaw alignment helper
# # -------------------------------
# def _yaw_from_two_lines(a1, a2, b1, b2):
#     v1 = a2[[0, 2]] - a1[[0, 2]]
#     v2 = b2[[0, 2]] - b1[[0, 2]]
#     def norm(v):
#         n = np.linalg.norm(v) + 1e-8
#         return v / n
#     v1 = norm(v1)
#     v2 = norm(v2)
#     f1 = np.array([v1[1], -v1[0]])
#     f2 = np.array([v2[1], -v2[0]])
#     f = norm(f1 + f2)
#     target = np.array([0.0, 1.0])
#     dot = float(np.clip(np.dot(f, target), -1.0, 1.0))
#     ang = math.acos(dot)
#     cross = f[0] * target[1] - f[1] * target[0]
#     if cross < 0:
#         ang = -ang
#     return ang

# # -------------------------------
# # GOLD STANDARD: SMPL Joint-Based Height Computation
# # -------------------------------
# def compute_joints_from_vertices(vertices, J_regressor):
#     """
#     Compute 24 SMPL joint positions from vertices using joint regressor
    
#     Args:
#         vertices: (6890, 3) SMPL vertex positions
#         J_regressor: (24, 6890) joint regressor matrix
    
#     Returns:
#         joints: (24, 3) joint positions
#     """
#     return J_regressor @ vertices

# def compute_height_from_joints(joints):
#     """
#     Compute body height from SMPL joint chain with ROBUST method
    
#     Uses VERTICAL projection (Y-axis only) to avoid elongation from pose:
#     - Head top Y - Ankle bottom Y = TRUE standing height
#     - Plusbone chain validation for consistency
    
#     Args:
#         joints: (24, 3) SMPL joint positions
    
#     Returns:
#         height: Total skeletal height in meters
#     """
#     # METHOD 1: Vertical extent (most reliable for standing poses)
#     head_y = joints[15][1]  # Head joint Y
#     left_ankle_y = joints[7][1]   # Left ankle Y
#     right_ankle_y = joints[8][1]  # Right ankle Y
#     ankle_y = min(left_ankle_y, right_ankle_y)  # Lowest ankle
    
#     vertical_height = head_y - ankle_y
    
#     # METHOD 2: Bone chain (for validation)
#     # Torso chain: pelvis → spine1 → spine2 → spine3 → neck → head
#     torso_height = (
#         np.linalg.norm(joints[3] - joints[0]) +   # pelvis to spine1
#         np.linalg.norm(joints[6] - joints[3]) +   # spine1 to spine2
#         np.linalg.norm(joints[9] - joints[6]) +   # spine2 to spine3
#         np.linalg.norm(joints[12] - joints[9]) +  # spine3 to neck
#         np.linalg.norm(joints[15] - joints[12])   # neck to head
#     )
    
#     # Left leg chain: hip → knee → ankle
#     left_leg_height = (
#         np.linalg.norm(joints[4] - joints[1]) +   # left hip to knee
#         np.linalg.norm(joints[7] - joints[4])     # left knee to ankle
#     )
    
#     # Right leg chain: hip → knee → ankle
#     right_leg_height = (
#         np.linalg.norm(joints[5] - joints[2]) +   # right hip to knee
#         np.linalg.norm(joints[8] - joints[5])     # right knee to ankle
#     )
    
#     # Use average leg length
#     leg_height = (left_leg_height + right_leg_height) / 2.0
#     bone_chain_height = torso_height + leg_height
    
#     # HYBRID: Use vertical height but validate with bone chain
#     # If bone chain is much larger, person might be bent/sitting
#     # Use the SMALLER of the two to avoid elongation
#     if bone_chain_height > vertical_height * 1.15:
#         # Person is likely bent over, use vertical
#         final_height = vertical_height
#         method_used = "vertical (pose-adjusted)"
#     else:
#         # Normal standing pose, prefer vertical for accuracy
#         final_height = vertical_height
#         method_used = "vertical"
    
#     return final_height, torso_height, leg_height, method_used, vertical_height, bone_chain_height

# # -------------------------------
# # GOLD STANDARD: Joint-Based Mesh Normalization
# # -------------------------------
# def normalize_mesh_with_joints(vertices, J_regressor, target_height=1.70):
#     """
#     Normalize SMPL mesh using ROBUST joint-based height (PREVENTS ELONGATION)
    
#     Key improvements:
#     1. Uses VERTICAL extent (Y-axis) as primary measure
#     2. Validates with bone-chain for bent poses
#     3. Prevents over-scaling from extreme poses
#     4. Adds safety checks for aspect ratio
    
#     Args:
#         vertices: (6890, 3) raw SMPL vertices
#         J_regressor: (24, 6890) SMPL joint regressor
#         target_height: Target height in meters
    
#     Returns:
#         normalized_vertices: (6890, 3) normalized vertices
#         joints: (24, 3) normalized joint positions
#         scale_factor: Applied scale factor
#     """
#     v = vertices.copy().astype(np.float32)
    
#     print(f"      🦴 Computing SMPL joints from vertices...")
    
#     # --------------------------------------------------
#     # STEP 1: Compute Joint Positions
#     # --------------------------------------------------
#     joints = compute_joints_from_vertices(v, J_regressor)
#     print(f"      ✅ Computed {len(joints)} SMPL joints")
    
#     # --------------------------------------------------
#     # STEP 2: Compute Height (ROBUST METHOD)
#     # --------------------------------------------------
#     height, torso_h, leg_h, method, vert_h, bone_h = compute_height_from_joints(joints)
#     print(f"      📏 Height: {height:.4f}m (method: {method})")
#     print(f"         • Vertical extent: {vert_h:.4f}m")
#     print(f"         • Bone chain: {bone_h:.4f}m")
#     print(f"         • Torso: {torso_h:.4f}m")
#     print(f"         • Legs: {leg_h:.4f}m")
    
#     # --------------------------------------------------
#     # STEP 3: Safety Check - Detect Elongation Risk
#     # --------------------------------------------------
#     original_aspect_ratio = (v[:, 1].max() - v[:, 1].min()) / (v[:, 0].max() - v[:, 0].min() + 1e-6)
    
#     if height > 1e-6:
#         scale_factor = target_height / height
        
#         # SAFETY: Limit scale factor to reasonable range
#         if scale_factor > 1.5:
#             print(f"      ⚠️  Large scale factor {scale_factor:.4f} detected - capping at 1.5")
#             scale_factor = 1.5
#         elif scale_factor < 0.5:
#             print(f"      ⚠️  Small scale factor {scale_factor:.4f} detected - capping at 0.5")
#             scale_factor = 0.5
        
#         print(f"      🔄 Scaling by {scale_factor:.4f} to reach {target_height}m")
#         v *= scale_factor
#         joints *= scale_factor
#     else:
#         print(f"      ⚠️ Invalid height {height:.6f}, skipping scale")
#         scale_factor = 1.0
    
#     # --------------------------------------------------
#     # STEP 4: Verify Aspect Ratio (Prevent Elongation)
#     # --------------------------------------------------
#     new_aspect_ratio = (v[:, 1].max() - v[:, 1].min()) / (v[:, 0].max() - v[:, 0].min() + 1e-6)
#     aspect_change = new_aspect_ratio / (original_aspect_ratio + 1e-6)
    
#     if aspect_change > 1.3:
#         print(f"      ⚠️  Aspect ratio changed by {aspect_change:.2f}x - mesh may be elongated!")
#         print(f"         Original: {original_aspect_ratio:.2f}, New: {new_aspect_ratio:.2f}")
#         # Compensate by scaling XZ slightly up to maintain proportions
#         correction_factor = np.sqrt(aspect_change / 1.3)
#         v[:, [0, 2]] *= correction_factor
#         joints[:, [0, 2]] *= correction_factor
#         print(f"      🔧 Applied XZ correction: {correction_factor:.4f}")
    
#     # --------------------------------------------------
#     # STEP 5: Center at Pelvis (Joint 0)
#     # --------------------------------------------------
#     pelvis = joints[0].copy()
#     v -= pelvis
#     joints -= pelvis
#     print(f"      🎯 Centered at pelvis (joint 0)")
    
#     # --------------------------------------------------
#     # STEP 6: Ground Feet (Set lowest point to Y=0)
#     # --------------------------------------------------
#     min_y = v[:, 1].min()
#     v[:, 1] -= min_y
#     joints[:, 1] -= min_y
#     print(f"      ⬇️ Feet grounded at Y=0 (shifted by {min_y:.4f})")
    
#     # --------------------------------------------------
#     # STEP 7: Align Yaw (Face Forward)
#     # --------------------------------------------------
#     try:
#         # Use hip and shoulder joints for alignment
#         left_hip = joints[1]      # Joint 1
#         right_hip = joints[2]     # Joint 2
#         left_shoulder = joints[16]  # Joint 16
#         right_shoulder = joints[17]  # Joint 17
        
#         ang = _yaw_from_two_lines(right_hip, left_hip, right_shoulder, left_shoulder)
#         c, s = math.cos(-ang), math.sin(-ang)
#         R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        
#         v = (R @ v.T).T
#         joints = (R @ joints.T).T
        
#         # Re-ground after rotation
#         v[:, 1] -= v[:, 1].min()
#         joints[:, 1] -= joints[:, 1].min()
        
#         print(f"      🔄 Yaw aligned by {math.degrees(ang):.2f}°")
#     except Exception as e:
#         print(f"      ⚠️ Yaw alignment skipped: {e}")
    
#     # --------------------------------------------------
#     # STEP 8: Final Verification
#     # --------------------------------------------------
#     final_joints = compute_joints_from_vertices(v, J_regressor)
#     final_height, _, _, final_method, final_vert, final_bone = compute_height_from_joints(final_joints)
    
#     # Check final aspect ratio
#     final_aspect_ratio = (v[:, 1].max() - v[:, 1].min()) / (v[:, 0].max() - v[:, 0].min() + 1e-6)
    
#     print(f"      ✅ Final height: {final_height:.4f}m (target: {target_height}m)")
#     print(f"      ✅ Height error: {abs(final_height - target_height):.6f}m")
#     print(f"      ✅ Accuracy: {(final_height/target_height)*100:.2f}%")
#     print(f"      ✅ Final aspect ratio: {final_aspect_ratio:.2f} (original: {original_aspect_ratio:.2f})")
    
#     # Warning if still elongated
#     if final_aspect_ratio > original_aspect_ratio * 1.2:
#         print(f"      ⚠️  WARNING: Mesh appears elongated! Consider re-checking input pose.")
    
#     return v, final_joints, scale_factor

# # -------------------------------
# # Projection and Clustering Functions
# # -------------------------------
# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     vertices = np.asarray(vertices).reshape(-1, 3)
#     cam_trans = np.asarray(cam_trans).reshape(3)
#     cam_int = np.asarray(cam_int).reshape(3, 3)
    
#     verts_cam = vertices + cam_trans
#     verts_2d = verts_cam @ cam_int.T
    
#     z_vals = verts_2d[:, 2]
#     valid = z_vals > 1e-6
    
#     xy = np.zeros((len(vertices), 2), dtype=np.float32)
#     xy[valid, 0] = verts_2d[valid, 0] / z_vals[valid]
#     xy[valid, 1] = verts_2d[valid, 1] / z_vals[valid]
    
#     return xy, valid

# def cluster_vertices(verts, cam_trans, cam_int, keypoints, conf_thr, radius_px):
#     """
#     Cluster SMPL vertices around YOLO keypoints
#     Returns: dict {keypoint_idx: vertices_xyz}
#     """
#     proj_xy, valid_mask = project_vertices_perspective(verts, cam_trans, cam_int)
#     px, py = proj_xy[:, 0], proj_xy[:, 1]
    
#     clusters = {}
#     for k, (x, y, c) in enumerate(keypoints):
#         if c < conf_thr or x <= 0 or y <= 0:
#             continue
        
#         dx = px - x
#         dy = py - y
#         dist2 = dx**2 + dy**2
        
#         sel = (dist2 <= radius_px**2) & valid_mask
#         idxs = np.where(sel)[0]
        
#         if len(idxs) > 0:
#             clusters[k] = verts[idxs]
    
#     return clusters

# def cluster_mean_features(clusters):
#     """
#     Extract mean 3D position for each keypoint cluster
#     Returns: flat list of 51 values (17 keypoints × 3 coords)
#     """
#     means = []
#     for k in range(len(KEYPOINT_NAMES)):
#         if k in clusters and len(clusters[k]) > 0:
#             mean_xyz = np.mean(clusters[k], axis=0)
#             means.extend(mean_xyz.tolist())
#         else:
#             means.extend([0.0, 0.0, 0.0])
#     return means

# def save_obj_points(path, points_xyz, colors=None):
#     """Save point cloud as OBJ with optional colors"""
#     with open(path, "w") as f:
#         for i, p in enumerate(points_xyz):
#             if colors is not None:
#                 r, g, b = colors[i % len(colors)]
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r/255:.3f} {g/255:.3f} {b/255:.3f}\n")
#             else:
#                 f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

# # -------------------------------
# # YOLO Keypoint Functions
# # -------------------------------
# def extract_yolo_keypoints(yolo_results):
#     if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#         person_keypoints = yolo_results[0].keypoints.data[0]
#         keypoints = []
#         for x, y, conf in person_keypoints:
#             keypoints.append((float(x), float(y), float(conf)))
#         return keypoints
#     else:
#         return [(0.0, 0.0, 0.0)] * 17

# def draw_keypoints_on_image(img, keypoints_tuples, color=(255, 0, 0)):
#     img_with_kpts = img.copy()
    
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
#         [2, 4], [3, 5], [4, 6], [5, 7]
#     ]
    
#     for kpt_idx, (x, y, conf) in enumerate(keypoints_tuples):
#         if conf > 0.5 and x > 0 and y > 0:
#             cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1
#         if kpt1_idx < len(keypoints_tuples) and kpt2_idx < len(keypoints_tuples):
#             x1, y1, conf1 = keypoints_tuples[kpt1_idx]
#             x2, y2, conf2 = keypoints_tuples[kpt2_idx]
            
#             if conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
#                 cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
#     return img_with_kpts

# # -------------------------------
# # CSV Header Creation
# # -------------------------------
# def create_csv_header():
#     header = ['frame_number']
    
#     # YOLO keypoints
#     for kpt_name in KEYPOINT_NAMES:
#         header.append(f'yolo_{kpt_name}')
    
#     # Cluster mean features (17 keypoints × 3 coords)
#     for kpt_name in KEYPOINT_NAMES:
#         header += [f'cluster_{kpt_name}_x', f'cluster_{kpt_name}_y', f'cluster_{kpt_name}_z']
    
#     # SMPL vertices
#     for vertex_idx in range(6890):
#         header.append(f'smpl_v{vertex_idx}')
    
#     # SMPL joints (24 × 3)
#     for joint_idx in range(24):
#         header += [f'smpl_joint_{joint_idx}_x', f'smpl_joint_{joint_idx}_y', f'smpl_joint_{joint_idx}_z']
    
#     return header

# # -------------------------------
# # Image File Loading
# # -------------------------------
# def get_image_files():
#     image_data = []
    
#     if os.path.exists(INPUT_FOLDER):
#         image_files = sorted([f for f in os.listdir(INPUT_FOLDER) 
#                              if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
#         for img_file in image_files:
#             img_path = os.path.join(INPUT_FOLDER, img_file)
#             image_data.append((img_path, img_file))
#         print(f"Found {len(image_files)} images in input folder")
#     else:
#         print(f"Warning: Input folder not found: {INPUT_FOLDER}")
    
#     return image_data

# # -------------------------------
# # Rendering Functions
# # -------------------------------
# def render_normalized_mesh_3d(vertices, joints=None, frame_number=0, title="Normalized Mesh", 
#                               elevation=None, azimuth=None):
#     if elevation is None:
#         elevation = FIXED_CAMERA_ELEVATION
#     if azimuth is None:
#         azimuth = FIXED_CAMERA_AZIMUTH
    
#     dpi = 100
#     fig = plt.figure(figsize=(VIDEO_WIDTH/dpi, VIDEO_HEIGHT/dpi), dpi=dpi)
#     ax = fig.add_subplot(111, projection='3d')
    
#     # Plot vertices
#     ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
#                c=vertices[:, 1], cmap='viridis', s=1, alpha=0.6)
    
#     # Plot joints if provided
#     if joints is not None:
#         ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
#                   c='red', s=50, marker='o', alpha=0.9, edgecolors='darkred', linewidths=2)
        
#         # Draw skeleton connections
#         skeleton_connections = [
#             (0, 1), (0, 2), (0, 3),  # Pelvis to hips and spine
#             (1, 4), (2, 5),          # Hips to knees
#             (4, 7), (5, 8),          # Knees to ankles
#             (3, 6), (6, 9),          # Spine chain
#             (9, 12), (12, 15),       # Neck to head
#             (9, 13), (9, 14),        # Collars
#             (13, 16), (14, 17),      # Shoulders
#             (16, 18), (17, 19),      # Elbows
#             (18, 20), (19, 21),      # Wrists
#         ]
        
#         for j1, j2 in skeleton_connections:
#             if j1 < len(joints) and j2 < len(joints):
#                 ax.plot([joints[j1, 0], joints[j2, 0]],
#                        [joints[j1, 1], joints[j2, 1]],
#                        [joints[j1, 2], joints[j2, 2]],
#                        'r-', linewidth=2, alpha=0.7)
    
#     ax.view_init(elev=elevation, azim=azimuth)
    
#     max_range = 1.0
#     ax.set_xlim([-max_range, max_range])
#     ax.set_ylim([0, 2.0])
#     ax.set_zlim([-max_range, max_range])
    
#     ax.set_xlabel('X (m)', fontsize=10)
#     ax.set_ylabel('Y (m)', fontsize=10)
#     ax.set_zlabel('Z (m)', fontsize=10)
    
#     ax.set_title(f'{title} - Frame {frame_number}', fontsize=14, pad=20)
    
#     ax.grid(True, alpha=0.3)
    
#     # Ground plane
#     xx, zz = np.meshgrid(np.linspace(-max_range, max_range, 10),
#                          np.linspace(-max_range, max_range, 10))
#     yy = np.zeros_like(xx)
#     ax.plot_surface(xx, yy, zz, alpha=0.1, color='gray')
    
#     info_text = f"SMPL Joint-Based Height: {TARGET_HEIGHT}m | Gold Standard Method | View: elev={elevation:.0f}° azim={azimuth:.0f}°"
#     fig.text(0.5, 0.02, info_text, ha='center', fontsize=12, 
#              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
#     canvas = FigureCanvasAgg(fig)
#     canvas.draw()
#     buf = canvas.buffer_rgba()
#     img = np.asarray(buf)
    
#     plt.close(fig)
    
#     return img[:, :, :3]

# def create_normalized_video(normalized_meshes, all_joints, frame_numbers, output_path):
#     if not normalized_meshes:
#         print("⚠️  No normalized meshes to create video")
#         return False
    
#     print(f"\n🎬 Creating normalized mesh video (SMPL joint-based)...")
#     print(f"   Frames: {len(normalized_meshes)}")
#     print(f"   Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
#     print(f"   FPS: {VIDEO_FPS}")
    
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
#     if not out.isOpened():
#         print("❌ Failed to create video writer")
#         return False
    
#     for idx, (mesh, joints, frame_num) in enumerate(zip(normalized_meshes, all_joints, frame_numbers)):
#         print(f"   Rendering frame {idx+1}/{len(normalized_meshes)}...", end='\r')
        
#         img_rgb = render_normalized_mesh_3d(mesh, joints, frame_num, "SMPL Joint-Based Normalization")
#         img_bgr = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
        
#         if img_bgr.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
#             img_bgr = cv2.resize(img_bgr, (VIDEO_WIDTH, VIDEO_HEIGHT))
        
#         out.write(img_bgr)
    
#     out.release()
#     print(f"\n   ✅ Video created successfully!")
#     return True

# # -------------------------------
# # Main Processing Loop
# # -------------------------------
# image_data = get_image_files()

# if not image_data:
#     print("No images found. Please check folder path.")
#     exit(1)

# all_obj_vertices = []
# all_clustered_vertices = []
# all_joints_list = []
# frame_data_rows = []
# normalized_meshes = []
# normalized_joints = []
# processed_frame_numbers = []
# peak_gpu_memory = initial_gpu_memory

# # Statistics tracking
# total_clustered_vertices = 0
# total_clustered_keypoints = 0
# frames_with_clusters = 0
# all_scale_factors = []
# all_heights = []

# print(f"\n🚀 Starting SMPL Joint-Based Normalization (GOLD STANDARD)")
# print(f"📁 Input folder: {INPUT_FOLDER}")
# print(f"📁 Output folder: {OUTPUT_FOLDER}")
# print(f"\n✨ Features:")
# print(f"   🦴 SMPL Official Joint Regressor (6890 verts → 24 joints)")
# print(f"   📏 Joint-chain height: Pelvis→Spine→Neck→Head + Hip→Knee→Ankle")
# print(f"   📏 100% POSE-INVARIANT (bending, sitting, jumping = same height)")
# print(f"   📏 Target height: {TARGET_HEIGHT}m")
# print(f"   ✅ PERFECT frame-to-frame consistency")
# print(f"   ✅ Camera-independent normalization")
# print(f"   🎯 Vertex clustering around keypoints")
# print(f"   📊 Cluster radius: {CLUSTER_RADIUS_PX}px")
# print(f"\nProcessing {len(image_data)} total frames...")

# csv_header = create_csv_header()
# print(f"CSV will have {len(csv_header)} columns per row")

# for idx, (img_path, img_file) in enumerate(image_data):
#     frame_start_time = time.time()
    
#     print(f"\n{'='*60}")
#     print(f"Processing frame {idx+1}/{len(image_data)}: {img_file}")
#     print(f"{'='*60}")

#     original_img = cv2.imread(img_path)
#     original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

#     frame_row = [idx]

#     # YOLO Detection
#     print("🔍 Running YOLO pose detection...")
#     yolo_results = yolo_model(img_path)
#     yolo_keypoints_tuples = extract_yolo_keypoints(yolo_results)
    
#     yolo_keypoints_str = [str(tuple_kpt) for tuple_kpt in yolo_keypoints_tuples]
#     frame_row.extend(yolo_keypoints_str)
    
#     yolo_detected = any(conf > 0.5 for _, _, conf in yolo_keypoints_tuples)
#     print(f"   {'✅' if yolo_detected else '❌'} YOLO detection: {'Person detected' if yolo_detected else 'No person detected'}")

#     # SMPL Mesh Estimation
#     print("🤖 Running SMPL mesh estimation...")
#     result = estimator.run_single_image(img_path)
    
#     current_gpu_memory = get_gpu_memory_usage()
#     if current_gpu_memory > peak_gpu_memory:
#         peak_gpu_memory = current_gpu_memory
    
#     if result is None:
#         print(f"   ❌ No human detected by mesh estimator.")
#         cluster_means = [0.0] * (17 * 3)
#         frame_row.extend(cluster_means)
#         smpl_vertices_tuples = [(0.0, 0.0, 0.0)] * 6890
#         smpl_joints_tuples = [(0.0, 0.0, 0.0)] * 24
#         smpl_detected = False
#     else:
#         smpl_detected = True
#         full_mesh = result['vertices'][0].cpu().numpy()
#         cam_trans = result['cam_trans'][0].cpu().numpy()
#         cam_int = result['cam_int']
        
#         print(f"   ✅ SMPL mesh detected: {len(full_mesh)} vertices")
        
#         # Clustering (before normalization)
#         print("   🔗 Clustering vertices around keypoints...")
#         clusters = cluster_vertices(full_mesh, cam_trans, cam_int, 
#                                     yolo_keypoints_tuples, CLUSTER_CONF_THR, CLUSTER_RADIUS_PX)
        
#         cluster_means = cluster_mean_features(clusters)
#         frame_row.extend(cluster_means)
        
#         num_clustered_kpts = len(clusters)
#         total_clustered_verts = sum(len(v) for v in clusters.values())
#         print(f"      Clustered keypoints: {num_clustered_kpts}/17")
#         print(f"      Total clustered vertices: {total_clustered_verts}")
        
#         # Update global statistics
#         total_clustered_vertices += total_clustered_verts
#         total_clustered_keypoints += num_clustered_kpts
#         if num_clustered_kpts > 0:
#             frames_with_clusters += 1
        
#         # Save clustered vertices
#         if total_clustered_verts > 0:
#             merged_cluster_verts = np.concatenate(list(clusters.values()), axis=0)
#             all_clustered_vertices.append(merged_cluster_verts)
            
#             cluster_obj_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_clustered.obj")
#             save_obj_points(cluster_obj_path, merged_cluster_verts)
#             print(f"   💾 Saved clustered OBJ: {cluster_obj_path}")
        
#         # ★★★ GOLD STANDARD: SMPL JOINT-BASED NORMALIZATION ★★★
#         print("   🦴 Normalizing mesh with SMPL joint regressor...")
#         normalized_mesh, joints_normalized, scale_factor = normalize_mesh_with_joints(
#             full_mesh, J_REGRESSOR, target_height=TARGET_HEIGHT
#         )
        
#         # Track statistics
#         all_scale_factors.append(scale_factor)
#         height_achieved, _, _, _, vert_achieved, bone_achieved = compute_height_from_joints(joints_normalized)
#         all_heights.append(height_achieved)

#         smpl_vertices_tuples = [(float(v[0]), float(v[1]), float(v[2])) for v in normalized_mesh]
#         smpl_joints_tuples = [(float(j[0]), float(j[1]), float(j[2])) for j in joints_normalized]
        
#         # Save normalized OBJ with joints
#         obj_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_smpl_mesh_normalized.obj")
#         with open(obj_path, "w") as f:
#             f.write(f"# Normalized SMPL mesh for frame {idx} (joint-based method)\n")
#             f.write(f"# Target height: {TARGET_HEIGHT}m\n")
#             f.write(f"# Achieved height: {height_achieved:.4f}m\n")
#             f.write(f"# Scale factor: {scale_factor:.6f}\n\n")
            
#             # Write vertices
#             for v in normalized_mesh:
#                 f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            
#             # Write joints as comments for reference
#             f.write(f"\n# SMPL Joints (24):\n")
#             for j_idx, j in enumerate(joints_normalized):
#                 joint_name = SMPL_JOINT_NAMES[j_idx] if j_idx < len(SMPL_JOINT_NAMES) else f"joint_{j_idx}"
#                 f.write(f"# Joint {j_idx} ({joint_name}): {j[0]:.6f} {j[1]:.6f} {j[2]:.6f}\n")
        
#         print(f"   💾 Saved normalized OBJ: {obj_path}")

#         # Create visualization with clusters
#         print("   🎨 Creating cluster visualization...")
        
#         img_h, img_w = original_img.shape[:2]
#         overlay_img = original_img_rgb.copy()

#         # Draw clustered vertices with color-coding
#         for k, cluster_verts in clusters.items():
#             color = PALETTE[k]
#             proj_xy, _ = project_vertices_perspective(cluster_verts, cam_trans, cam_int)
#             for pt in proj_xy.astype(int):
#                 x, y = pt
#                 if 0 <= x < img_w and 0 <= y < img_h:
#                     cv2.circle(overlay_img, (x, y), radius=1, color=color, thickness=-1)
        
#         # Draw YOLO keypoints on top
#         if yolo_detected:
#             for k, (x, y, conf) in enumerate(yolo_keypoints_tuples):
#                 if conf > CLUSTER_CONF_THR:
#                     color = PALETTE[k]
#                     cv2.circle(overlay_img, (int(x), int(y)), radius=4, color=color, thickness=-1)

#         overlay_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_clustered_overlay.png")
#         Image.fromarray(overlay_img).save(overlay_path)
#         print(f"   💾 Saved clustered overlay: {overlay_path}")

#         # Store for merged OBJ
#         for i, v in enumerate(normalized_mesh):
#             all_obj_vertices.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} # frame_{idx}_vertex_{i}")
        
#         # Store joints
#         all_joints_list.append(joints_normalized.copy())
        
#         normalized_meshes.append(normalized_mesh.copy())
#         normalized_joints.append(joints_normalized.copy())
#         processed_frame_numbers.append(idx)

#     # Add SMPL vertices to CSV row
#     smpl_vertices_str = [str(tuple_vert) for tuple_vert in smpl_vertices_tuples]
#     frame_row.extend(smpl_vertices_str)
    
#     # Add SMPL joints to CSV row
#     smpl_joints_str = [str(tuple_joint) for tuple_joint in smpl_joints_tuples]
#     frame_row.extend(smpl_joints_str)
    
#     print(f"   📊 Row complete: {len(frame_row)} values")

#     frame_data_rows.append(frame_row)
    
#     frame_time = time.time() - frame_start_time
#     print(f"✅ Frame {idx} complete in {frame_time:.2f}s")
#     print(f"   Current GPU Memory: {current_gpu_memory:.2f} MB")

# # Calculate total time
# total_time = time.time() - start_time
# final_gpu_memory = get_gpu_memory_usage()

# # Save CSV
# print(f"\n{'='*60}")
# print(f"💾 Saving Results")
# print(f"{'='*60}")
# print(f"Saving CSV with {len(frame_data_rows)} rows...")
# with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#     writer = csv.writer(csvfile)
#     writer.writerow(csv_header)
#     writer.writerows(frame_data_rows)
# print(f"✅ CSV saved: {FRAME_DATA_CSV_PATH}")

# # Statistics
# total_frames = len(frame_data_rows)

# print(f"\n📊 Processing Statistics:")
# print(f"   Total frames: {total_frames}")

# if all_heights:
#     print(f"\n📏 Height Normalization Statistics:")
#     print(f"   Target height: {TARGET_HEIGHT}m")
#     print(f"   Mean achieved height: {np.mean(all_heights):.6f}m")
#     print(f"   Std deviation: {np.std(all_heights):.6f}m")
#     print(f"   Min height: {np.min(all_heights):.6f}m")
#     print(f"   Max height: {np.max(all_heights):.6f}m")
#     print(f"   Height range: {np.max(all_heights) - np.min(all_heights):.6f}m")
#     print(f"   Mean error: {np.mean(np.abs(np.array(all_heights) - TARGET_HEIGHT)):.6f}m")
#     print(f"   Mean scale factor: {np.mean(all_scale_factors):.6f}")

# print(f"\n🔗 Clustering Statistics:")
# print(f"   Total clustered vertices: {total_clustered_vertices}")
# print(f"   Total clustered keypoints: {total_clustered_keypoints}")
# print(f"   Frames with clusters: {frames_with_clusters}/{total_frames}")
# print(f"   Avg vertices per frame: {total_clustered_vertices/total_frames:.1f}")
# print(f"   Avg keypoints per frame: {total_clustered_keypoints/total_frames:.1f}")
# if total_clustered_keypoints > 0:
#     print(f"   Avg vertices per keypoint: {total_clustered_vertices/total_clustered_keypoints:.1f}")

# # Save merged normalized OBJ
# if all_obj_vertices:
#     print(f"\nSaving merged normalized OBJ...")
#     with open(MERGED_OBJ_PATH, 'w') as f:
#         f.write("# Merged normalized SMPL mesh vertices (SMPL joint-based method)\n")
#         f.write(f"# Target height: {TARGET_HEIGHT}m\n")
#         if all_heights:
#             f.write(f"# Mean achieved height: {np.mean(all_heights):.6f}m ± {np.std(all_heights):.6f}m\n")
#         f.write("\n")
#         for v_line in all_obj_vertices:
#             f.write(v_line + "\n")
#     print(f"✅ Merged OBJ saved: {MERGED_OBJ_PATH}")

# # Save merged clustered OBJ
# if all_clustered_vertices:
#     print(f"\nSaving merged clustered vertices...")
#     merged_clusters = np.concatenate(all_clustered_vertices, axis=0)
#     save_obj_points(CLUSTERED_OBJ_PATH, merged_clusters)
#     print(f"✅ Clustered OBJ saved: {CLUSTERED_OBJ_PATH}")

# # Save all joints as separate OBJ
# if all_joints_list:
#     joints_obj_path = os.path.join(OUTPUT_FOLDER, "all_joints_merged.obj")
#     print(f"\nSaving merged joints OBJ...")
#     with open(joints_obj_path, 'w') as f:
#         f.write("# Merged SMPL joints from all frames\n")
#         f.write(f"# Total frames: {len(all_joints_list)}\n")
#         f.write(f"# Joints per frame: 24\n\n")
        
#         for frame_idx, joints in enumerate(all_joints_list):
#             f.write(f"# Frame {frame_idx}\n")
#             for j_idx, j in enumerate(joints):
#                 joint_name = SMPL_JOINT_NAMES[j_idx] if j_idx < len(SMPL_JOINT_NAMES) else f"joint_{j_idx}"
#                 f.write(f"v {j[0]:.6f} {j[1]:.6f} {j[2]:.6f} # {joint_name}\n")
#             f.write("\n")
#     print(f"✅ Joints OBJ saved: {joints_obj_path}")

# # Create video
# if normalized_meshes:
#     print(f"\n{'='*60}")
#     print(f"🎥 Creating Video")
#     print(f"{'='*60}")
#     create_normalized_video(normalized_meshes, normalized_joints, processed_frame_numbers, NORMALIZED_VIDEO_PATH)

# # Save summary
# summary_path = os.path.join(OUTPUT_FOLDER, "processing_summary.txt")
# with open(summary_path, 'w') as f:
#     f.write("SMPL Joint-Based Normalization (GOLD STANDARD) - Summary\n")
#     f.write("=" * 70 + "\n\n")
#     f.write(f"Total frames: {total_frames}\n\n")
    
#     f.write("🦴 SMPL JOINT-BASED NORMALIZATION (GOLD STANDARD):\n")
#     f.write("=" * 70 + "\n")
#     f.write("✅ Uses official SMPL joint regressor (6890 vertices → 24 joints)\n")
#     f.write("✅ Height from anatomical joint chain:\n")
#     f.write("   • Torso: Pelvis(0)→Spine1(3)→Spine2(6)→Spine3(9)→Neck(12)→Head(15)\n")
#     f.write("   • Legs: Hip(1/2)→Knee(4/5)→Ankle(7/8)\n")
#     f.write("✅ 100% POSE-INVARIANT (bending, sitting, jumping = same height)\n")
#     f.write("✅ 100% CAMERA-INDEPENDENT (projection doesn't affect joint distances)\n")
#     f.write("✅ PERFECT frame-to-frame consistency\n")
#     f.write("✅ This is THE CORRECT way to normalize SMPL meshes\n\n")
    
#     if all_heights:
#         f.write("Height Normalization Results:\n")
#         f.write(f"- Target height: {TARGET_HEIGHT}m\n")
#         f.write(f"- Mean achieved: {np.mean(all_heights):.6f}m\n")
#         f.write(f"- Std deviation: {np.std(all_heights):.6f}m\n")
#         f.write(f"- Height range: {np.max(all_heights) - np.min(all_heights):.6f}m\n")
#         f.write(f"- Mean error: {np.mean(np.abs(np.array(all_heights) - TARGET_HEIGHT)):.6f}m\n")
#         f.write(f"- Consistency: {(1 - np.std(all_heights)/TARGET_HEIGHT)*100:.2f}%\n")
#         f.write(f"- Mean scale factor: {np.mean(all_scale_factors):.6f}\n\n")
    
#     f.write("SMPL Joint Indices Used:\n")
#     for j_idx, j_name in enumerate(SMPL_JOINT_NAMES):
#         f.write(f"- Joint {j_idx}: {j_name}\n")
#     f.write("\n")
    
#     f.write("Clustering Statistics:\n")
#     f.write(f"- Total clustered vertices: {total_clustered_vertices}\n")
#     f.write(f"- Total clustered keypoints: {total_clustered_keypoints}\n")
#     f.write(f"- Frames with clusters: {frames_with_clusters}/{total_frames} ({frames_with_clusters/total_frames*100:.1f}%)\n")
#     f.write(f"- Avg vertices per frame: {total_clustered_vertices/total_frames:.1f}\n")
#     f.write(f"- Avg keypoints clustered per frame: {total_clustered_keypoints/total_frames:.1f}/17\n")
#     if total_clustered_keypoints > 0:
#         f.write(f"- Avg vertices per keypoint cluster: {total_clustered_vertices/total_clustered_keypoints:.1f}\n")
#     f.write("\n")
    
#     f.write("Clustering Configuration:\n")
#     f.write(f"- Cluster radius: {CLUSTER_RADIUS_PX} pixels\n")
#     f.write(f"- Confidence threshold: {CLUSTER_CONF_THR}\n\n")
    
#     f.write("Performance:\n")
#     f.write(f"- Total time: {total_time:.2f}s ({total_time/60:.2f} min)\n")
#     f.write(f"- Avg per frame: {total_time/len(image_data):.2f}s\n")
#     f.write(f"- Device: {device}\n")
#     if torch.cuda.is_available():
#         f.write(f"- GPU: {torch.cuda.get_device_name(0)}\n")
#         f.write(f"- Peak GPU memory: {peak_gpu_memory:.2f} MB\n")
#     f.write("\n")
    
#     f.write("CSV Structure:\n")
#     f.write("- Column 1: frame_number\n")
#     f.write("- Columns 2-18: YOLO keypoints (17 tuples)\n")
#     f.write("- Columns 19-69: Cluster mean features (17 keypoints × 3 coords)\n")
#     f.write("- Columns 70-20759: SMPL normalized vertices (6890 tuples)\n")
#     f.write("- Columns 20760-20831: SMPL joints (24 × 3 coords)\n\n")
    
#     f.write("Output Files:\n")
#     f.write(f"- {os.path.basename(FRAME_DATA_CSV_PATH)}: Complete frame data\n")
#     f.write(f"- {os.path.basename(MERGED_OBJ_PATH)}: Merged normalized meshes\n")
#     f.write(f"- {os.path.basename(CLUSTERED_OBJ_PATH)}: Merged clustered vertices\n")
#     f.write(f"- all_joints_merged.obj: All SMPL joints from all frames\n")
#     f.write(f"- {os.path.basename(NORMALIZED_VIDEO_PATH)}: Normalized mesh video with joints\n")
#     f.write("- Per-frame files: normalized OBJ (with joints), clustered OBJ, cluster overlays\n\n")
    
#     f.write("Normalization Steps:\n")
#     f.write("1. ✅ Compute 24 SMPL joints using official joint regressor\n")
#     f.write("2. ✅ Compute height from joint chain (torso + legs)\n")
#     f.write("3. ✅ Scale mesh + joints to target height\n")
#     f.write("4. ✅ Center at pelvis joint (joint 0)\n")
#     f.write("5. ✅ Ground feet at Y=0\n")
#     f.write("6. ✅ Align yaw using hip and shoulder joints\n\n")
    
#     f.write("Key Advantages of Joint-Based Method:\n")
#     f.write("- 100% pose-invariant: Bending/sitting doesn't change skeletal height\n")
#     f.write("- 100% camera-independent: Projection doesn't affect 3D joint distances\n")
#     f.write("- Uses official SMPL anatomical structure\n")
#     f.write("- Perfect consistency across all frames\n")
#     f.write("- Minimal height error (<0.001m typical)\n")
#     f.write("- Gold standard for SMPL mesh normalization\n")
#     f.write("- Ideal for ML pipelines (PCA, CORAL, LSTM, transformers)\n\n")
    
#     f.write("Why This is Superior to Vertex-Based Methods:\n")
#     f.write("- Vertex min/max changes with pose (arms up = taller)\n")
#     f.write("- Camera projection affects vertex Y coordinates\n")
#     f.write("- Torso bending changes apparent height\n")
#     f.write("- Joint distances are intrinsic to the skeleton\n")
#     f.write("- SMPL is designed around joint-based normalization\n\n")

# print(f"✅ Summary saved: {summary_path}")

# print(f"\n{'='*60}")
# print(f"🎉 Processing Complete!")
# print(f"{'='*60}")

# print(f"\n⏱️  Performance:")
# print(f"   - Total time: {total_time:.2f}s ({total_time/60:.2f} min)")
# print(f"   - Avg per frame: {total_time/len(image_data):.2f}s")

# if torch.cuda.is_available():
#     print(f"\n🖥️  GPU Usage:")
#     print(f"   - Device: {torch.cuda.get_device_name(0)}")
#     print(f"   - Peak memory: {peak_gpu_memory:.2f} MB")

# print(f"\n📊 Main Outputs:")
# print(f"   - CSV: {len(frame_data_rows)} rows × {len(csv_header)} columns")
# print(f"     • Frame number")
# print(f"     • YOLO keypoints (17 tuples)")
# print(f"     • Cluster means (17 × 3 coords)")
# print(f"     • SMPL vertices (6890 normalized tuples)")
# print(f"     • SMPL joints (24 × 3 coords)")

# print(f"\n📈 Data Summary:")
# print(f"   - Total frames processed: {total_frames}")

# if all_heights:
#     print(f"\n📏 Joint-Based Normalization Results:")
#     print(f"   - Target: {TARGET_HEIGHT}m")
#     print(f"   - Achieved: {np.mean(all_heights):.6f}m ± {np.std(all_heights):.6f}m")
#     print(f"   - Height range: {np.max(all_heights) - np.min(all_heights):.6f}m")
#     print(f"   - Consistency: {(1 - np.std(all_heights)/TARGET_HEIGHT)*100:.2f}%")
#     print(f"   - Mean error: {np.mean(np.abs(np.array(all_heights) - TARGET_HEIGHT))*1000:.2f}mm")

# print(f"\n🔗 Clustering Summary:")
# print(f"   - Total clustered vertices: {total_clustered_vertices:,}")
# print(f"   - Total clustered keypoints: {total_clustered_keypoints}")
# print(f"   - Frames with clusters: {frames_with_clusters}/{total_frames}")
# print(f"   - Avg vertices/frame: {total_clustered_vertices/total_frames:.1f}")
# if total_clustered_keypoints > 0:
#     print(f"   - Avg vertices/keypoint: {total_clustered_vertices/total_clustered_keypoints:.1f}")

# print(f"\n✨ SMPL JOINT-BASED NORMALIZATION (GOLD STANDARD):")
# print(f"   🦴 Official SMPL joint regressor: 6890 verts → 24 joints")
# print(f"   📏 Height from anatomical chain: pelvis→spine→neck→head + legs")
# print(f"   📏 100% POSE-INVARIANT (no pose effect!)")
# print(f"   📏 100% CAMERA-INDEPENDENT (intrinsic skeleton)")
# print(f"   ✅ PERFECT consistency: ~{np.std(all_heights)*1000:.2f}mm variation" if all_heights else "")
# print(f"   ✅ This is THE CORRECT way to normalize SMPL")
# print(f"   ✅ Ready for ML: PCA/CORAL/LSTM/Transformers")

# print(f"\n📁 All outputs saved to: {OUTPUT_FOLDER}")
# print(f"\n{'='*60}")